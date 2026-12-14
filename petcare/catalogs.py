"""Catalogue queries: Gaia (DR4, or DR3 on request) at ESA, the TIC at MAST.

Two rules, both from experience rather than preference.

**Query the archive that owns the data.**  Gaia at ESA, the TIC at MAST,
2MASS/WISE at IRSA.  CDS mirrors most of it, but CDS is rate-limited per IP
and an IP it has filtered breaks ordinary interactive use for days.  Nothing
here touches CDS; :func:`petcare.cache.cds_throttle` exists for anything that
ever has to.

**Cache everything.**  A Gaia cone takes ~19 s.  At 30k targets that is a
week of wall clock spent re-asking questions already answered, and it is the
fastest way to get an IP blocked.

Proper motion is propagated from the Gaia epoch to the epoch of the
observation.  It is not a detail: a nearby high-proper-motion star can move 2.5 arcseconds between Gaia
DR3's 2016.0 and a 2025 TESS sector, which is more than a TESS pixel, and a
neighbour list built at the wrong epoch puts the contaminating star in the
wrong place.  The epoch depends on the release (DR3 2016.0, DR4 2017.5) and
every Gaia row carries its own ``ref_epoch``; use :func:`propagate_row`.

**Gaia release.**  DR4 is the default for every test, with DR3 as
the fallback: when DR4 does not answer or returns nothing for a cone or a source,
the DR3 result is returned instead (its rows carry no ``gaia_release`` key, or
``gaia_release = "dr3"``, and tests record which release they used).
``$PETCARE_GAIA_RELEASE=dr3`` restores DR3 throughout, to reproduce a result made
before the switch.  The two releases are cached apart.  What DR4 changes for this package:

* ``gaiadr4.gaia_source`` is the clean catalogue and is what the neighbour
  list is built from.  The all-source tables add ~30 detections within 30
  arcsec of a bright star, nearly all diffraction-spike artefacts
  (``spurious_class`` bit 4), duplicates of the star itself (``quality_flag``
  bit 3) or one-transit detections; see :func:`gaia_unconfirmed`.
* ``non_single_star`` moved to ``all_source_flags`` and is a bit mask
  (:func:`nss_labels`); ``duplicated_source`` and the SEA environment flags
  live in ``all_source_astrometry``.  The cone joins the three tables.
* Source ids are stable for nearly every star but not all, and the ids this
  package is handed (TIC, target tables) are DR2/DR3: each DR4 row carries
  ``dr3_source_id`` from ``dr3_neighbourhood`` and matching accepts either.
"""

from __future__ import annotations

import os

import numpy as np

from .cache import cached, ensure_certificates, with_retries

#: Gaia release in use: "dr4" (default) or "dr3".
GAIA_RELEASE = os.environ.get("PETCARE_GAIA_RELEASE", "dr4").strip().lower()
if GAIA_RELEASE not in ("dr3", "dr4"):
    raise ValueError(f"PETCARE_GAIA_RELEASE must be dr3 or dr4, not {GAIA_RELEASE!r}")
GAIA_LABEL = f"Gaia {GAIA_RELEASE.upper()}"

#: Reference epoch of the release's positions, in Julian years.  A DR4 row can
#: differ (astrometry carried over from an earlier cycle), so prefer the row's
#: own ``ref_epoch`` (:func:`propagate_row`).
GAIA_EPOCHS = {"dr3": 2016.0, "dr4": 2017.5}
GAIA_EPOCH = GAIA_EPOCHS[GAIA_RELEASE]

#: TESS pixel scale, arcseconds per pixel.
TESS_PIXEL_ARCSEC = 21.0

#: Gaussian sigma, in pixels, standing in for the TESS PRF core.  A crude
#: approximation with real wings missing -- every flux fraction computed from
#: it is labelled as such, and a fraction near a threshold should be checked
#: against a proper scene model before anyone acts on it.
PRF_SIGMA_PIXELS = 0.65

#: Moffat parameters standing in for the TESS PRF.  A Gaussian was used here
#: first and it is badly wrong in the regime that matters.  The wings are the
#: whole point: a Gaussian at sigma = 0.65 px puts 0.13% of a star's peak flux
#: 2.4 pixels away, and a Moffat matched to the same 1.5 px FWHM puts 2.8%
#: there -- a factor of 20, and the difference between "excluded" and "this is
#: your false positive".
#:
#: The case that forced it: on one candidate, pc_centroid measured the transit
#: signal 49.7 arcsec (2.4 px) off target at 70.8 sigma, pointing at a star
#: 3.1x brighter than the target -- while pc_neighbours "excluded" that same
#: star by requiring a 397% eclipse from it.  Two tests on the same data
#: disagreeing that badly means one of them is wrong, and it was this model.
#: With the Moffat the required depth becomes a possible eclipse.
#:
#: PROVISIONAL: beta and FWHM are the conventional ground-truth-free values
#: for TESS.  The real PRF varies across a camera and is available from MAST
#: per camera/CCD/field position; fitting those is the right long-term answer
#: and would also make this asymmetric, which it really is.
PRF_MOFFAT_BETA = 2.5
PRF_FWHM_PIXELS = 1.5


class CatalogError(Exception):
    """Raised when a catalogue query fails in a way the caller must see."""


# --------------------------------------------------------------------------
# Gaia


_GAIA_COLUMNS = (
    "source_id, ra, dec, parallax, parallax_error, pmra, pmdec, "
    "phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, bp_rp, ruwe, "
    "astrometric_excess_noise, astrometric_excess_noise_sig, "
    "astrometric_gof_al, astrometric_chi2_al, astrometric_n_good_obs_al, "
    "ipd_gof_harmonic_amplitude, ipd_frac_multi_peak, ipd_frac_odd_win, "
    "duplicated_source, phot_bp_rp_excess_factor, rv_amplitude_robust, "
    "radial_velocity, radial_velocity_error, rv_nb_transits, vbroad, "
    "non_single_star, teff_gspphot"
)

#: Columns to fall back to if the full list is rejected.  The Gaia archive
#: moves columns between tables between releases (``radius_gspphot`` lives in
#: astrophysical_parameters, not gaia_source, and asking for it returns a 400
#: that takes the whole cone with it), so a narrow always-present set is kept
#: as a second chance rather than losing the query.
_GAIA_COLUMNS_MINIMAL = (
    "source_id, ra, dec, parallax, parallax_error, pmra, pmdec, "
    "phot_g_mean_mag, bp_rp, ruwe, astrometric_excess_noise, "
    "astrometric_excess_noise_sig, duplicated_source"
)


#: The DR4 cone.  gaia_source (g) is the clean catalogue; a (all_source_astrometry)
#: and f (all_source_flags) carry what DR3 kept in gaia_source.  Aliases keep the
#: DR3 key names the tests read (teff_gspphot).  Not in DR4's gaia_source and
#: left out: astrometric_excess_noise_sig, phot_bp_rp_excess_factor,
#: rv_amplitude_robust (now all_source_rvs, and not usable as a binary flag on
#: young stars without a calibration for them).
_GAIA4_COLUMNS = (
    "g.source_id, g.ra, g.dec, g.ref_epoch, g.parallax, g.parallax_error, g.pmra, g.pmdec, "
    "g.phot_g_mean_mag, g.phot_bp_mean_mag, g.phot_rp_mean_mag, g.bp_rp, g.ruwe, "
    "g.astrometric_excess_noise, g.astrometric_gof_al, g.astrometric_chi2_al, "
    "g.astrometric_n_good_obs_al, g.ipd_gof_harmonic_amplitude, g.ipd_frac_multi_peak, "
    "g.ipd_frac_odd_win, g.radial_velocity, g.radial_velocity_error, g.rv_nb_transits, "
    "g.vbroad, g.teff AS teff_gspphot, g.blended, g.unreliable_astrometry, "
    "g.unreliable_g_photometry, g.rv_assumed_sb2, g.fraction_double_lined, "
    "g.rv_renormalised_gof, g.grvs_mag, g.fraction_emission_lines, "
    "g.astrometry_origin, a.parallax AS a_parallax, a.parallax_error AS a_parallax_error, "
    "a.pmra AS a_pmra, a.pmdec AS a_pmdec, a.ruwe AS a_ruwe, "
    "a.astrometric_excess_noise AS a_astrometric_excess_noise, "
    "a.duplicated_source, a.sea_env_flag, a.sea_num_components, a.sea_num_detections, "
    "f.non_single_star, f.phot_variable_flag, f.phot_variable_best_class"
)
_GAIA4_FROM = (
    "gaiadr4.gaia_source AS g "
    "LEFT JOIN gaiadr4.all_source_astrometry AS a ON a.source_id = g.source_id "
    "LEFT JOIN gaiadr4.all_source_flags AS f ON f.source_id = g.source_id"
)
#: Second chance when the join is refused: gaia_source alone.
_GAIA4_COLUMNS_MINIMAL = (
    "g.source_id, g.ra, g.dec, g.ref_epoch, g.parallax, g.parallax_error, g.pmra, g.pmdec, "
    "g.phot_g_mean_mag, g.bp_rp, g.ruwe, g.astrometric_excess_noise"
)

#: Bump to drop every cached DR4 cone and source row (the key includes it).
_GAIA4_CACHE_VERSION = 3

#: Filled from all_source_astrometry when gaia_source has none: see _fill_dr4.
_GAIA4_FILL = ("parallax", "parallax_error", "pmra", "pmdec", "ruwe", "astrometric_excess_noise")


def _fill_dr4(rows) -> list:
    """Give DR4 rows the single-star astrometry gaia_source leaves empty.

    A star with a non-single-star orbit has ``astrometry_origin`` =
    'nss_two_body_orbit' in gaia_source and NO parallax, proper motion or RUWE
    there (one survey star: RUWE 1.58 in DR3, empty in DR4, 3.82 in
    all_source_astrometry).  Without the proper motion the star is propagated
    nowhere and sits arcseconds from where TESS saw it; without the RUWE the
    astrometry test called a Gaia binary "inconclusive".  The single-star
    solution in all_source_astrometry is the right fallback for both, and
    ``astrometry_filled_from_all_source`` records that it was used.
    """
    for r in rows:
        filled = []
        for k in _GAIA4_FILL:
            alt = r.pop(f"a_{k}", None)
            if r.get(k) is None and alt is not None:
                r[k] = alt
                filled.append(k)
        if filled:
            r["astrometry_filled_from_all_source"] = filled
        r["gaia_release"] = "dr4"
    return rows


#: ``all_source_flags.non_single_star`` bits (DR4 data model).
NSS_BITS = {0: "astrometric binary", 1: "spectroscopic binary", 2: "eclipsing binary",
            3: "resolved astrometric binary"}
#: ``sea_env_flag`` values other than 0 (a single point source).
SEA_ENV = {1: "multiple sources", 2: "extended", 3: "extended, with additional sources"}


def nss_labels(value) -> list:
    """Gaia's ``non_single_star`` as words.  DR4: a bit mask.  DR3 used the same
    first three bits.  An unknown bit is reported by number rather than dropped."""
    try:
        v = int(value)
    except (TypeError, ValueError):
        return []
    return [NSS_BITS.get(b, f"bit {b}") for b in range(8) if v >> b & 1]


#: Rows the Gaia synchronous TAP endpoint returns at most.
SYNC_ROW_CAP = 2000


#: ESA's Gaia archive was unreachable for much of 2026-11-10..15: every cone
#: failed, pc_centroid swallowed the error as "no catalogue match" and 605
#: surviving candidates went unlocalised.  ARI Heidelberg mirrors the archive
#: with the same column names; MAXREC keeps its row cap equal to ESA's, so
#: gaia_cone's dense-field logic is unchanged.  Since the DR4 release the
#: mirror serves gaiadr4 ONLY (every gaiadr3 query is a 400), so
#: DR3 has no fallback any more, and ESA itself refuses synchronous jobs when
#: its queue is full (HTTP 503 "Server overloaded").
GAIA_ESA_PING = "https://gea.esac.esa.int/tap-server/tap/availability"
GAIA_MIRROR_SYNC = "https://gaia.ari.uni-heidelberg.de/tap/sync"
_esa_up = None


def _esa_gaia_up() -> bool:
    """Whether ESA's TAP answers, checked once per process (importing
    astroquery.gaia alone blocks for over a minute when it does not)."""
    global _esa_up
    if _esa_up is None:
        import requests
        try:
            # The body, not just the status: during one outage the archive answered
            # every URL with HTTP 200 and an HTML maintenance page.
            resp = requests.get(GAIA_ESA_PING, timeout=10)
            body = resp.text.lower().replace(" ", "")
            _esa_up = resp.status_code == 200 and "available>true<" in body
        except Exception:  # noqa: BLE001
            _esa_up = False
    return _esa_up


GAIA_ESA_SYNC = "https://gea.esac.esa.int/tap-server/tap/sync"


def _gaia_mirror(adql: str, url: str = GAIA_MIRROR_SYNC) -> list:
    import io
    import requests
    from astropy.table import Table
    resp = requests.post(url, timeout=120, data={
        "REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "MAXREC": SYNC_ROW_CAP,
        "QUERY": adql})
    if resp.status_code != 200:
        # the archive's message (unknown column, queue full...) is in the body
        raise CatalogError(f"HTTP {resp.status_code} from {url.split('/')[2]}: "
                           + " ".join(resp.text.split())[-300:])
    # ESA names source_id "SOURCE_ID" in some DR4 tables (all_source_rvs); the mirror does not
    return [{k.lower(): v for k, v in row.items()}
            for row in _to_dicts(Table.read(io.BytesIO(resp.content), format="votable"))]


def _gaia_rows(adql: str) -> list:
    """One ADQL query: ESA when it answers, else the mirror."""
    if not _esa_gaia_up():
        return _gaia_mirror(adql)
    try:
        # plain HTTP, not astroquery: these calls run in threads (gaia_binarity)
        return _gaia_mirror(adql, GAIA_ESA_SYNC)
    except Exception as exc:  # noqa: BLE001 - the mirror is the second try
        try:
            return _gaia_mirror(adql)
        except Exception:  # noqa: BLE001 - the ESA error is the one to report
            raise exc from None


def _attach_dr3_ids(rows, where_g: str) -> None:
    """Add ``dr3_source_id`` to DR4 rows from ``dr3_neighbourhood``.

    ``where_g`` selects the same sources (alias ``g``).  The nearest probable
    match is kept.  Raises when the lookup fails: a cone cached without the
    mapping would silently lose TIC magnitudes for every star whose id changed.
    A row with no match keeps ``dr3_source_id`` = None; :func:`row_ids` still
    offers its DR4 id, which is the DR3 id for nearly every star.
    """
    best = {}
    for m in _gaia_rows(
            f"SELECT n.source_id, n.dr3_source_id, n.angular_distance "
            f"FROM gaiadr4.dr3_neighbourhood AS n "
            f"JOIN gaiadr4.gaia_source AS g ON g.source_id = n.source_id "
            f"{where_g} AND (n.probable_match = 'true' OR n.dr3_source_id = n.source_id)"):
        # the same id is the same star even when the pair is not flagged probable (the flag
        # needs a propagated position, which a star with an orbit solution does not get)
        sid, d3 = int(m["source_id"]), int(m["dr3_source_id"])
        dist = -1.0 if d3 == sid else float(m.get("angular_distance") or 0.0)
        if sid not in best or dist < best[sid][0]:
            best[sid] = (dist, d3)
    for r in rows:
        hit = best.get(int(r["source_id"]))
        r["dr3_source_id"] = hit[1] if hit else None


def _gaia_cone_dr4(ra, dec, radius_arcsec, g_limit):
    radius_deg = radius_arcsec / 3600.0

    def _where(rad_deg):
        return (f"WHERE 1 = CONTAINS(POINT('ICRS', g.ra, g.dec), "
                f"CIRCLE('ICRS', {ra:.7f}, {dec:.7f}, {rad_deg:.7f})) "
                f"AND g.phot_g_mean_mag < {g_limit}")

    def _select(rad_deg, extra=""):
        last = None
        for cols, frm in ((_GAIA4_COLUMNS, _GAIA4_FROM),
                          (_GAIA4_COLUMNS_MINIMAL, "gaiadr4.gaia_source AS g")):
            try:
                return _gaia_rows(f"SELECT {cols} FROM {frm} {_where(rad_deg)}{extra}")
            except Exception as exc:  # noqa: BLE001 - retried with fewer columns
                last = exc
        raise last

    def _query():
        rows = _select(radius_deg)
        ids_where = _where(radius_deg)
        if len(rows) >= SYNC_ROW_CAP:              # same dense-field rule as DR3, below
            inner_deg, inner = radius_deg, rows
            while len(inner) >= SYNC_ROW_CAP:
                inner_deg /= 2.0
                inner = _select(inner_deg)
            bright = _select(radius_deg, " ORDER BY g.phot_g_mean_mag ASC")
            seen = {r.get("source_id") for r in inner}
            rows = inner + [r for r in bright if r.get("source_id") not in seen]
            # the id mapping is only needed where a TIC magnitude or the target
            # can be matched: the inner circle
            ids_where = _where(inner_deg)
        _attach_dr3_ids(rows, ids_where)
        return _fill_dr4(rows)

    return cached("gaia_cone_dr4", _GAIA4_CACHE_VERSION, round(ra, 5), round(dec, 5),
                  round(radius_arcsec, 1), g_limit)(
        lambda: with_retries(_query, what=f"Gaia DR4 cone at {ra:.4f},{dec:.4f}"))


def gaia_unconfirmed(ra: float, dec: float, radius_arcsec: float = 10.0,
                     g_limit: float = 20.5) -> list:
    """DR4 detections near the target that did not make ``gaia_source``.  Cached.

    CONTEXT ONLY.  Kept: not a spurious candidate (``spurious_class`` = 0) and
    not a duplicate of another source (``quality_flag`` bit 3 unset).  What is
    left is mostly one- or two-transit detections with no proper motion.  Around
    AU Mic that is five "stars" within 8 arcsec, one of G = 11.5 at 1.2 arcsec
    seen in a single transit; around HIP 94235 the real 0.6 arcsec companion is
    NOT among them.  So these are listed for a human and never enter a flux
    budget or a verdict.
    """
    if GAIA_RELEASE != "dr4":
        return []
    ensure_certificates()

    def _query():
        rows = _gaia_rows(
            f"SELECT a.source_id, a.ra, a.dec, a.ref_epoch, a.quality_flag, a.matched_transits, "
            f"a.astro_pipeline, a.raw_g_mean_mag, p.phot_g_mean_mag, p.phot_g_n_obs "
            f"FROM gaiadr4.all_source_astrometry AS a "
            f"LEFT JOIN gaiadr4.all_source_photometry AS p ON p.source_id = a.source_id "
            f"WHERE 1 = CONTAINS(POINT('ICRS', a.ra, a.dec), "
            f"CIRCLE('ICRS', {ra:.7f}, {dec:.7f}, {radius_arcsec / 3600.0:.7f})) "
            f"AND a.in_gaia_source = 'false' AND a.spurious_class = 0")
        keep = []
        for r in rows:
            if int(r.get("quality_flag") or 0) >> 3 & 1:
                continue                                  # lost a duplication contest
            g = r.get("phot_g_mean_mag")
            g = r.get("raw_g_mean_mag") if g is None else g
            if g is None or float(g) >= g_limit:
                continue
            keep.append(dict(r, g_mag=float(g)))
        return keep

    return cached("gaia_extra_dr4", round(ra, 5), round(dec, 5),
                  round(radius_arcsec, 1), g_limit)(
        lambda: with_retries(_query, what=f"Gaia DR4 unconfirmed detections at {ra:.4f},{dec:.4f}"))


#: One line per DR3 fallback in this process, for a test to copy into its notes
#: (:func:`fallback_notes`).  A fallback must never be silent.
FALLBACKS: list = []


def fallback_notes() -> list:
    """The DR3 fallbacks so far in this process, without repeats."""
    return list(dict.fromkeys(FALLBACKS))


def gaia_cone(ra: float, dec: float, radius_arcsec: float = 120.0,
              g_limit: float = 20.5, release: str | None = None):
    """Gaia sources within ``radius_arcsec``, as a list of dicts.  Cached.

    DR4 (the default) reads the clean ``gaia_source`` joined to the all-source
    astrometry and flag tables; each row also has ``ref_epoch``,
    ``dr3_source_id`` and ``gaia_release``.  DR3 rows have none of the three.

    When DR4 fails or returns no source, the DR3 cone is returned instead (the
    whole cone, never a mix of the two releases).  ``release`` forces one.
    """
    ensure_certificates()
    if (release or GAIA_RELEASE) == "dr4":
        err = None
        try:
            rows = _gaia_cone_dr4(ra, dec, radius_arcsec, g_limit)
        except Exception as exc:  # noqa: BLE001 - DR3 is the fallback
            rows, err = [], exc
        if rows or release == "dr4":
            if err is not None:
                raise err
            return rows
        try:
            dr3 = gaia_cone(ra, dec, radius_arcsec, g_limit, release="dr3")
        except Exception:  # noqa: BLE001 - the DR4 error is the one to report
            dr3 = []
        if dr3 or err is None:
            FALLBACKS.append(f"Gaia DR4 cone at {ra:.4f},{dec:.4f} "
                             + (f"failed ({str(err)[:160]})" if err is not None else "returned no source")
                             + ": the DR3 cone is used")
            return dr3
        raise err
    radius_deg = radius_arcsec / 3600.0

    def _select(rad_deg, extra=""):
        where = (f"WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), "
                 f"CIRCLE('ICRS', {ra:.7f}, {dec:.7f}, {rad_deg:.7f})) "
                 f"AND phot_g_mean_mag < {g_limit}")
        last = None
        for cols in (_GAIA_COLUMNS, _GAIA_COLUMNS_MINIMAL):
            adql = f"SELECT {cols} FROM gaiadr3.gaia_source {where}{extra}"
            if not _esa_gaia_up():
                try:
                    return _gaia_mirror(adql)
                except Exception as exc:  # noqa: BLE001 - retried with fewer columns
                    last = exc
                    continue
            try:
                from astroquery.gaia import Gaia
                # Synchronous, not async: the async endpoint returns HTTP 500
                # on cones this small often enough to be a nuisance.
                job = Gaia.launch_job(adql)
                return _to_dicts(job.get_results())
            except Exception as exc:  # noqa: BLE001 - retried with fewer columns
                last = exc
                try:
                    return _gaia_mirror(adql)
                except Exception:  # noqa: BLE001 - the ESA error is the one to report
                    pass
        raise last

    def _query():
        # The synchronous endpoint stops at SYNC_ROW_CAP rows, in no useful order,
        # and raises nothing: 107 of 20,811 cached cones were cut at exactly that.
        # In a field that dense, keep everything in a smaller circle, where the
        # aperture is, and only the brightest stars further out, since a faint
        # star beyond that cannot contribute.
        rows = _select(radius_deg)
        if len(rows) < SYNC_ROW_CAP:
            return rows
        inner_deg = radius_deg
        inner = rows
        while len(inner) >= SYNC_ROW_CAP:
            inner_deg /= 2.0
            inner = _select(inner_deg)
        bright = _select(radius_deg, " ORDER BY phot_g_mean_mag ASC")
        seen = {r.get("source_id") for r in inner}
        return inner + [r for r in bright if r.get("source_id") not in seen]

    return cached("gaia_cone", round(ra, 5), round(dec, 5),
                  round(radius_arcsec, 1), g_limit)(
        lambda: with_retries(_query, what=f"Gaia cone at {ra:.4f},{dec:.4f}"))


def gaia_source(source_id: int, release: str | None = None):
    """One Gaia row by source_id, or None.  Cached.

    With DR4 the id may be a DR3 (or DR2) one: it is tried as a DR4 id first,
    then through ``dr3_neighbourhood``.  The row then has ``dr3_source_id`` set
    to the id asked for.  When DR4 fails or has no such source, the DR3 row is
    returned with ``gaia_release = "dr3"``.  ``release`` forces one release.
    """
    ensure_certificates()
    if release is None and GAIA_RELEASE == "dr4":
        err = None
        try:
            row = gaia_source(source_id, release="dr4")
        except Exception as exc:  # noqa: BLE001 - DR3 is the fallback
            row, err = None, exc
        if row is not None:
            return row
        try:
            row = gaia_source(source_id, release="dr3")
        except Exception:  # noqa: BLE001 - the DR4 error is the one to report
            row = None
        if row is None and err is not None:
            raise err
        return dict(row, gaia_release="dr3") if row is not None else None
    if (release or GAIA_RELEASE) == "dr4":
        def _query4():
            def _one(sid):
                rows = _gaia_rows(f"SELECT {_GAIA4_COLUMNS} FROM {_GAIA4_FROM} "
                                  f"WHERE g.source_id = {int(sid)}")
                return rows[0] if rows else None
            hits = _gaia_rows(
                f"SELECT source_id, angular_distance FROM gaiadr4.dr3_neighbourhood "
                f"WHERE dr3_source_id = {int(source_id)} "
                f"AND (probable_match = 'true' OR source_id = dr3_source_id)")
            ids = [int(h["source_id"]) for h in
                   sorted(hits, key=lambda h: (int(h["source_id"]) != int(source_id),
                                               float(h.get("angular_distance") or 0.0)))]
            row = None
            for sid in ids or [int(source_id)]:
                row = _one(sid)
                if row:
                    break
            if row:
                row["dr3_source_id"] = int(source_id) if ids else None
                _fill_dr4([row])
            return [row] if row else []
        rows = cached("gaia_source_dr4", _GAIA4_CACHE_VERSION, int(source_id))(
            lambda: with_retries(_query4, what=f"Gaia DR4 source {source_id}"))
        return rows[0] if rows else None

    def _query():
        adql = (f"SELECT {_GAIA_COLUMNS} FROM gaiadr3.gaia_source "
                f"WHERE source_id = {int(source_id)}")
        if not _esa_gaia_up():
            return _gaia_mirror(adql)
        from astroquery.gaia import Gaia
        return _to_dicts(Gaia.launch_job(adql).get_results())

    rows = cached("gaia_source", int(source_id))(
        lambda: with_retries(_query, what=f"Gaia source {source_id}"))
    return rows[0] if rows else None


def _to_dicts(table) -> list:
    """astropy Table -> plain dicts, with masked values as None.

    Plain dicts on purpose: they pickle into the cache without dragging an
    astropy version dependency along with them.
    """
    out = []
    for row in table:
        d = {}
        for c in table.colnames:
            v = row[c]
            if np.ndim(v) > 0:
                # array-valued cell (nss_resolved_pair.physical_flags): kept as text
                d[c] = None if np.all(np.ma.getmaskarray(v)) else str(np.ma.filled(v, -1).tolist())
                continue
            if v is None or (hasattr(v, "mask") and bool(getattr(v, "mask"))):
                d[c] = None
                continue
            try:
                if np.ma.is_masked(v):
                    d[c] = None
                    continue
            except (TypeError, ValueError):
                pass
            if isinstance(v, (np.integer,)):
                d[c] = int(v)
            elif isinstance(v, (np.floating,)):
                d[c] = float(v) if np.isfinite(float(v)) else None
            elif isinstance(v, (np.bool_, bool)):
                d[c] = bool(v)
            else:
                d[c] = str(v)
        out.append(d)
    return out


# --------------------------------------------------------------------------
# TIC


def tic_cone(ra: float, dec: float, radius_arcsec: float = 120.0,
             tmag_limit: float = 19.0):
    """TIC sources within ``radius_arcsec``, as a list of dicts.  Cached."""
    ensure_certificates()

    def _query():
        from astroquery.mast import Catalogs
        import astropy.units as u
        from astropy.coordinates import SkyCoord
        coord = SkyCoord(ra, dec, unit="deg")
        tbl = Catalogs.query_region(coord, radius=radius_arcsec * u.arcsec,
                                    catalog="TIC")
        if tbl is None or len(tbl) == 0:
            return []
        keep = [c for c in ("ID", "ra", "dec", "Tmag", "Vmag", "Jmag", "Kmag",
                            "Teff", "rad", "mass", "logg", "plx", "pmRA",
                            "pmDEC", "objType", "contratio", "disposition",
                            "d", "lumclass", "GAIA", "TWOMASS", "wdflag")
                if c in tbl.colnames]
        tbl = tbl[keep]
        if "Tmag" in tbl.colnames:
            tbl = tbl[~np.isnan(np.asarray(tbl["Tmag"], float))]
            tbl = tbl[np.asarray(tbl["Tmag"], float) < tmag_limit]
        return _to_dicts(tbl)

    return cached("tic_cone", round(ra, 5), round(dec, 5),
                  round(radius_arcsec, 1), tmag_limit)(
        lambda: with_retries(_query, what=f"TIC cone at {ra:.4f},{dec:.4f}"))


# --------------------------------------------------------------------------
# geometry


def row_epoch(row) -> float:
    """The reference epoch of one Gaia row: its ``ref_epoch`` when it has one
    (DR4), else the epoch of the row's release (cached DR3 rows carry neither
    key and are 2016.0 whatever release is in use now)."""
    ep = row.get("ref_epoch")
    try:
        if ep is not None and np.isfinite(float(ep)):
            return float(ep)
    except (TypeError, ValueError):
        pass
    return GAIA_EPOCHS[row.get("gaia_release") or "dr3"]


def propagate_row(row, to_epoch=None):
    """(ra, dec) of a Gaia row moved to ``to_epoch`` from the row's own epoch."""
    return propagate(float(row["ra"]), float(row["dec"]), row.get("pmra"), row.get("pmdec"),
                     from_epoch=row_epoch(row), to_epoch=to_epoch)


def row_ids(row) -> set:
    """Every source id a Gaia row answers to: its own and, for DR4, its DR3 one."""
    out = set()
    for k in ("source_id", "dr3_source_id"):
        try:
            if row.get(k):
                out.add(int(row[k]))
        except (TypeError, ValueError):
            pass
    return out


def propagate(ra, dec, pmra, pmdec, from_epoch=GAIA_EPOCH, to_epoch=None):
    """Move a position by its proper motion, in degrees.

    ``pmra`` is mu_alpha* (already including the cos(dec) factor), in mas/yr,
    as Gaia reports it.
    """
    if to_epoch is None or pmra is None or pmdec is None:
        return ra, dec
    dt = float(to_epoch) - float(from_epoch)
    ra_out = ra + (pmra / 3.6e6) * dt / max(np.cos(np.radians(dec)), 1e-6)
    dec_out = dec + (pmdec / 3.6e6) * dt
    return float(ra_out), float(dec_out)


def separation_arcsec(ra1, dec1, ra2, dec2):
    """Angular separation and its components (dRA*, dDec) in arcseconds."""
    dra = (np.asarray(ra2, float) - ra1) * np.cos(np.radians(dec1)) * 3600.0
    ddec = (np.asarray(dec2, float) - dec1) * 3600.0
    return np.hypot(dra, ddec), dra, ddec


def btjd_to_jyear(btjd: float) -> float:
    """BTJD to Julian year, for propagating proper motions to an observation."""
    return 2000.0 + (btjd + 2457000.0 - 2451545.0) / 365.25


# --------------------------------------------------------------------------
# aperture flux fractions


def aperture_centre(aperture_mask) -> tuple[float, float]:
    """(row, col) of the target inside an extraction aperture mask.

    tessquicklook centres its circular apertures on the star's WCS position,
    which is generally NOT the centre of the cutout array: one star's
    sector-98 aperture is pixels (7..8, 7..8) of a 15x15 cutout, so the star is
    at (7.5, 7.5), and its sector-6 two-pixel aperture puts it at (8, 7.5).
    Assuming the array centre put the drawn aperture a pixel off the star and
    biased every flux fraction.  The lit pixels' centroid is the best estimate
    available without the cutout WCS.
    """
    mask = np.asarray(aperture_mask, float)
    ys, xs = np.nonzero(mask > 0)
    if ys.size == 0:
        ny, nx = mask.shape
        return (ny - 1) / 2.0, (nx - 1) / 2.0
    return float(ys.mean()), float(xs.mean())


def prf_fraction_in_aperture(dx_pix, dy_pix, aperture_mask,
                             fwhm_pix: float = PRF_FWHM_PIXELS,
                             beta: float = PRF_MOFFAT_BETA,
                             pad_pix: int = 6) -> float:
    """Fraction of a source's flux landing inside ``aperture_mask``.

    The source sits ``(dx_pix, dy_pix)`` from the mask centre and is modelled
    as a circular **Moffat**, normalised over a region large enough to contain
    essentially all of it.  See :data:`PRF_MOFFAT_BETA` for why this is not a
    Gaussian: the wings are what decide whether a bright star outside the
    aperture can produce the signal, and a Gaussian has none.

    Still an approximation, and still stated as one in every result that uses
    it -- the real PRF is asymmetric and varies across a camera.  Treat the
    number as an order of magnitude and check anything near a decision
    threshold against the pixels themselves (``pc_centroid``).
    """
    mask = np.asarray(aperture_mask, float)
    if mask.ndim != 2 or mask.sum() <= 0:
        return float("nan")
    ny, nx = mask.shape
    cy, cx = aperture_centre(mask)

    alpha = float(fwhm_pix) / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))

    def _moffat(yy, xx, y0, x0):
        r2 = (xx - x0) ** 2 + (yy - y0) ** 2
        return (1.0 + r2 / alpha ** 2) ** (-beta)

    # Normalise on a grid padded well beyond the mask: a Moffat with beta=2.5
    # keeps ~2% of its flux outside 6 pixels, and leaving that out would
    # inflate every fraction.
    gy, gx = np.indices((ny + 2 * pad_pix, nx + 2 * pad_pix))
    y0, x0 = cy + pad_pix + dy_pix, cx + pad_pix + dx_pix
    total = float(np.sum(_moffat(gy, gx, y0, x0)))
    if not np.isfinite(total) or total <= 0:
        return float("nan")

    ys, xs = np.indices(mask.shape)
    inside = float(np.sum(_moffat(ys, xs, cy + dy_pix, cx + dx_pix)
                          * (mask > 0)))
    return float(np.clip(inside / total, 0.0, 1.0))


def flux_ratio(tmag_neighbour, tmag_target) -> float:
    """Neighbour flux divided by target flux, from TESS magnitudes."""
    if tmag_neighbour is None or tmag_target is None:
        return float("nan")
    return float(10 ** (-0.4 * (float(tmag_neighbour) - float(tmag_target))))


def gaia_g_to_tmag(g, bp_rp=None) -> float:
    """Rough G -> T conversion, for neighbours with no TIC row.

    Stassun et al. (2019) relation, valid for -0.2 < BP-RP < 3.5; falls back
    to ``T = G - 0.5`` outside that, which is good to a few tenths and is
    labelled wherever it is used.
    """
    if g is None:
        return float("nan")
    g = float(g)
    if bp_rp is None or not np.isfinite(bp_rp) or not (-0.2 < bp_rp < 3.5):
        return g - 0.5
    x = float(bp_rp)
    return float(g - (0.00522555 * x ** 3 - 0.0891337 * x ** 2
                      + 0.633923 * x - 0.0324473))


def circular_aperture(radius_pixels: float = 2.5, size: int = 15):
    """A circular pixel mask, for extractions that do not carry their own.

    The 20 s SPOC products in this project record ``aperture_id='spoc_sap'``
    and an empty array: the aperture is the SPOC pipeline's and is not
    propagated.  Rather than fall all the way back to a total-flux ratio,
    which overstates every neighbour, a circular stand-in is used -- and the
    assumption is then **tested**, by checking that the target's computed flux
    share reproduces the dilution the extraction itself measured.  If it does
    not, the aperture assumption is wrong and the caller says so.
    """
    n = int(size)
    c = (n - 1) / 2.0
    ys, xs = np.indices((n, n))
    return (((xs - c) ** 2 + (ys - c) ** 2) <= radius_pixels ** 2).astype(float)


# --------------------------------------------------------------------------
# ExoFOP


#: The whole TOI table, ~8000 rows and 4 MB.  Downloaded once and cached:
#: ExoFOP's per-target endpoints time out often enough that pulling the table
#: and looking rows up locally is both faster and kinder to the service.
TOI_URL = ("https://exofop.ipac.caltech.edu/tess/download_toi.php"
           "?toi=&output=csv&sort=toi")

#: TFOPWG dispositions, expanded.
TFOPWG_DISPOSITIONS = {
    "CP": "confirmed planet",
    "KP": "known planet",
    "PC": "planet candidate",
    "APC": "ambiguous planet candidate",
    "FP": "false positive",
    "FA": "false alarm",
}


def toi_table(max_age_days: float = 7.0):
    """The ExoFOP TOI table as a DataFrame.  Cached, refreshed weekly."""
    def _fetch():
        import io as _io
        import urllib.request
        import pandas as pd
        with urllib.request.urlopen(TOI_URL, timeout=300) as fh:
            raw = fh.read()
        return pd.read_csv(_io.BytesIO(raw))

    return cached("exofop", "toi_table", max_age_days=max_age_days)(
        lambda: with_retries(_fetch, attempts=2, base_delay=10.0,
                             what="ExoFOP TOI table"))


# --------------------------------------------------------------------------
# Gaia variability


def gaia_variability(source_ids) -> dict:
    """Gaia DR3 variability classification and EB membership, batched.

    One query for a whole list of source_ids rather than one per target: at
    30k targets the per-source round trip is the entire cost of the test.

    Returns ``{source_id: {...}}``; sources absent from the variability tables
    simply do not appear, which is the common case -- Gaia classifies only a
    minority of sources as variable.
    """
    ids = sorted({int(s) for s in source_ids if s})
    if not ids:
        return {}
    ensure_certificates()
    if GAIA_RELEASE == "dr4":
        try:
            return _gaia_variability_dr4(ids)
        except Exception:  # noqa: BLE001 - DR3 is the fallback; if it fails too, its error is raised
            pass

    def _rows(adql):
        """ESA when it answers, else the mirror (same tables)."""
        if not _esa_gaia_up():
            return _gaia_mirror(adql)
        from astroquery.gaia import Gaia
        try:
            return _to_dicts(Gaia.launch_job(adql).get_results())
        except Exception:  # noqa: BLE001 - the mirror is the second try
            return _gaia_mirror(adql)

    def _query(chunk):
        in_list = ",".join(str(i) for i in chunk)
        out, failed = {}, []
        try:
            for row in _rows(
                    f"SELECT source_id, best_class_name, best_class_score "
                    f"FROM gaiadr3.vari_classifier_result "
                    f"WHERE source_id IN ({in_list})"):
                out.setdefault(int(row["source_id"]), {}).update(
                    {"class": row.get("best_class_name"),
                     "class_score": row.get("best_class_score")})
        except Exception as exc:  # noqa: BLE001 - one table failing is not fatal
            failed.append(exc)
        try:
            for row in _rows(
                    f"SELECT source_id, frequency, global_ranking "
                    f"FROM gaiadr3.vari_eclipsing_binary "
                    f"WHERE source_id IN ({in_list})"):
                freq = row.get("frequency")
                out.setdefault(int(row["source_id"]), {}).update(
                    {"eclipsing_binary": True,
                     "eb_frequency_per_day": freq,
                     # Gaia's EB frequency is per *orbit*, so the catalogued
                     # period is 1/frequency and is often the half-period a
                     # periodogram finds; both are reported
                     "eb_period_days": (1.0 / freq) if freq else None,
                     "eb_ranking": row.get("global_ranking")})
        except Exception as exc:  # noqa: BLE001
            failed.append(exc)
        if len(failed) == 2:
            # Both lookups failed: an error, not "no variable here".  Raising keeps the empty answer out
            # of the cache (an archive outage was once cached as "not variable").
            raise failed[0]
        return out

    merged = {}
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        merged.update(
            cached("gaia_vari", tuple(chunk))(
                lambda c=chunk: with_retries(lambda: _query(c),
                                             what="Gaia variability")))
    return merged


def _gaia_variability_dr4(ids) -> dict:
    """DR4 variability and binarity for DR3 (or DR4) source ids, batched.

    Keyed by the id that was asked for.  Beyond the DR3 fields (``class``,
    ``class_score``, ``eclipsing_binary``, ``eb_period_days``...), each entry
    may have ``gaia_dr4`` (the DR4 id), ``non_single_star`` (labels),
    ``nss_orbits`` ([{solution_type, period_days}]) and ``planetary_transit``
    ({period_days, depth_mmag, duration_days}: Gaia's own transit candidates).

    DR4's classifier table has one row per classifier and source; the most
    probable class over all of them is kept.  Its eclipsing class is "ECL".
    """
    def _query(chunk):
        in_dr3 = ",".join(str(i) for i in chunk)
        # DR3 id -> DR4 id.  Ids with no neighbourhood row are tried as they are.
        to4 = {}
        for m in sorted(_gaia_rows(
                f"SELECT dr3_source_id, source_id, angular_distance "
                f"FROM gaiadr4.dr3_neighbourhood WHERE dr3_source_id IN ({in_dr3}) "
                f"AND (probable_match = 'true' OR source_id = dr3_source_id)"),
                key=lambda m: (int(m["source_id"]) != int(m["dr3_source_id"]),
                               float(m.get("angular_distance") or 0.0))):
            to4.setdefault(int(m["dr3_source_id"]), int(m["source_id"]))
        asked = {}
        for i in chunk:
            asked.setdefault(to4.get(i, i), []).append(i)
        in4 = ",".join(str(i) for i in asked)
        out, failed, n_tables = {}, [], 0

        def _each(adql):
            nonlocal n_tables
            n_tables += 1
            try:
                for row in _gaia_rows(adql):
                    for i in asked.get(int(row["source_id"]), []):
                        yield out.setdefault(i, {"gaia_dr4": int(row["source_id"])}), row
            except Exception as exc:  # noqa: BLE001 - one table failing is not fatal
                failed.append(exc)

        for d, row in _each(f"SELECT source_id, non_single_star, phot_variable_flag, "
                            f"phot_variable_best_class FROM gaiadr4.all_source_flags "
                            f"WHERE source_id IN ({in4})"):
            labels = nss_labels(row.get("non_single_star"))
            if labels:
                d["non_single_star"] = labels
            if row.get("phot_variable_best_class"):
                d["class"] = str(row["phot_variable_best_class"])
            d["variable_flag"] = row.get("phot_variable_flag")
        for d, row in _each(f"SELECT source_id, classifier_name, classifier_best_class_name, "
                            f"classifier_best_class_prob FROM gaiadr4.vari_classifier_result "
                            f"WHERE source_id IN ({in4})"):
            prob = row.get("classifier_best_class_prob")
            if prob is not None and float(prob) >= float(d.get("class_score") or 0.0):
                d.update({"class": str(row.get("classifier_best_class_name")),
                          "class_score": float(prob),
                          "classifier": row.get("classifier_name")})
        for d, row in _each(f"SELECT source_id, frequency, global_ranking "
                            f"FROM gaiadr4.vari_eclipsing_binary WHERE source_id IN ({in4})"):
            freq = row.get("frequency")
            d.update({"eclipsing_binary": True, "eb_frequency_per_day": freq,
                      "eb_period_days": (1.0 / freq) if freq else None,
                      "eb_ranking": row.get("global_ranking")})
        for d, row in _each(f"SELECT source_id, solution_type, period "
                            f"FROM gaiadr4.nss_two_body_orbit WHERE source_id IN ({in4})"):
            d.setdefault("nss_orbits", []).append(
                {"solution_type": str(row.get("solution_type")),
                 "period_days": row.get("period")})
            if "eclips" in str(row.get("solution_type")).lower():
                d["eclipsing_binary"] = True
                d.setdefault("eb_period_days", row.get("period"))
        for d, row in _each(f"SELECT source_id, transit_period, transit_depth, transit_duration "
                            f"FROM gaiadr4.vari_planetary_transit WHERE source_id IN ({in4})"):
            d["planetary_transit"] = {"period_days": row.get("transit_period"),
                                      "depth_mmag": row.get("transit_depth"),
                                      "duration_days": row.get("transit_duration")}
        if failed:
            # Any table failing is an error, not "nothing there": raising keeps a partial answer out of
            # the cache (an archive outage was once cached as "not variable"; DR4's archive refuses
            # jobs when its queue is full, so this happens).
            raise failed[0]
        # only what says something: a quiet source is absent, as with DR3
        return {i: d for i, d in out.items()
                if d.get("class") or d.get("eclipsing_binary") or d.get("non_single_star")
                or d.get("nss_orbits") or d.get("planetary_transit")}

    merged = {}
    for i in range(0, len(ids), 200):
        chunk = ids[i:i + 200]
        merged.update(
            cached("gaia_vari_dr4", tuple(chunk))(
                lambda c=chunk: with_retries(lambda: _query(c), what="Gaia DR4 variability")))
    return merged


# --------------------------------------------------------------------------
# Gaia DR4 binarity: every table that says "this is not a single star"

#: DR4 tables only ESA serves (the Heidelberg mirror has 58 of ESA's 120).
#: When ESA is down these are reported as not consulted instead of failing.
GAIA_ESA_ONLY_TABLES = {"nss_acceleration_astro", "gaia_source_environment"}

#: Detail tables asked at once.  ESA rejects jobs when its synchronous queue is
#: full, so this stays small.
GAIA_PARALLEL_QUERIES = 4

#: RV scatter flag, from our calibration on young stars: robust RV
#: unit-weight error above this, for G_RVS < 12 and no emission lines, flagged
#: 0/26 planet hosts from our survey and 4/20 known young spectroscopic binaries.  It is
#: not valid for T Tauri stars or full discs, which this module cannot tell.
RV_UWE_ROBUST_FLAG = 8.0
RV_UWE_MAX_GRVS = 12.0
#: Fraction of RVS transits with a double-lined spectrum above which it is said.
DOUBLE_LINED_FRACTION_FLAG = 0.1
#: A Gaia period "matches" a candidate period within this fraction at a ratio
#: of 1/2, 1 or 2 (Gaia's period is the orbit; a transit search often finds half).
PERIOD_MATCH_FRAC = 0.01


class _Partial(Exception):
    """A binarity answer with tables missing: returned, never cached."""


def gaia_binarity(rows, deep_ids=()) -> dict:
    """Everything DR4 says about the multiplicity of these sources.  Cached.

    ``rows`` are DR4 rows from :func:`gaia_cone` / :func:`gaia_source`; their
    flag columns decide which tables are worth asking (a query costs 10-25 s):

    * ``non_single_star`` set, or astrometry taken from an NSS solution ->
      nss_two_body_orbit, nss_multiple_orbits, nss_acceleration_astro,
      nss_non_linear_spectro, nss_vim_fl, nss_resolved_pair (as either
      member) and rvs_two_body_orbit.  The flag misses a bit for a few
      thousand Eclipsing-Spectro solutions (DR4 known issue) but is still
      non-zero for them, so the gate holds.
    * photometrically variable -> vari_summary, then vari_eclipsing_binary,
      vari_compact_companion and vari_planetary_transit where it points.
    * ``deep_ids`` (the target): all_source_rvs for the RV scatter, and
      gaia_source_environment for companions Gaia's image analysis resolved.

    Returns ``{source_id: entry}`` for every row, each entry a dict of lists
    (``orbits``, ``accelerations``, ``resolved_pairs``, ``spectro_trends``,
    ``vim``, ``rvs_orbits``, ``sea_companions``) and dicts (``eclipsing``,
    ``compact_companion``, ``planetary_transit``, ``rvs``), plus
    ``tables_unavailable``.  Empty lists mean "asked, nothing there".  DR3 rows
    get an empty entry.  A failed table raises (nothing partial is cached),
    except ESA-only tables while ESA is down.
    """
    rows = [r for r in rows if r.get("source_id")]
    blank = lambda: {"orbits": [], "accelerations": [], "resolved_pairs": [], "spectro_trends": [],  # noqa: E731
                     "vim": [], "rvs_orbits": [], "sea_companions": [], "eclipsing": None,
                     "compact_companion": None, "planetary_transit": None, "rvs": None,
                     "tables_unavailable": []}
    out = {int(r["source_id"]): blank() for r in rows}
    dr4 = [r for r in rows if r.get("gaia_release") == "dr4"]
    if not dr4:
        return out
    ensure_certificates()
    deep = sorted({int(i) for i in deep_ids if i} & set(out))
    nss_ids = sorted(int(r["source_id"]) for r in dr4
                     if (r.get("non_single_star") or 0) or str(r.get("astrometry_origin") or "").startswith("nss"))
    var_ids = sorted(int(r["source_id"]) for r in dr4
                     if str(r.get("phot_variable_flag") or "").upper() == "VARIABLE")
    sea_ids = [i for i in deep if next(r for r in dr4 if int(r["source_id"]) == i).get("sea_env_flag") in (1, 3)]
    if not (nss_ids or var_ids or deep):
        return out

    def _query():
        res = {i: blank() for i in set(nss_ids) | set(var_ids) | set(deep)}
        unavailable = []

        def ask(table, cols, ids, where=None):
            if not ids:
                return []
            if table in GAIA_ESA_ONLY_TABLES and not _esa_gaia_up():
                unavailable.append(table)
                return []
            cond = where or f"source_id IN ({','.join(str(i) for i in ids)})"
            # patient: ESA answers "server overloaded" for minutes at a time since the release
            return with_retries(lambda: _gaia_rows(f"SELECT {cols} FROM gaiadr4.{table} WHERE {cond}"),
                                attempts=6, base_delay=6.0, what=f"Gaia DR4 {table}")

        in_nss = ",".join(str(i) for i in nss_ids)
        in_sea = ",".join(str(i) for i in sea_ids)
        # (table, columns, ids, where): asked together, a few at a time -- each takes 10-30 s
        jobs = {
            "nss_two_body_orbit": ("source_id, solution_type, period, eccentricity, significance", nss_ids, None),
            "nss_multiple_orbits": ("source_id, solution_type, period, period2, significance", nss_ids, None),
            "nss_acceleration_astro": ("source_id, solution_type, significance", nss_ids, None),
            "nss_non_linear_spectro": ("source_id, solution_type, gof AS significance", nss_ids, None),
            "nss_vim_fl": ("source_id, solution_type, significance", nss_ids, None),
            "nss_resolved_pair": ("source_id, source_id_secondary, solution_type, separation, position_angle, "
                                  "physical_flags", nss_ids,
                                  f"source_id IN ({in_nss}) OR source_id_secondary IN ({in_nss})"),
            "rvs_two_body_orbit": ("source_id, period, semi_amplitude_primary, eccentricity", nss_ids, None),
            "vari_summary": ("source_id, in_vari_eclipsing_binary, in_vari_compact_companion, "
                             "in_vari_planetary_transit", var_ids, None),
            "all_source_rvs": ("source_id, rv_uwe_robust, rv_uwe, rv_amplitude_robust, rv_nb_transits, grvs_mag, "
                               "fraction_emission_lines, fraction_double_lined, rv_assumed_sb2, "
                               "rv_renormalised_gof", deep, None),
            "gaia_source_environment": ("source_id, parent_source_id, distance_to_parent_source, phot_g_mean_mag, "
                                        "matched_to_parent", sea_ids, f"parent_source_id IN ({in_sea})"),
        }

        def ask_many(tables):
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(GAIA_PARALLEL_QUERIES) as ex:
                futs = {t: ex.submit(ask, t, *jobs[t]) for t in tables if jobs[t][1]}
                return {t: (futs[t].result() if t in futs else []) for t in tables}

        got = ask_many(list(jobs))
        for r in got["nss_two_body_orbit"]:
            res[int(r["source_id"])]["orbits"].append(
                {"table": "nss_two_body_orbit", "solution_type": str(r.get("solution_type")),
                 "period_days": r.get("period"), "eccentricity": r.get("eccentricity"),
                 "significance": r.get("significance")})
        for r in got["nss_multiple_orbits"]:
            for k in ("period", "period2"):
                res[int(r["source_id"])]["orbits"].append(
                    {"table": "nss_multiple_orbits", "solution_type": str(r.get("solution_type")),
                     "period_days": r.get(k), "significance": r.get("significance")})
        for key, table in (("accelerations", "nss_acceleration_astro"), ("spectro_trends", "nss_non_linear_spectro"),
                           ("vim", "nss_vim_fl")):
            for r in got[table]:
                res[int(r["source_id"])][key].append(
                    {"solution_type": str(r.get("solution_type")), "significance": r.get("significance")})
        for r in got["nss_resolved_pair"]:
            a_, b_ = int(r["source_id"]), int(r["source_id_secondary"])
            sep = r.get("separation")
            for me, other, role in ((a_, b_, "primary"), (b_, a_, "secondary")):
                if me in res:
                    res[me]["resolved_pairs"].append(
                        {"companion_gaia_id": other, "role": role, "solution_type": str(r.get("solution_type")),
                         "separation_arcsec": float(sep) / 1000.0 if sep is not None else None,
                         "position_angle_deg": r.get("position_angle"),
                         "physical_flags": r.get("physical_flags")})
        for r in got["rvs_two_body_orbit"]:
            res[int(r["source_id"])]["rvs_orbits"].append(
                {"period_days": r.get("period"), "semi_amplitude_kms": r.get("semi_amplitude_primary"),
                 "eccentricity": r.get("eccentricity")})
        for r in got["all_source_rvs"]:
            res[int(r["source_id"])]["rvs"] = {k: v for k, v in r.items() if k != "source_id"}
        for r in got["gaia_source_environment"]:
            par = int(r["parent_source_id"])
            if int(r["source_id"]) != par and par in res:
                d = r.get("distance_to_parent_source")
                res[par]["sea_companions"].append(
                    {"gaia_id": int(r["source_id"]),
                     "separation_arcsec": float(d) / 1000.0 if d is not None else None,
                     "g_mag": r.get("phot_g_mean_mag")})

        summary = got["vari_summary"]

        def _in(col):
            return sorted(int(r["source_id"]) for r in summary if r.get(col) in (True, 1, "true", "True", "1"))
        jobs.update({
            "vari_eclipsing_binary": ("source_id, frequency, global_ranking, derived_primary_ecl_depth",
                                      _in("in_vari_eclipsing_binary"), None),
            "vari_compact_companion": ("source_id, period", _in("in_vari_compact_companion"), None),
            "vari_planetary_transit": ("source_id, transit_period, transit_depth, transit_duration",
                                       _in("in_vari_planetary_transit"), None)})
        got = ask_many(["vari_eclipsing_binary", "vari_compact_companion", "vari_planetary_transit"])
        for r in got["vari_eclipsing_binary"]:
            freq = r.get("frequency")
            res[int(r["source_id"])]["eclipsing"] = {
                "period_days": (1.0 / float(freq)) if freq else None, "ranking": r.get("global_ranking"),
                "primary_depth_mag": r.get("derived_primary_ecl_depth")}
        for r in got["vari_compact_companion"]:
            res[int(r["source_id"])]["compact_companion"] = {"period_days": r.get("period")}
        for r in got["vari_planetary_transit"]:
            res[int(r["source_id"])]["planetary_transit"] = {
                "period_days": r.get("transit_period"), "depth_mmag": r.get("transit_depth"),
                "duration_days": r.get("transit_duration")}
        for e in res.values():
            e["tables_unavailable"] = sorted(set(unavailable))
        return res

    holder = {}

    def _run():
        holder["v"] = _query()
        if any(e["tables_unavailable"] for e in holder["v"].values()):
            raise _Partial()
        return holder["v"]

    try:
        res = cached("gaia_binarity_dr4", 1, tuple(nss_ids), tuple(var_ids), tuple(deep))(_run)
    except _Partial:
        res = holder["v"]
    out.update(res)
    return out


def period_relation(p_gaia, p_candidate):
    """(ratio, matches): Gaia period over candidate period, and whether they agree at 1/2, 1 or 2."""
    try:
        ratio = float(p_gaia) / float(p_candidate)
    except (TypeError, ValueError, ZeroDivisionError):
        return None, False
    if not np.isfinite(ratio) or ratio <= 0:
        return None, False
    return ratio, any(abs(ratio / k - 1.0) < PERIOD_MATCH_FRAC for k in (0.5, 1.0, 2.0))


def binarity_findings(row, entry=None, period=None) -> list:
    """What Gaia DR4 says about one source's multiplicity, as a list of findings.

    Each finding is ``{"key", "strength", "text"}`` plus ``period_days`` and
    ``period_matches_candidate`` where Gaia gives a period.  ``strength`` is
    "solved" (Gaia fitted or classified a binary: an orbit, an acceleration, a
    bound resolved pair, eclipses, a double-lined spectrum) or "hint" (a
    statistic that a companion would raise but so do other things on a young
    star).  RUWE, excess noise and the IPD statistics are NOT here: pc_astrometry
    has its own thresholds for them.  Pure function of its inputs.
    """
    e = entry or {}
    out = []

    def add(key, strength, text, p=None):
        f = {"key": key, "strength": strength, "text": text}
        if p is not None:
            ratio, match = period_relation(p, period) if period else (None, False)
            f.update({"period_days": float(p), "period_ratio_to_candidate": ratio,
                      "period_matches_candidate": bool(match)})
            f["text"] += f" at P = {float(p):.5f} d" + (
                " (MATCHES the candidate period)" if match else "")
        out.append(f)

    labels = nss_labels(row.get("non_single_star"))
    for o in e.get("orbits") or []:
        add("nss_orbit", "solved", f"orbit solution {o['solution_type']}", o.get("period_days"))
    for a in e.get("accelerations") or []:
        add("nss_acceleration", "solved", f"astrometric acceleration solution {a['solution_type']}")
    for t in e.get("spectro_trends") or []:
        add("nss_spectro_trend", "solved", f"spectroscopic trend solution {t['solution_type']}")
    for v in e.get("vim") or []:
        add("nss_vim", "solved", f"variability-induced-mover solution {v['solution_type']}")
    for rp in e.get("resolved_pairs") or []:
        sep = rp.get("separation_arcsec")
        add("nss_resolved_pair", "solved",
            f"bound resolved pair ({rp['solution_type']}) with Gaia {rp['companion_gaia_id']}"
            + (f" at {sep:.2f} arcsec" if sep is not None else ""))
    for o in e.get("rvs_orbits") or []:
        add("rvs_orbit", "solved", "RVS spectroscopic orbit"
            + (f" (K = {float(o['semi_amplitude_kms']):.1f} km/s)" if o.get("semi_amplitude_kms") else ""),
            o.get("period_days"))
    if e.get("eclipsing"):
        add("vari_eclipsing_binary", "solved", "eclipsing binary in Gaia's variability analysis",
            e["eclipsing"].get("period_days"))
    elif str(row.get("phot_variable_best_class") or "").upper() == "ECL":
        add("vari_class_ecl", "solved", "classified as an eclipsing binary (ECL) by Gaia")
    if str(row.get("phot_variable_best_class") or "").upper() == "ELL" and not e.get("compact_companion"):
        add("vari_class_ell", "hint", "classified as an ellipsoidal variable (ELL) by Gaia")
    if e.get("compact_companion"):
        add("vari_compact_companion", "solved", "ellipsoidal variable with a compact-companion candidate",
            e["compact_companion"].get("period_days"))
    if e.get("planetary_transit"):
        add("vari_planetary_transit", "hint", "Gaia's own planetary-transit candidate",
            e["planetary_transit"].get("period_days"))
    rvs = e.get("rvs") or {}
    if row.get("rv_assumed_sb2") or rvs.get("rv_assumed_sb2"):
        add("rv_assumed_sb2", "solved", "RVS pipeline treated the spectrum as double-lined (SB2)")
    fdl = row.get("fraction_double_lined")
    fdl = rvs.get("fraction_double_lined") if fdl is None else fdl
    if fdl is not None and float(fdl) > DOUBLE_LINED_FRACTION_FLAG:
        add("fraction_double_lined", "hint", f"{float(fdl):.0%} of RVS transits look double-lined")
    uwe, grvs = rvs.get("rv_uwe_robust"), rvs.get("grvs_mag", row.get("grvs_mag"))
    fem = rvs.get("fraction_emission_lines", row.get("fraction_emission_lines"))
    if (uwe is not None and float(uwe) > RV_UWE_ROBUST_FLAG and grvs is not None
            and float(grvs) < RV_UWE_MAX_GRVS and not (fem or 0)):
        add("rv_uwe_robust", "hint", f"RV scatter {float(uwe):.1f}x its errors (rv_uwe_robust; not "
                                     f"valid for T Tauri stars or discs)")
    sea = SEA_ENV.get(row.get("sea_env_flag"))
    if sea in ("multiple sources", "extended, with additional sources"):
        comps = e.get("sea_companions") or []
        add("sea_environment", "hint", f"Gaia's image analysis finds {sea}" + (
            ": " + ", ".join(f"{c['separation_arcsec']:.2f} arcsec (G = {float(c['g_mag']):.1f})"
                             for c in comps[:3] if c.get("separation_arcsec") is not None and c.get("g_mag") is not None)
            if comps else ""))
    if row.get("duplicated_source"):
        add("duplicated_source", "hint", "duplicated_source is set (two detections merged within 0.12 arcsec)")
    # the flag itself, for whatever it says that no table explained
    explained = {"astrometric binary": ("nss_orbit", "nss_acceleration", "nss_vim"),
                 "spectroscopic binary": ("nss_orbit", "nss_spectro_trend", "rvs_orbit"),
                 "eclipsing binary": ("nss_orbit", "vari_eclipsing_binary"),
                 "resolved astrometric binary": ("nss_resolved_pair",)}
    have = {f["key"] for f in out}
    for lab in labels:
        if not have & set(explained.get(lab, ())):
            add("non_single_star_flag", "solved", f"non_single_star flag: {lab}")
    return out
