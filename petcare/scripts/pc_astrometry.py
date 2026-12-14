"""pc_astrometry -- is there an unresolved companion?

Gaia DR4 (since 0.4.0), high value.  Gaia's astrometric solution assumes a single
star moving in a straight line; a companion inside roughly an arcsecond makes
the photocentre wobble, and the solution degrades in a characteristic way.
This catches companions **no centroid shift and no seeing-limited image will
ever resolve** -- which is precisely the regime where a blend is hardest to
rule out and most likely to matter.

What is read:

* ``ruwe`` -- the renormalised unit weight error.  Above ~1.4 the single-star
  solution does not fit, and binarity is the usual reason.
* ``astrometric_excess_noise`` and its significance -- the scatter the model
  cannot explain, in mas.  The significance matters as much as the value: a
  large excess noise with a significance below 2 is not a detection.
* ``ipd_frac_multi_peak`` and ``ipd_gof_harmonic_amplitude`` -- image-parameter
  diagnostics sensitive to a resolved-but-blended second peak, reaching in to
  ~0.15 arcsec where RUWE is already saturated.
* ``non_single_star`` -- Gaia's own binary flag, when the solution converged.
  In DR4 a bit mask (astrometric / spectroscopic / eclipsing / resolved
  astrometric binary), reported in words.
* DR4 only: every DR4
  table that says the target is not single, through
  ``catalogs.gaia_binarity`` -- orbit, acceleration, spectroscopic-trend and
  resolved-pair solutions, eclipsing-binary and ellipsoidal classifications,
  RVS orbits, the double-lined flags, the calibrated RV scatter and the
  source-environment analysis.  Each is listed under ``gaia_binarity`` as
  "solved" (Gaia fitted or classified a binary) or "hint", with Gaia's period
  compared with the candidate's: ``gaia_period_match`` is true when a Gaia
  eclipsing or orbital period equals the candidate period (or half or twice
  it), which is the hierarchical or on-target eclipsing binary case.
  All FLAG: what a match should do to the verdict is the survey's decision.
  DR4's ``gaia_source`` has no ``astrometric_excess_noise_sig`` and no
  ``rv_amplitude_robust``, so those two checks do not fire on DR4 rows.
* ``rv_amplitude_robust`` and the RV scatter -- a spectroscopic companion.

**This flags, it does not fail.**  Young stars are photometrically and
astrometrically noisy for reasons that have nothing to do with companions --
spots move the photocentre, discs scatter light, and the target sample is
selected for youth.  An elevated RUWE says "there may be a second star here",
which changes what follow-up is worth doing; it does not refute a transit.

**Gaia DR4, DR3 as the fallback.**  Like every test that reads Gaia, this one
reads DR4 through ``catalogs``.  When the DR4 archive does not answer or has no
row for the star, the DR3 row is used instead and ``metrics.gaia_release`` says so.

**The plot (0.5.0).**  Left: the astrometric numbers against their flag
thresholds.  Right: Gaia's own binary tables, one line each, saying whether the
star is in it and with what period or separation -- a star Gaia solved as a
binary makes a transit on it a hierarchical-eclipsing-binary suspect, and that
must not be hidden in a truncated header line.

**Residual image (0.4.0, context only).**  For stars bright enough to have
one (G < ~13), the DR4 residual image (the stacked Gaia windows with the
star's PSF subtracted, +-1.5 arcsec) is searched for close companions with
``gaia_resid`` and drawn as ``residual_image.png``.  The detections are
listed under ``metrics.residual_image``.  They do not enter the status.

    python -m petcare.scripts.pc_astrometry --tic 410214986
"""

from __future__ import annotations

import sys

import numpy as np

from .. import catalogs
from .. import cli, gaia_resid
from ..plotting import C_BAD, C_MODEL, C_OK, annotate_status, figure, save
from ..result import Result

TEST = "astrometry"
VERSION = "0.5.0"

#: The conventional RUWE threshold for a poor single-star fit.
RUWE_FLAG = 1.4

#: ...and the value above which the solution is badly wrong rather than noisy.
RUWE_STRONG = 2.0

#: Excess noise (mas) and its significance, both needed.  A large excess noise
#: at low significance is a poorly-constrained solution, not a companion.
EXCESS_NOISE_MAS_FLAG = 0.5
EXCESS_NOISE_SIG_FLAG = 2.0

#: Fraction of windows with multiple peaks, above which a second source is
#: being resolved inside the Gaia window.  Gaia publishes
#: ``ipd_frac_multi_peak`` as an integer **percent**, not a fraction, and
#: reading it as a fraction flags every star in the sample at "100%".
IPD_MULTI_PEAK_FLAG = 0.02
IPD_PERCENT_COLUMNS = ("ipd_frac_multi_peak", "ipd_frac_odd_win")

#: G_RVS limit for reading DR4's rv_amplitude_robust (DR3 gave it only for G_RVS < 12).
RV_AMP_MAX_GRVS = 12.0


def add_arguments(ap):
    g = ap.add_argument_group("astrometry")
    g.add_argument("--search-radius", type=float, default=5.0,
                   help="arcseconds, when the Gaia source must be found by "
                        "position rather than by source_id")
    return ap


def run(ctx: cli.Context) -> Result:
    r = ctx.result(TEST, VERSION)
    a = ctx.args

    star = ctx.star
    gaia_id = ctx.target.gaia_dr3 or star.gaia_dr3
    row, how = None, None

    if gaia_id:
        try:
            row = catalogs.gaia_source(int(gaia_id), release=catalogs.GAIA_RELEASE)
            how = f"source_id {int(gaia_id)}"
        except Exception as exc:  # noqa: BLE001 - an outage is not a verdict
            r.provenance.setdefault("notes", []).append(
                f"Gaia DR4 source query failed: {exc}")
        if row is None:
            # DR4 did not answer (or has no counterpart): the DR3 row keeps the test alive
            try:
                row = catalogs.gaia_source(int(gaia_id), release="dr3")
                if row is not None:
                    row = dict(row, gaia_release="dr3")
                    how = f"source_id {int(gaia_id)} (Gaia DR3: no DR4 row was returned)"
                    r.provenance.setdefault("notes", []).append(
                        "Gaia DR4 gave no row for this star; the DR3 row is used")
            except Exception as exc:  # noqa: BLE001
                r.provenance.setdefault("notes", []).append(
                    f"Gaia DR3 source query failed: {exc}")

    if row is None:
        ra, dec = ctx.target.ra or star.ra, ctx.target.dec or star.dec
        if not cli.require(r, ra is not None and dec is not None,
                           "no Gaia source_id and no coordinates to search by"):
            return r
        radius = float(getattr(a, "search_radius", 5.0))
        try:
            cone = catalogs.gaia_cone(ra, dec, radius)
        except Exception as exc:  # noqa: BLE001
            return r.inconclusive(f"Gaia query failed: {exc}")
        if not cli.require(r, bool(cone),
                           f"no {catalogs.GAIA_LABEL} source within {radius:.0f} arcsec of "
                           f"{ra:.5f}, {dec:.5f}"):
            r.set_self_check(False, "no Gaia source")
            return r
        row = min(cone, key=lambda x: x.get("phot_g_mean_mag") or 99)
        how = (f"brightest of {len(cone)} Gaia source(s) within "
               f"{radius:.0f} arcsec")

    r.set_provenance(lightcurve=None, gaia_source_id=row.get("source_id"),
                     identified_by=how)
    r.set_noise(None, "not applicable: this is a catalogue test")

    ruwe = _f(row.get("ruwe"))
    aen = _f(row.get("astrometric_excess_noise"))
    aen_sig = _f(row.get("astrometric_excess_noise_sig"))
    multi = _percent(row.get("ipd_frac_multi_peak"))
    harm = _f(row.get("ipd_gof_harmonic_amplitude"))
    nss = row.get("non_single_star")
    nss_words = catalogs.nss_labels(nss)
    sea = catalogs.SEA_ENV.get(row.get("sea_env_flag"))
    findings, entry, tables_not_read = [], {}, False
    if row.get("gaia_release") == "dr4":
        try:
            entry = catalogs.gaia_binarity([row], deep_ids=[row["source_id"]]).get(
                int(row["source_id"])) or {}
        except Exception as exc:  # noqa: BLE001 - the flags in the row are still used
            tables_not_read = True
            r.provenance.setdefault("notes", []).append(
                f"Gaia DR4 binarity tables not read ({exc}); findings below use the row's flags only")
        findings = catalogs.binarity_findings(row, entry, ctx.candidate.period)
    # The DR4 RV-scatter statistic (rv_uwe_robust) is still being calibrated on
    # young stars and is not ready to flag anything.  It is recorded, not used.
    rv_scatter_unused = [f for f in findings if f["key"] == "rv_uwe_robust"]
    findings = [f for f in findings if f["key"] != "rv_uwe_robust"]
    solved = [f for f in findings if f["strength"] == "solved"]
    matched = [f for f in findings if f.get("period_matches_candidate")]

    rv_amp = _f(row.get("rv_amplitude_robust"))
    if rv_amp is None and entry.get("rvs"):
        # DR3 published this amplitude for bright stars only; DR4's all_source_rvs has it for
        # faint ones too, where it is noise (hundreds of km/s at G_RVS ~ 13).  Same
        # magnitude limit as DR3, so the >10 km/s rule below means what it did before.
        grvs = _f(entry["rvs"].get("grvs_mag"))
        if grvs is not None and grvs < RV_AMP_MAX_GRVS:
            rv_amp = _f(entry["rvs"].get("rv_amplitude_robust"))
    rv_err = _f(row.get("radial_velocity_error"))
    n_rv = row.get("rv_nb_transits")
    plx = _f(row.get("parallax"))
    plx_err = _f(row.get("parallax_error"))

    r.metrics.update({
        "gaia_release": row.get("gaia_release") or "dr3",
        "gaia_id": row.get("source_id"),
        "gaia_dr3": (row.get("dr3_source_id") if row.get("gaia_release") == "dr4"
                     else row.get("source_id")),
        "identified_by": how,
        "non_single_star_labels": nss_words,
        "gaia_binarity": findings,
        "gaia_binary_solved": bool(solved),
        "gaia_period_match": bool(matched),
        "gaia_binarity_tables_unavailable": entry.get("tables_unavailable") or [],
        "gaia_binarity_tables_not_read": tables_not_read,
        "gaia_rvs": entry.get("rvs"),
        "gaia_rv_scatter_not_used": rv_scatter_unused,
        "sea_env_flag": row.get("sea_env_flag"), "sea_environment": sea,
        "sea_num_components": row.get("sea_num_components"),
        "rv_assumed_sb2": row.get("rv_assumed_sb2"),
        "fraction_double_lined": _f(row.get("fraction_double_lined")),
        "blended": row.get("blended"),
        "astrometry_origin": row.get("astrometry_origin"),
        "astrometry_filled_from_all_source": row.get("astrometry_filled_from_all_source"),
        "unreliable_astrometry": row.get("unreliable_astrometry"),
        "g_mag": _f(row.get("phot_g_mean_mag")), "bp_rp": _f(row.get("bp_rp")),
        "ruwe": ruwe,
        "astrometric_excess_noise_mas": aen,
        "astrometric_excess_noise_sig": aen_sig,
        "astrometric_gof_al": _f(row.get("astrometric_gof_al")),
        "astrometric_n_good_obs_al": row.get("astrometric_n_good_obs_al"),
        "ipd_frac_multi_peak": multi,
        "ipd_frac_odd_win": _percent(row.get("ipd_frac_odd_win")),
        "ipd_note": "Gaia publishes these two as integer percentages; "
                    "they are reported here as fractions",
        "ipd_gof_harmonic_amplitude": harm,
        "duplicated_source": row.get("duplicated_source"),
        "non_single_star": nss,
        "radial_velocity": _f(row.get("radial_velocity")),
        "radial_velocity_error": rv_err,
        "rv_nb_transits": n_rv,
        "rv_amplitude_robust": rv_amp,
        "vbroad": _f(row.get("vbroad")),
        "parallax": plx, "parallax_error": plx_err,
        "distance_pc": _f(1000.0 / plx) if plx and plx > 0 else None,
    })

    # ---- DR4 residual image: context only, never part of the status -------
    resid = {"status": "not-run", "reason": None, "detections": []}
    try:
        sid = row.get("source_id") if row.get("gaia_release") == "dr4" else gaia_id
        resid = gaia_resid.companions(
            int(sid) if sid else None, g_mag=_f(row.get("phot_g_mean_mag")),
            ra=_f(row.get("ra")), dec=_f(row.get("dec")),
            pmra=_f(row.get("pmra")), pmdec=_f(row.get("pmdec")), epoch=catalogs.row_epoch(row),
            timeout_s=120.0)
    except Exception as exc:  # noqa: BLE001 - context must never break the test
        resid = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:300], "detections": []}
    r.metrics["residual_image"] = dict(
        resid, note="context only: not used in the status; separations to +-1.5 arcsec, "
                    "Delta-m on the 832 nm speckle scale (+-0.4 mag); see petcare/gaia_resid.py")

    # ---- self-check -------------------------------------------------------
    checks, ok = [], True
    n_obs = row.get("astrometric_n_good_obs_al")
    if n_obs is not None:
        checks.append(f"{n_obs} good along-scan observations")
        if int(n_obs) < 50:
            checks.append("too few astrometric observations for RUWE to mean "
                          "anything")
            ok = False
    if row.get("astrometry_filled_from_all_source"):
        checks.append(f"gaia_source takes this star's astrometry from "
                      f"{row.get('astrometry_origin')}; RUWE and proper motion are the "
                      f"single-star solution's, from all_source_astrometry")
    if ruwe is None and not nss:
        checks.append("no RUWE in the Gaia row")
        ok = False
    g = _f(row.get("phot_g_mean_mag"))
    if g is not None and g < 4:
        checks.append(f"G = {g:.1f} is bright enough that Gaia's astrometric "
                      f"diagnostics are saturated and unreliable")
        ok = False
    if row.get("duplicated_source"):
        checks.append("duplicated_source is set: Gaia had trouble with this "
                      "source, which is itself a hint of multiplicity")
    r.set_self_check(ok, "; ".join(checks) or "Gaia row present")

    # ---- the verdict ------------------------------------------------------
    hits = []
    if ruwe is not None and ruwe > RUWE_FLAG:
        hits.append(f"RUWE = {ruwe:.2f}")
    if (aen is not None and aen > EXCESS_NOISE_MAS_FLAG and
            aen_sig is not None and aen_sig > EXCESS_NOISE_SIG_FLAG):
        hits.append(f"excess noise {aen:.2f} mas at {aen_sig:.0f} sigma")
    if multi is not None and multi > IPD_MULTI_PEAK_FLAG:
        hits.append(f"{multi:.0%} of windows show multiple peaks")
    if findings:
        hits.extend(f["text"] for f in findings)
    elif nss:
        hits.append(f"Gaia non_single_star = {nss}"
                    + (f" ({', '.join(nss_words)})" if nss_words else ""))
    if rv_amp is not None and rv_amp > 10:
        hits.append(f"robust RV amplitude {rv_amp:.1f} km/s")

    # Gaia's own binary solution is at least as strong a statement as RUWE > 2
    ruwe_strong_equivalent = bool(solved or nss)
    context = (f"RUWE = {ruwe:.2f}" if ruwe is not None else "no RUWE") + \
              (f", excess noise {aen:.2f} mas" if aen is not None else "") + \
              (f" ({aen_sig:.0f} sigma)" if aen_sig is not None else "")

    if not ok:
        r.inconclusive("self-check failed: " + r.self_check["detail"])
    elif not hits:
        r.passed(f"no astrometric sign of a companion: {context}. "
                 f"This constrains companions inside ~1 arcsec, which imaging "
                 f"and centroids cannot reach; it says nothing about wider ones.")
    elif matched:
        r.flag("GAIA PERIOD MATCH: Gaia has a binary at the candidate's period on this star: "
               + "; ".join(hits) + ". FLAG ONLY here -- this is the on-target or hierarchical "
               "eclipsing binary case and the survey decides what it does to the verdict.")
    elif ruwe_strong_equivalent:
        r.flag("Gaia itself solved or classified this star as a binary: " + "; ".join(hits) +
               ". FLAG ONLY -- a companion dilutes the transit and can be the "
               "eclipsing star, but does not by itself refute the candidate.")
    elif ruwe is not None and ruwe > RUWE_STRONG:
        r.flag("the single-star astrometric solution fails badly: "
               + "; ".join(hits) + ". An unresolved companion is the usual "
               "cause. FLAG ONLY -- young stars are astrometrically noisy for "
               "reasons unrelated to multiplicity, and this does not refute a "
               "transit; it changes what follow-up is worth doing.")
    else:
        r.flag("possible unresolved companion: " + "; ".join(hits) +
               ". FLAG ONLY -- see the note in the test docstring.")

    if ctx.make_plots:
        try:
            _plot(ctx, r)
        except Exception as exc:  # noqa: BLE001
            r.provenance.setdefault("notes", []).append(f"plotting failed: {exc!r}")
        try:
            _plot_residual(ctx, r, resid)
        except Exception as exc:  # noqa: BLE001
            r.provenance.setdefault("notes", []).append(f"residual-image plot failed: {exc!r}")
    return r


def _plot_residual(ctx, r, resid):
    """residual_image.png, only when Gaia DR4 has a residual image for the star."""
    if resid.get("status") != "ok" or not resid.get("dr4_source_id"):
        return
    img = gaia_resid.fetch_residual_image(int(resid["dr4_source_id"]), timeout_s=120.0)   # cached by companions()
    if img is None:
        return
    m = r.metrics
    dets = resid.get("detections") or []
    lines = [f"{k + 1}: {d['sep_arcsec']:.2f} arcsec, PA {d['pa_deg']:.0f} deg, z = {d['z']:.0f}, "
             + (f"Delta-m(832 nm) ~ {d['dmag_832']:.1f}" if d.get("dmag_832") is not None else "no flux fit")
             + f" [{d['quality']}]" for k, d in enumerate(dets)]
    ruwe = m.get("ruwe")
    head = (f"Gaia DR4 residual image: TIC {ctx.target.tic}  (G = {m.get('g_mag'):.2f}, "
            + (f"RUWE = {ruwe:.2f}, " if ruwe is not None else "") + f"DR4 {resid['dr4_source_id']})   "
            "CONTEXT ONLY, no test verdict")
    body = ("   ".join(lines) if lines else
            f"no source above z = {gaia_resid.Z_DETECT:.0f} within the observed part of the window")
    key = ("Circles: detections (blue clean, orange coverage edge, purple low coverage, gray merged with the core). "
           "Dotted circle: 0.1 arcsec. A core-merged peak is PSF mismatch more often than a companion.")
    fig = gaia_resid.figure(img, dets, head + "\n" + body + "\n" + key)
    r.add_plot(save(fig, ctx.plot_path("residual_image")))


#: The right-hand panel of the plot: (label, finding keys that mean "yes").
BINARY_TABLE_ROWS = [
    ("non_single_star flag", ("non_single_star_flag",)),
    ("orbit solution (NSS)", ("nss_orbit",)),
    ("astrometric acceleration (NSS)", ("nss_acceleration",)),
    ("spectroscopic trend (NSS)", ("nss_spectro_trend",)),
    ("variability-induced mover (NSS)", ("nss_vim",)),
    ("bound resolved pair (NSS)", ("nss_resolved_pair",)),
    ("RVS spectroscopic orbit", ("rvs_orbit",)),
    ("double-lined spectrum", ("rv_assumed_sb2", "fraction_double_lined")),
    ("eclipsing / ellipsoidal variable", ("vari_eclipsing_binary", "vari_class_ecl", "vari_class_ell",
                                          "vari_compact_companion")),
    ("Gaia transit candidate", ("vari_planetary_transit",)),
    ("other sources in the window", ("sea_environment",)),
    ("duplicated source", ("duplicated_source",)),
]


def _binary_rows(m) -> list:
    """[(label, state, detail)] for the plot; state is "yes", "no" or "?" (not read)."""
    is_dr4 = (m.get("gaia_release") or "dr3") == "dr4"
    findings = m.get("gaia_binarity") or []
    nss_flag = bool(m.get("non_single_star_labels"))
    tables_read = not m.get("gaia_binarity_tables_not_read")
    rows = []
    for label, keys in BINARY_TABLE_ROWS:
        hits = [f for f in findings if f["key"] in keys]
        if label == "non_single_star flag":
            state = "yes" if nss_flag else ("no" if m.get("non_single_star") is not None or is_dr4 else "?")
            detail = ", ".join(m.get("non_single_star_labels") or [])
        elif hits:
            state = "yes"
            bits = []
            for f in hits[:2]:
                t = f["text"]
                for cut in ("orbit solution ", "astrometric acceleration solution ",
                            "spectroscopic trend solution ", "variability-induced-mover solution ",
                            "bound resolved pair ", "Gaia's image analysis finds "):
                    t = t.replace(cut, "")
                bits.append(t)
            detail = "; ".join(bits) + (f" (+{len(hits) - 2} more)" if len(hits) > 2 else "")
        elif not is_dr4 or (not tables_read and keys[0].startswith(("nss_", "rvs_", "vari_"))):
            state, detail = "?", ("DR3 row: DR4 tables not looked up" if not is_dr4 else "table not read")
        else:
            state, detail = "no", ""
        rows.append((label, state, detail))
    return rows


def _plot(ctx, r):
    """Two panels: where this star sits against the flag thresholds, and
    which of Gaia's binary tables it is in.

    Deliberately simple -- there is no image to show; a bar chart of five
    numbers against their thresholds and a yes/no list are what a human
    actually wants to see.
    """
    import textwrap
    m = r.metrics
    items = [
        ("RUWE", m.get("ruwe"), RUWE_FLAG, RUWE_STRONG),
        ("excess noise [mas]", m.get("astrometric_excess_noise_mas"),
         EXCESS_NOISE_MAS_FLAG, 2 * EXCESS_NOISE_MAS_FLAG),
        ("excess noise sig", m.get("astrometric_excess_noise_sig"),
         EXCESS_NOISE_SIG_FLAG, 5 * EXCESS_NOISE_SIG_FLAG),
        ("IPD multi-peak frac", m.get("ipd_frac_multi_peak"),
         IPD_MULTI_PEAK_FLAG, 4 * IPD_MULTI_PEAK_FLAG),
        ("IPD harmonic amp", m.get("ipd_gof_harmonic_amplitude"), 0.1, 0.2),
    ]
    items = [(n, v, f1, f2) for n, v, f1, f2 in items if v is not None]
    if not items:
        return

    fig, (ax, bx) = figure(1, 2, figsize=(13.5, 4.6), gridspec_kw={"width_ratios": [1.0, 1.25]})
    y = np.arange(len(items))
    for i, (name, val, flag, strong) in enumerate(items):
        scale = max(val, strong) * 1.2
        ax.barh(i, val / scale, color=(C_BAD if val > flag else C_OK),
                height=0.5, alpha=0.75)
        ax.plot([flag / scale], [i], "|", ms=22, color=C_MODEL, mew=2)
        ax.text(min(val / scale, 0.95) + 0.02, i, f"{val:.3g}", va="center",
                fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([n for n, *_ in items], fontsize=8)
    ax.set_xlim(0, 1.15)
    ax.set_xticks([])
    ax.invert_yaxis()
    ax.plot([], [], "|", color=C_MODEL, ms=12, mew=2, label="flag threshold")
    ax.legend(loc="lower right")
    release = str(m.get("gaia_release") or "dr3").upper()
    ax.set_title(f"Gaia {release} {m.get('gaia_id') or m.get('gaia_dr3')} astrometric diagnostics",
                 fontsize=10)

    # ---- right: is the star in Gaia's binary tables? ----------------------
    rows = _binary_rows(m)
    bx.set_axis_off()
    bx.set_xlim(0, 1)
    bx.set_ylim(len(rows) + 0.3, -1.0)
    n_yes = sum(st == "yes" for _, st, _ in rows)
    bx.set_title(f"In Gaia {release}'s binary tables?  "
                 + (f"{n_yes} yes" if n_yes else "none")
                 + ("   (candidate period MATCHES a Gaia period)" if m.get("gaia_period_match") else ""),
                 fontsize=10, color=(C_BAD if n_yes else "k"))
    colour = {"yes": C_BAD, "no": C_OK, "?": "0.45"}
    for i, (label, state, detail) in enumerate(rows):
        bx.text(0.0, i, label, va="center", fontsize=8.5)
        bx.text(0.40, i, {"yes": "YES", "no": "no", "?": "not checked"}[state], va="center",
                fontsize=8.5, color=colour[state], fontweight=("bold" if state == "yes" else "normal"))
        if detail:
            bx.text(0.50, i, textwrap.shorten(detail, 78, placeholder=" ..."), va="center",
                    fontsize=7.5, color="0.2")
    bx.text(0.0, len(rows) + 0.05, "Context only: none of these changes the status of any test.",
            va="center", fontsize=7.5, color="0.45", style="italic")

    annotate_status(fig, r)
    r.add_plot(save(fig, ctx.plot_path("astrometry")))


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _percent(x):
    """Gaia's integer-percent IPD columns, as a fraction."""
    v = _f(x)
    return None if v is None else v / 100.0


def main(argv=None) -> int:
    ap = add_arguments(cli.base_parser(
        TEST, "Gaia astrometric signs of an unresolved companion inside "
              "~1 arcsec. Flags only.",
        needs_lightcurve=False, needs_candidate=False))
    args = ap.parse_args(argv)
    ctx = cli.Context.from_args(args)
    r = ctx.result(TEST, VERSION)
    try:
        r = run(ctx)
    except Exception as exc:  # noqa: BLE001
        r.error(exc)
    return cli.finish(r, ctx)


if __name__ == "__main__":
    sys.exit(main())
