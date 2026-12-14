"""Gaia DR4 residual images: close companions that no catalogue lists.

For every source bright enough for 2-D windows (G < ~13) that Gaia's own
source-environment analysis judged companion-free (``sea_env_flag == 0``),
DR4 publishes a RESIDUAL_IMAGE: the stack of all astrometric-field windows
after the source's PSF has been subtracted.  It is 102 x 102 at 0.03"/px
(+-1.5"), in e-/s, with a TAN WCS whose x axis increases to the *east* when
CDELT1 > 0.  A companion the catalogue does not resolve stays behind as a
compact elliptical blob, ~0.13" x 0.19" FWHM.

Calibration (ExoFOP speckle TOI hosts at
G < 13 plus ORB6/Mann+2019 orbit binaries):

* Positions agree with speckle to 1-2% in separation and ~1.6 deg in PA for
  Delta-m > 3; worse (ratio 0.8-1.3) for Delta-m < 2 and G < 9.
* Total blob flux / primary G flux gives a contrast that matches speckle
  832-nm/I-band Delta-m after a constant 2.0 mag offset (0.3-0.4 mag scatter,
  no trend with G).  The 832-nm scale is used here as Delta-T.
* Completeness for speckle companions inside the window: ~90-100% beyond
  0.5" and 70-100% at 0.3-0.5" for Delta-m 3-6, but only ~20-40% at
  0.1-0.3", where a companion merges with the core residual.  Near-equal
  pairs (Delta-m < 1.5) inside 0.5" are fitted as one star and leave nothing
  -- RUWE catches those instead.  Beyond ~0.8" most of the window is
  unobserved for many stars.
* Of 1,162 stars with no speckle companion, the share with a usable
  (not core-merged) detection is 5.9% at z > 8, 4.9% at 10 and 3.5% at 15;
  clean ones alone 2.6 / 2.4 / 2.2%.  These are upper limits on false alarms:
  most of those detections look like real companions fainter than the
  speckle limits.  The threshold is 8 because K2-136's AO companion (0.77",
  PA 183) comes out at z = 9.7 on the window rim and is the only peak above
  z = 5 in its image; pc_neighbours only ever FLAGs, so the extra ~1% of
  stars costs little.

In PetCare this is CONTEXT ONLY: pc_astrometry records the
detections under ``metrics.residual_image`` and draws ``residual_image.png``
for stars that have an image.  Nothing here
changes a test status, and the detections are not added to any neighbour list.

The noise in FLUX_ERROR_MAP is badly underestimated, so significance here is
empirical: the image is smoothed with a Gaussian matched to the blob and each
0.05" annulus is normalised by its own median and MAD.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np

from . import cache

DATA_URL = "https://gea.esac.esa.int/data-server/data"
ESA_TAP_SYNC = "https://gea.esac.esa.int/tap-server/tap/sync"
ARI_TAP_SYNC = "https://gaia.ari.uni-heidelberg.de/tap/sync"
DR4_EPOCH = 2017.5

#: Only sources this bright have 2-D windows, so only they have an image.
G_LIMIT = 13.2
#: Gaussian smoothing (pixels) matched to the companion blob.
SMOOTH_PIX = 2.2
#: Blob shape measured on 12 bright speckle companions (sigma, pixels).
BLOB_SIGMA_PIX = (1.9, 3.0)
#: Pixels observed fewer than this fraction of the maximum are not used.
MIN_COVERAGE = 0.3
#: Annuli for the empirical noise, arcsec.
ANNULI = np.round(np.arange(0.10, 1.50, 0.05), 2)
#: Detection threshold on the empirical z (see the false-alarm note above).
Z_DETECT = 8.0
#: Total blob flux / primary flux -> Delta-m on the speckle 832-nm scale.
DMAG_OFFSET = 2.0
#: G-band zero point (e-/s), Gaia EDR3/DR3.
G_ZP = 25.6874
#: A peak whose smoothed flux never drops below this fraction of itself on
#: the way in from 0.08" is part of the core residual, not a companion.
CORE_SADDLE = 0.5
#: Peaks closer than this to unobserved pixels are rim artefacts as often as not.
RIM_ARCSEC = 0.12
#: Inside this the core residual dominates everything.
INNER_ARCSEC = 0.12


# --------------------------------------------------------------------------
# archive access
def _tap(adql: str) -> list:
    """Run a small synchronous ADQL query against ESA, falling back to ARI."""
    import requests
    from astropy.table import Table
    cache.ensure_certificates()
    last = None
    for url in (ESA_TAP_SYNC, ARI_TAP_SYNC):
        try:
            resp = requests.post(url, timeout=(20, 120), data={
                "REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "QUERY": adql})
            resp.raise_for_status()
            if b"QUERY_STATUS\" value=\"ERROR" in resp.content[:2000]:
                raise RuntimeError(resp.text[:300])
            t = Table.read(io.BytesIO(resp.content), format="votable")
            # ESA returns some column names in upper case (SOURCE_ID); keys are lower-case here
            return [{k.lower(): (None if np.ma.is_masked(r[k]) else r[k].item() if hasattr(r[k], "item") else r[k])
                     for k in t.colnames} for r in t]
        except Exception as exc:  # noqa: BLE001 - try the mirror, then report
            last = exc
    raise RuntimeError(f"Gaia DR4 TAP failed at ESA and ARI: {last}")


def dr4_flags(source_id: int) -> dict | None:
    """DR4 row for ``source_id`` (DR3 ids carry over for most stars): G, RUWE,
    and the flags that decide whether a residual image exists.  None when the
    id is not in DR4.  Cached."""
    adql = ("SELECT g.source_id, g.ra, g.dec, g.phot_g_mean_mag, g.ruwe, "
            "f.has_residual_image, f.sea_env_flag, f.non_single_star "
            "FROM gaiadr4.gaia_source AS g JOIN gaiadr4.all_source_flags AS f "
            f"ON f.source_id = g.source_id WHERE g.source_id = {int(source_id)}")
    rows = cache.cached("gaia_dr4_flags", int(source_id))(
        lambda: cache.with_retries(lambda: _tap(adql), attempts=2,
                                   what=f"Gaia DR4 flags {source_id}"))
    if not rows:
        return None
    row = dict(rows[0])
    for k in ("has_residual_image",):
        v = row.get(k)
        row[k] = (str(v).strip().lower() in ("true", "1", "1.0")) if v is not None else None
    return row


def dr4_match_by_position(ra: float, dec: float, g_mag: float | None,
                          radius_arcsec: float = 1.5) -> dict | None:
    """The DR4 source at a position, for the few DR3 ids that DR4 renumbered.
    ``ra``/``dec`` should be at the DR4 epoch (2017.5).  Brightest within the
    radius and within 0.7 mag of ``g_mag`` when that is known."""
    r = radius_arcsec / 3600.0
    adql = ("SELECT source_id, ra, dec, phot_g_mean_mag FROM gaiadr4.gaia_source WHERE "
            f"1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.7f}, {dec:.7f}, {r:.7f}))")
    rows = cache.cached("gaia_dr4_pos", round(ra, 6), round(dec, 6), radius_arcsec)(
        lambda: cache.with_retries(lambda: _tap(adql), attempts=2, what="Gaia DR4 cone"))
    rows = [x for x in rows if x.get("phot_g_mean_mag") is not None and
            (g_mag is None or abs(x["phot_g_mean_mag"] - g_mag) < 0.7)]
    if not rows:
        return None
    return dr4_flags(int(min(rows, key=lambda x: x["phot_g_mean_mag"])["source_id"]))


def fetch_residual_image(source_id: int, timeout_s: float = 300.0) -> bytes | None:
    """FITS bytes of the DR4 residual image, or None when Gaia has none.

    The data server answers HTTP 200 with a non-zip body when there is no
    image; batched multi-id requests hang under load, so this asks for one id.
    Both outcomes are cached on disk (``$PETCARE_CACHE/gaia_dr4_resid``); a
    network failure is raised, not cached."""
    import requests
    cache.ensure_certificates()
    d = cache.cache_dir("gaia_dr4_resid")
    hit, miss = d / f"{int(source_id)}.fits", d / f"{int(source_id)}.none"
    if hit.exists() and hit.stat().st_size > 0:
        return hit.read_bytes()
    if miss.exists():
        return None

    def _get():
        resp = requests.get(DATA_URL, timeout=(30, timeout_s), params={
            "ID": str(int(source_id)), "RELEASE": "Gaia DR4", "RETRIEVAL_TYPE": "RESIDUAL_IMAGE",
            "FORMAT": "fits", "DATA_STRUCTURE": "DATAMODEL_STANDARD", "USE_ZIP_ALWAYS": "true"})
        resp.raise_for_status()
        return resp.content

    body = cache.with_retries(_get, attempts=3, base_delay=20.0,
                              what=f"Gaia DR4 residual image {source_id}")
    if not zipfile.is_zipfile(io.BytesIO(body)):
        if b"<html" in body[:500].lower():
            # the 2026-11 maintenance page also came back as HTTP 200
            raise RuntimeError("Gaia data server returned an HTML page, not data")
        miss.write_bytes(b"")
        return None
    z = zipfile.ZipFile(io.BytesIO(body))
    names = [n for n in z.namelist() if n.endswith(".fits")]
    if not names:
        miss.write_bytes(b"")
        return None
    data = z.read(names[0])
    tmp = hit.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(hit)
    return data


# --------------------------------------------------------------------------
# detection
def _load(fits_bytes):
    from astropy.io import fits
    h = fits.open(io.BytesIO(fits_bytes)) if isinstance(fits_bytes, (bytes, bytearray)) else fits.open(fits_bytes)
    F = np.asarray(h["FLUX_MAP"].data, float)
    N = np.asarray(h["N_OBS_MAP"].data, float)
    cdelt1 = float(h["FLUX_MAP"].header["CDELT1"])
    return F, N, cdelt1


def detect(fits_bytes, g_mag: float, z_detect: float = Z_DETECT, n_peaks: int = 3) -> dict:
    """Search a residual image for companions.

    Returns ``detections`` (strongest first, each with separation, PA east of
    north, z, Delta-m on the 832-nm scale, fitted FWHM, and a ``quality`` of
    clean / low-coverage / rim / core-merged), ``sensitivity`` (the Delta-m a
    companion needs to reach ``z_detect`` in each annulus, with the fraction
    of that annulus observed), and the image's peak N_obs.
    """
    from scipy.ndimage import distance_transform_edt, gaussian_filter, maximum_filter
    from scipy.optimize import least_squares

    F, N, cdelt1 = _load(fits_bytes)
    n = F.shape[0]
    c = (n - 1) / 2.0
    pix = abs(cdelt1) * 3600.0
    east = 1.0 if cdelt1 > 0 else -1.0          # +x is east when CDELT1 > 0
    yy, xx = np.indices(F.shape)
    r = np.hypot(xx - c, yy - c) * pix
    good = (N > MIN_COVERAGE * np.nanmax(N)) & np.isfinite(F)
    w = gaussian_filter(good * 1.0, SMOOTH_PIX)
    Fs = gaussian_filter(np.where(good, F, 0.0), SMOOTH_PIX) / np.clip(w, 1e-3, None)
    ok = good & (w > 0.5)

    z = np.full(F.shape, np.nan)
    sig = np.full(len(ANNULI), np.nan)
    cover = np.zeros(len(ANNULI))
    for i, a in enumerate(ANNULI):
        ring = (r >= a) & (r < a + 0.05)
        m = ok & ring
        cover[i] = m.sum() / max(ring.sum(), 1)
        if m.sum() < 15:
            continue
        v = Fs[m]
        med = np.median(v)
        s = 1.4826 * np.median(np.abs(v - med))
        if s > 0:
            z[m] = (v - med) / s
            sig[i] = s

    f_primary = 10 ** (-0.4 * (float(g_mag) - G_ZP))
    sx, sy = BLOB_SIGMA_PIX
    peak_per_total = 1.0 / (2 * np.pi * np.sqrt((sx ** 2 + SMOOTH_PIX ** 2) * (sy ** 2 + SMOOTH_PIX ** 2)))

    def dmag(total_flux):
        if not (total_flux and total_flux > 0):
            return None
        return float(-2.5 * np.log10(total_flux / f_primary) - DMAG_OFFSET)

    sensitivity = [{"sep_arcsec": float(a + 0.025),
                    "dmag_limit": dmag(z_detect * s / peak_per_total) if np.isfinite(s) else None,
                    "coverage": float(cv)} for a, s, cv in zip(ANNULI, sig, cover)]

    rim = distance_transform_edt(good) * pix
    zz = np.where(np.isfinite(z) & (r >= ANNULI[0]), z, -np.inf)
    loc = (zz == maximum_filter(zz, size=9)) & np.isfinite(zz) & (zz > z_detect)
    ys, xs = np.where(loc)
    order = np.argsort(zz[ys, xs])[::-1][:n_peaks]
    dets = []
    for j in order:
        y0, x0 = int(ys[j]), int(xs[j])
        zp = float(zz[y0, x0])
        m = (np.hypot(xx - x0, yy - y0) < 7) & good

        def resid(t):
            ct, st = np.cos(t[5]), np.sin(t[5])
            u = ((xx - t[1]) * ct + (yy - t[2]) * st) / t[3]
            v = (-(xx - t[1]) * st + (yy - t[2]) * ct) / t[4]
            return (t[0] * np.exp(-0.5 * (u * u + v * v)) + t[6] - F)[m]

        try:
            sol = least_squares(resid, [max(F[y0, x0], 1e-3), x0, y0, 2.0, 3.0, 0.0, 0.0],
                                bounds=([0, x0 - 4, y0 - 4, 0.8, 0.8, -np.pi, -np.inf],
                                        [np.inf, x0 + 4, y0 + 4, 6, 10, np.pi, np.inf]))
            A, xf, yf, sa, sb = sol.x[:5]
            total = float(2 * np.pi * A * sa * sb)
        except Exception:  # noqa: BLE001 - keep the peak position, no flux
            xf, yf, total, sa, sb = float(x0), float(y0), None, np.nan, np.nan
        de, dn = east * (xf - c) * pix, (yf - c) * pix
        sep = float(np.hypot(de, dn))
        # core connection: the smoothed flux along the ray from 0.08" to the peak
        L = max(np.hypot(x0 - c, y0 - c), 1e-3)
        tt = np.linspace(0.08 / pix / L, 1.0, 40)
        px = np.clip(np.round(c + tt * (x0 - c)).astype(int), 0, n - 1)
        py = np.clip(np.round(c + tt * (y0 - c)).astype(int), 0, n - 1)
        saddle = float(np.nanmin(Fs[py, px]) / Fs[y0, x0]) if Fs[y0, x0] > 0 else np.nan
        cov_pk = float(N[y0, x0] / np.nanmax(N))
        if sep < INNER_ARCSEC or saddle > CORE_SADDLE:
            quality = "core-merged"
        elif rim[y0, x0] < RIM_ARCSEC:
            quality = "rim"
        elif cov_pk < 0.5:
            quality = "low-coverage"
        else:
            quality = "clean"
        dets.append({"sep_arcsec": sep, "pa_deg": float(np.degrees(np.arctan2(de, dn)) % 360),
                     "dra_arcsec": float(de), "ddec_arcsec": float(dn), "z": zp,
                     "dmag_832": dmag(total), "fwhm_arcsec": [float(2.355 * min(sa, sb) * pix),
                                                                 float(2.355 * max(sa, sb) * pix)],
                     "quality": quality, "core_saddle": saddle, "coverage_at_peak": cov_pk})
    return {"detections": dets, "sensitivity": sensitivity, "nobs_max": float(np.nanmax(N)),
            "pixel_arcsec": float(pix)}


def dmag_limit_at(sensitivity: list, sep: float):
    """The sensitivity curve's Delta-m limit at ``sep`` (None outside it)."""
    for s in sensitivity:
        if s["sep_arcsec"] - 0.025 <= sep < s["sep_arcsec"] + 0.025:
            return s["dmag_limit"] if s["coverage"] > 0.3 else None
    return None


# --------------------------------------------------------------------------
# one call for the tests that use it
def companions(gaia_dr3: int | None, g_mag: float | None = None, ra: float | None = None,
               dec: float | None = None, pmra=None, pmdec=None, epoch: float = 2016.0,
               timeout_s: float = 300.0) -> dict:
    """Everything a caller needs: whether an image exists and why not,
    the detections, and the sensitivity curve.  Never raises: archive
    failures come back as ``status = 'error'`` with the reason."""
    out = {"status": None, "reason": None, "dr4_source_id": None, "detections": [],
           "sensitivity": [], "sea_env_flag": None, "has_residual_image": None,
           "dr4_ruwe": None, "dr4_g": None}
    if g_mag is not None and g_mag > G_LIMIT:
        out.update(status="not-applicable",
                   reason=f"G = {g_mag:.2f}: only stars brighter than ~{G_LIMIT} have 2-D windows")
        return out
    if not gaia_dr3:
        out.update(status="not-applicable", reason="no Gaia id for the target")
        return out
    try:
        row = dr4_flags(int(gaia_dr3))
        how = "DR3 id carried over to DR4"
        if row is None and ra is not None and dec is not None:
            from . import catalogs
            ra4, dec4 = catalogs.propagate(ra, dec, pmra, pmdec, from_epoch=epoch, to_epoch=DR4_EPOCH)
            row = dr4_match_by_position(float(ra4), float(dec4), g_mag)
            how = "matched by position (DR4 renumbered the DR3 id)"
        if row is None:
            out.update(status="not-applicable", reason=f"Gaia DR3 {gaia_dr3} has no DR4 counterpart")
            return out
        sid = int(row["source_id"])
        out.update(dr4_source_id=sid, sea_env_flag=row.get("sea_env_flag"),
                   has_residual_image=row.get("has_residual_image"), dr4_ruwe=row.get("ruwe"),
                   dr4_g=row.get("phot_g_mean_mag"), id_match=how)
        g = row.get("phot_g_mean_mag") if row.get("phot_g_mean_mag") is not None else g_mag
        if row.get("has_residual_image") is False:
            env = row.get("sea_env_flag")
            out.update(status="no-image", reason=(
                f"Gaia's source-environment analysis flagged a nearby source (sea_env_flag = {env}), "
                f"so DR4 publishes no residual image" if env else
                f"no residual image in DR4 (G = {g:.2f}; fainter stars have 1-D windows only)"))
            return out
        img = fetch_residual_image(sid, timeout_s=timeout_s)
        if img is None:
            out.update(status="no-image", reason="the Gaia data server has no residual image for this source")
            return out
        res = detect(img, g)
        out.update(status="ok", detections=res["detections"], sensitivity=res["sensitivity"],
                   nobs_max=res["nobs_max"])
        return out
    except Exception as exc:  # noqa: BLE001 - an archive outage is not a verdict
        out.update(status="error", reason=f"{type(exc).__name__}: {exc}"[:300])
        return out


# --------------------------------------------------------------------------
# the context figure (residual_image.png)
QUALITY_COLOR = {"clean": "#1f77b4", "rim": "#ff7f0e", "low-coverage": "#9467bd", "core-merged": "#7f7f7f"}


def maps(fits_bytes):
    """Flux, coverage and empirical-z maps with east to the left, and the extent in arcsec."""
    from astropy.io import fits
    from scipy.ndimage import gaussian_filter
    h = fits.open(io.BytesIO(fits_bytes))
    F = np.asarray(h["FLUX_MAP"].data, float)
    N = np.asarray(h["N_OBS_MAP"].data, float)
    cdelt1 = float(h["FLUX_MAP"].header["CDELT1"])
    pix = abs(cdelt1) * 3600.0
    n = F.shape[0]
    c = (n - 1) / 2.0
    good = N > MIN_COVERAGE * np.nanmax(N)
    Fs = gaussian_filter(np.where(good, F, 0.0), SMOOTH_PIX) / np.clip(gaussian_filter(good * 1.0, SMOOTH_PIX), 1e-3, None)
    Fs[~good] = np.nan
    yy, xx = np.indices(F.shape)
    rr = np.hypot(xx - c, yy - c) * pix
    Z = np.full(F.shape, np.nan)
    for a in ANNULI:
        m = good & (rr >= a) & (rr < a + 0.05) & np.isfinite(Fs)
        if m.sum() >= 15:
            v = Fs[m]
            md = np.median(v)
            sd = 1.4826 * np.median(np.abs(v - md))
            if sd > 0:
                Z[m] = (v - md) / sd
    if cdelt1 < 0:                               # x must increase to the east before the axis is flipped
        F, N, Z = F[:, ::-1], N[:, ::-1], Z[:, ::-1]
    ext = [-n / 2 * pix, n / 2 * pix, -n / 2 * pix, n / 2 * pix]
    return F, N, Z, ext


def figure(fits_bytes, detections, title: str):
    """Three panels (residual flux, empirical significance, coverage), north up, east left,
    with the detections circled.  Returns the matplotlib figure."""
    import matplotlib.pyplot as plt
    F, N, Z, ext = maps(fits_bytes)
    fig, axs = plt.subplots(1, 3, figsize=(13, 5.0))
    yy, xx = np.indices(F.shape)
    far = np.hypot(xx - F.shape[1] / 2, yy - F.shape[0] / 2) > 4
    lim = float(np.nanpercentile(np.abs(F[far]), 99.5)) or 1.0
    panels = [(F, "Residual flux (e-/s, star PSF subtracted)", dict(cmap="RdBu_r", vmin=-lim, vmax=lim)),
              (Z, "Significance z (smoothed, per annulus)", dict(cmap="RdBu_r", vmin=-15, vmax=15)),
              (N / np.nanmax(N), "Coverage (N_obs / max)", dict(cmap="viridis", vmin=0, vmax=1))]
    for ax, (im, ttl, kw) in zip(axs, panels):
        a = ax.imshow(im, origin="lower", extent=ext, **kw)
        fig.colorbar(a, ax=ax, fraction=0.046)
        ax.set_xlim(1.6, -1.6)
        ax.set_ylim(-1.6, 1.6)
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("Delta RA (arcsec, east left)")
        ax.add_patch(plt.Circle((0, 0), 0.1, fill=False, ls=":", color="k", lw=0.6))
        for k, d in enumerate(detections):
            col = QUALITY_COLOR.get(d.get("quality"), "k")
            ax.add_patch(plt.Circle((d["dra_arcsec"], d["ddec_arcsec"]), 0.12, fill=False, color=col, lw=1.5))
            ax.text(d["dra_arcsec"], d["ddec_arcsec"] + 0.16, str(k + 1), color=col, ha="center",
                    fontsize=9, fontweight="bold")
    axs[0].set_ylabel("Delta Dec (arcsec)")
    fig.suptitle(title, fontsize=8.5)
    fig.tight_layout()
    return fig
