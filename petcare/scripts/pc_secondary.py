"""pc_secondary -- is there a secondary eclipse, at any phase?

**This test can FAIL a candidate**, and it is one of only three that can.  A
secondary eclipse deeper than
:data:`SECONDARY_FAIL_DEPTH_PPM` cannot be produced by a planet in the TESS
band -- reflection off a hot Jupiter reaches about 100 ppm, and thermal
emission from even a self-luminous young giant does not reach a percent -- so
a confident detection of one refutes the candidate by itself.

Three separate things, because an eclipsing binary can show any one of them
without the others:

**A secondary at any phase, not just 0.5.**  An eccentric binary's secondary
sits off-centre, and that is exactly what was caught by eye on several
candidates in an earlier search -- "secondary eclipse slightly off-center" was
a disposition note there.  A test that only looks at phase 0.5 misses those, so this scans
the whole phase range with the same estimator used for the transit itself and
reports a depth limit at *every* phase.

**Ellipsoidal modulation at P/2.**  Tidal distortion of the primary by a
massive companion.  It frequently survives when no secondary is detectable at
all, which makes it the more sensitive of the two for a close binary.

**Doppler beaming at P.**  Smaller, but it has the opposite phase to
reflection and so is worth reporting separately rather than folded into one
"out-of-transit variation" number.

The noise level is measured, not assumed: the scatter of the same depth
statistic across all the phases where nothing is expected *is* the uncertainty
on the depth at any one phase, and it is printed beside every limit.

    python -m petcare.scripts.pc_secondary --tic 410214986 --use-fit
"""

from __future__ import annotations

import sys

import numpy as np

import copy

from .. import cli, ephem, prep as pcprep
from ..plotting import (C_ALT, C_BAD, C_BINNED, C_MODEL, C_OK, annotate_status,
                        bin_series, figure, save)
from ..result import Result

TEST = "secondary"
VERSION = "0.4.0"

#: Significance at which a dip away from the transit is worth a human's time.
#: PROVISIONAL: 4 sigma on a phase scan of a few hundred trials expects ~0.01
#: false positives per candidate, which is the right order for 30k targets
#: without being so strict that a real secondary is missed.
SECONDARY_FLAG_SIGMA = 4.0

#: And at which it is strong enough to name as a likely binary.
SECONDARY_STRONG_SIGMA = 6.0

#: Ellipsoidal amplitude significance worth flagging.
ELLIPSOIDAL_FLAG_SIGMA = 4.0

#: Secondary depth above which the companion cannot be a planet, so the
#: candidate is refuted outright rather than flagged.  The physics: in the
#: TESS band reflection off a hot Jupiter reaches roughly
#: ``Ag (Rp/a)^2`` ~ 100 ppm, and thermal emission from even a self-luminous
#: young giant -- 3000 K against a 4000 K host, Rp/R* = 0.1 -- is a few
#: thousand ppm at the absolute limit.  Anything deeper is a star.
#: PROVISIONAL: 2000 ppm is deliberately conservative, leaving the ambiguous
#: band 2000 ppm and below as a FLAG rather than a refutation.
SECONDARY_FAIL_DEPTH_PPM = 2000.0

#: Box widths scanned, as fractions of the transit duration.  A secondary need not last as
#: long as the primary: on an eccentric or grazing binary it can be much shorter, and the
#: fitted transit duration can itself be too long.  On one double-lined binary: 2.8 sigma in a
#: full-width box, 7.0 sigma at half width, at the same phase (0.614) at every width.
#: The full-width scan is reported exactly as before; the narrower ones can only add.
NARROW_WIDTHS = (0.7, 0.5, 0.35)

#: A narrow-box detection counts only if the neighbouring widths see a dip at the same
#: phase (within half a transit duration) at this significance.  Without it the deepest
#: narrow dip is noise: on 584 shortlisted candidates the best phase jumped between widths
#: and 97 "failed", two of them judged planet-like by eye; with it, 37 and one (the binary).
NARROW_AGREE_SIGMA = 4.0

#: ...and only if the eclipse repeats: the median of the per-epoch depths at that phase must
#: reach this fraction of the detected depth.  The scan's clipped mean can be carried by one
#: or two epochs when there are only four or five: one "4650 ppm at 6.3 sigma" was one
#: epoch at 13,000 ppm and three near 1,000; another "12.8%" was two of five.  The binary
#: above has 7 of 7 epochs between 3,400 and 8,000 ppm, median 0.95 of the depth.
NARROW_EPOCH_MEDIAN_FRAC = 0.5

#: The full-width detection must repeat too before it can FAIL (0.3.0).  The scan looks at
#: every phase, so the longer the period the more trial phases there are and the fewer epochs
#: cover each one: the test failed 0.3% of candidates below 1 d but 17% at 30-45 d, typically on
#: four visits to a phase of which one or two were bad (an injected planet "failed" on a 37%
#: secondary at 116 sigma: two junk epochs of five).  A FAIL now needs MIN_EPOCHS_PER_PHASE
#: epochs at that phase, a median per-epoch depth of NARROW_EPOCH_MEDIAN_FRAC of the detected
#: depth, and this fraction of it left in the mean once the deepest epoch is dropped; otherwise
#: it is a FLAG.  Injected planets failed: 16 of 120 -> 1 at 40-60 d, 2 of 300 -> 1 at 1-30 d.
#: Main-table fails kept: 90% below 5 d, 11% at 30-45 d (secproto/, 948 measured).
FULL_WITHOUT_DEEPEST_FRAC = 0.5

#: ...and the epochs must agree with each other (0.4.0): an eclipsing binary always has
#: its secondary at the same phase and a comparable depth, while a dipper's dips are random.  The checks above are about the *mean*: a disc-bearing star that dips at
#: random passes them whenever a few deep dips land near one of several hundred trial phases.  An
#: eclipse is the same event every orbit.  Each epoch that covers the phase (CONSIST_MIN_COVER of the
#: window sampled) is therefore put in one of three classes:
#:
#: * good: a dip of at least 3 sigma, within a factor CONSIST_DEPTH_FACTOR of the median epoch depth,
#:   and -- when it is clear enough to locate (CONSIST_SHIFT_SNR) -- centred within CONSIST_MAX_SHIFT
#:   durations of the phase;
#: * bad: no dip there (2 sigma below median / factor), a dip more than the factor deeper than the
#:   median at 2 sigma, or a clear dip displaced in the window;
#: * too noisy to say, which counts for neither side.
#:
#: A FAIL needs CONSIST_MIN_GOOD good epochs and CONSIST_MIN_FRAC of the informative ones good;
#: otherwise the detection is a FLAG.  This check can only turn a FAIL into a FLAG.
#: Measured on 118 secondary-only signals judged by eye (secproto/consist_20261130): kept 33 of 35
#: clear binaries and 17 of 21 probable ones, 2 of 31 not-convincing ones, and 0 of 27 injected
#: planets with a >= 6 sigma, >= 2000 ppm scan peak.  The two clear binaries lost are deep eclipses
#: with fewer than four well-covered epochs.  PROVISIONAL: the thresholds were chosen on that set.
CONSIST_MIN_GOOD = 4
CONSIST_MIN_FRAC = 0.7
CONSIST_DEPTH_FACTOR = 3.0
CONSIST_MAX_SHIFT = 0.5
CONSIST_SHIFT_SNR = 5.0
CONSIST_MIN_COVER = 0.6

#: Epochs a trial phase needs before its depth is a measurement.  A real
#: eclipse repeats; below this there is no way to tell one from a single bad
#: baseline fit, and the estimator is a median over epochs for the same
#: reason.
MIN_EPOCHS_PER_PHASE = 4

#: Epochs further than this many MAD from the median depth are dropped before
#: the weighted mean.  3 is the usual clip; the failure it guards against is a
#: single epoch's polynomial baseline going wrong, which is far outside this.
EPOCH_CLIP_MAD = 3.0

#: Fraction of an injected eclipse the scan must recover before its limits
#: mean anything.  Below this the variability model is absorbing dips and a
#: non-detection says nothing.  PROVISIONAL, but the failure it guards is not
#: marginal: the old scan recovered 1% of a 15000 ppm injection.
MIN_RECOVERY = 0.5

#: Depth injected for that check, as a multiple of the candidate's own depth
#: (a secondary is at most about as deep as the primary), floored so a shallow
#: candidate still gets a meaningful test.
RECOVERY_DEPTH_FRAC = 0.5
RECOVERY_DEPTH_MIN_PPM = 500.0


def add_arguments(ap):
    g = ap.add_argument_group("secondary")
    g.add_argument("--bin", type=float, default=600.0)
    g.add_argument("--n-phase", type=int, default=0,
                   help="phase grid points; 0 chooses ~4 per duration")
    g.add_argument("--guard-durations", type=float, default=2.0,
                   help="phases within this many durations of the transit are "
                        "excluded from the scan and from the noise estimate")
    return ap


def run(ctx: cli.Context) -> Result:
    r = ctx.result(TEST, VERSION)
    a = ctx.args

    if not cli.require(r, ctx.candidate.period and ctx.candidate.t0_btjd is not None,
                       "no candidate ephemeris: --period and --t0 (or --use-fit)"):
        return r
    if not cli.require(r, ctx.candidate.duration_h,
                       "no transit duration: pass --duration or run pc_fit first"):
        return r

    try:
        lc = ctx.lc
        p = pcprep.prepare(ctx, bin_seconds=float(getattr(a, "bin", 600.0)))
    except Exception as exc:  # noqa: BLE001
        return r.inconclusive(f"could not prepare the light curve: {exc}")
    ctx.attach_lc_provenance(r, lc)
    ctx.notes.extend(p.notes)

    full_dur = p.duration_days
    period = p.period
    guard = float(getattr(a, "guard_durations", 2.0)) * full_dur / period  # in phase
    ph_frac = ephem.phase_frac(p.t, period, p.t0)
    # the primary is masked at its full width whatever box is scanned
    prim = np.abs(_wrap(ph_frac)) < 0.75 * full_dur / period

    # Everything that is a transit of something already known: the candidate
    # itself, and every other signal on this star.  Without the second part
    # the scan reports a sibling planet as a secondary eclipse -- a known planet
    # in a four-planet system was refuted by a "22983 ppm secondary at phase
    # 0.250", which is one of its three siblings landing there when folded on
    # its period.
    others = [k for k in (ctx.known or [])
              if not ephem.match_known(period, p.t0, full_dur * 24, [k],
                                       float(p.t.min()), float(p.t.max()))]
    known_m = (ephem.mask_known_transits(p.t, others, width=2.0)
               if others else np.zeros(p.t.size, bool))
    exclude = prim | known_m
    r.metrics["known_signals_masked"] = [
        {"label": getattr(k, "label", None), "period": getattr(k, "period", None)}
        for k in others]
    r.metrics["n_cadences_masked_for_known"] = int(known_m.sum())
    if others:
        ctx.notes.append(
            f"masked {int(known_m.sum())} cadences belonging to "
            f"{len(others)} other known signal(s) before scanning for a "
            f"secondary; a sibling planet folded on this period looks exactly "
            f"like one")

    def scan(frac):
        """The phase scan with a box ``frac`` of the transit duration wide."""
        dur = full_dur * frac
        n_phase = int(getattr(a, "n_phase", 0) or 0)
        if n_phase <= 0:
            n_phase = int(np.clip(round(4.0 * period / dur), 40, 600))
        phases = np.linspace(0.0, 1.0, n_phase, endpoint=False)
        depths = np.full(n_phase, np.nan)
        n_in = np.zeros(n_phase, dtype=int)
        half = 0.5 * 0.8 * dur / period          # in phase units
        base_lo, base_hi = 0.75 * dur / period, 3.0 * dur / period
        for i, ph0 in enumerate(phases):
            d = _wrap(ph_frac - ph0)
            in_m = np.abs(d) < half
            oot_m = (np.abs(d) >= base_lo) & (np.abs(d) < base_hi)
            # never let the primary transit into a trial's baseline
            oot_m &= ~prim
            if in_m.sum() < 10 or oot_m.sum() < 30:
                continue
            # a trial phase where a known signal sits is not measurable here
            if in_m.sum() and known_m[in_m].mean() > 0.3:
                continue
            n_in[i] = int(in_m.sum())
            depths[i] = _local_depth_at(p, ph0, half, base_lo, base_hi,
                                        exclude=exclude)
        # How much of an eclipse does this scan actually return?  Measured before
        # anything is read off it, and applied to the depths.
        inj_depth = max(RECOVERY_DEPTH_MIN_PPM,
                        RECOVERY_DEPTH_FRAC * (ctx.candidate.depth_ppm or 0.0))
        trial_phases = [ph for ph in (0.25, 0.5, 0.75) if min(ph, 1 - ph) > guard]
        recovery, n_trials = _recovery_check(p, trial_phases, inj_depth,
                                             base_lo, half, prim, exclude)
        if n_trials and np.isfinite(recovery) and recovery >= MIN_RECOVERY:
            depths = depths / recovery
        good = np.isfinite(depths)
        away = good & (np.minimum(phases, 1 - phases) > guard)
        out = {"frac": frac, "n_phase": n_phase, "phases": phases, "depths": depths, "n_in": n_in,
               "away": away, "recovery": recovery, "n_trials": n_trials, "inj_depth": inj_depth,
               "trial_phases": trial_phases, "usable": False}
        if away.sum() < 20:
            return out
        measured = float(1.4826 * np.median(np.abs(depths[away] - np.median(depths[away]))))
        n_typical = float(np.median(n_in[away]))
        white_pred = (p.white_ppm / np.sqrt(n_typical)
                      if np.isfinite(n_typical) and n_typical > 0 else np.nan)
        sigma = float(np.nanmax([measured, white_pred]))
        offset = float(np.median(depths[away]))
        z = (depths - offset) / sigma if sigma > 0 else np.full(n_phase, np.nan)
        i_best = int(np.nanargmax(np.where(away, z, -np.inf)))
        out.update(measured=measured, n_typical=n_typical, white_pred=white_pred, sigma=sigma,
                   offset=offset, z=z, i_best=i_best, best_phase=float(phases[i_best]),
                   best_depth=float(depths[i_best] - offset), best_z=float(z[i_best]),
                   usable=bool(n_typical >= 20 and sigma > 0 and np.isfinite(sigma) and n_trials
                               and np.isfinite(recovery) and recovery >= MIN_RECOVERY))
        return out

    S = scan(1.0)
    n_phase, phases, depths, n_in, away = S["n_phase"], S["phases"], S["depths"], S["n_in"], S["away"]
    recovery, n_trials, inj_depth, trial_phases = S["recovery"], S["n_trials"], S["inj_depth"], S["trial_phases"]
    r.metrics["recovery"] = {
        "injected_ppm": inj_depth, "phases": trial_phases,
        "n_trials": n_trials, "median_fraction_recovered": _f(recovery),
        "threshold": MIN_RECOVERY,
        "note": ("depths and limits below are divided by this, so they are "
                 "in true-depth units")}
    if not cli.require(r, away.sum() >= 20,
                       f"only {int(away.sum())} usable phases outside the "
                       f"transit; the scan needs at least 20"):
        r.set_self_check(False, f"{int(away.sum())} usable phases")
        return r
    measured, n_typical, white_pred, sigma, offset, z = (S[k] for k in
        ("measured", "n_typical", "white_pred", "sigma", "offset", "z"))
    sigma_source = ("scatter across phases" if measured >= (white_pred or 0)
                    else "white-noise floor (the phase scatter was below it)")
    i_best, best_phase, best_depth, best_z = S["i_best"], S["best_phase"], S["best_depth"], S["best_z"]

    # phase 0.5 specifically, for the circular case
    i_half = int(np.argmin(np.abs(phases - 0.5)))
    z_half = float(z[i_half]) if np.isfinite(z[i_half]) else np.nan

    # ---- narrower boxes ---------------------------------------------------
    scans = {1.0: S}
    for fr in NARROW_WIDTHS:
        try:
            scans[fr] = scan(fr)
        except Exception as exc:  # noqa: BLE001 -- a narrow scan can only add
            ctx.notes.append(f"narrow-box scan at {fr:g} x duration failed: {exc!r}")
    order = sorted(scans, reverse=True)
    tol = 0.5 * full_dur / period

    def z_near(sc, ph0):
        if not sc.get("usable"):
            return None
        m = (np.abs(_wrap(sc["phases"] - ph0)) <= tol) & sc["away"]
        return float(np.nanmax(sc["z"][m])) if m.any() and np.isfinite(sc["z"][m]).any() else None

    narrow, narrow_epochs, widths_metric = None, None, []
    for i, fr in enumerate(order):
        sc = scans[fr]
        row = {"width_fraction": fr, "width_h": _f(full_dur * 24 * fr), "usable": bool(sc.get("usable"))}
        if "best_z" in sc:
            row.update(best_phase=sc["best_phase"], best_depth_ppm=_f(sc["best_depth"]), best_sigma=_f(sc["best_z"]),
                       sigma_ppm=_f(sc["sigma"]), cadences_per_trial=_f(sc["n_typical"]),
                       recovery=_f(sc["recovery"]))
        if fr < 1.0 and sc.get("usable"):
            nb = [z_near(scans[order[j]], sc["best_phase"]) for j in (i - 1, i + 1) if 0 <= j < len(order)]
            nb = [x for x in nb if x is not None]
            row["neighbour_sigma_at_phase"] = [_f(x) for x in nb]
            row["agrees"] = bool(nb and min(nb) >= NARROW_AGREE_SIGMA)
            if row["agrees"] and sc["best_z"] >= SECONDARY_STRONG_SIGMA:
                dur_w = full_dur * fr
                _, _, eps_w = _epoch_residuals(p, sc["best_phase"], 0.5 * 0.8 * dur_w / period,
                                               0.75 * dur_w / period, 3.0 * dur_w / period, exclude=exclude)
                ed = np.array([e[1] for e in eps_w], float)
                row["n_epochs"] = int(ed.size)
                row["n_epochs_dipping"] = int((ed > 0).sum())
                row["epoch_median_over_depth"] = (_f(np.median(ed) / sc["best_depth"])
                                                  if ed.size and sc["best_depth"] > 0 else None)
                row["repeats"] = bool(ed.size >= MIN_EPOCHS_PER_PHASE and sc["best_depth"] > 0
                                      and np.median(ed) >= NARROW_EPOCH_MEDIAN_FRAC * sc["best_depth"])
                if row["repeats"] and (narrow is None or sc["best_z"] > narrow["best_z"]):
                    narrow = sc
                    narrow_epochs = (row["n_epochs_dipping"], row["n_epochs"])
        widths_metric.append(row)
    r.metrics["box_widths"] = widths_metric
    r.metrics["narrow_box_detection"] = (None if narrow is None else {
        "width_fraction": narrow["frac"], "width_h": _f(full_dur * 24 * narrow["frac"]),
        "phase": narrow["best_phase"], "depth_ppm": _f(narrow["best_depth"]), "sigma": _f(narrow["best_z"]),
        "n_epochs_dipping": narrow_epochs[0], "n_epochs": narrow_epochs[1]})


    # ---- ellipsoidal and beaming -----------------------------------------
    # These are smooth, full-phase signals, not localised dips, so the ordinary
    # detrended series is the right input for them.
    harm = _harmonics(ph_frac, p.f_detrended, exclude=prim)

    # ---- eccentricity implied by an off-centre secondary ------------------
    ecc_cos_w = None
    if np.isfinite(best_z) and best_z >= SECONDARY_FLAG_SIGMA:
        # e cos(w) = (pi/2) * (phase_sec - 0.5), to first order in e
        ecc_cos_w = float(np.pi / 2 * (best_phase - 0.5))

    r.set_noise(sigma, f"depth uncertainty per phase, from the {sigma_source}",
                phase_scatter_ppm=_f(measured),
                white_prediction_ppm=_f(white_pred),
                n_cadences_per_trial=_f(n_typical),
                n_phase_trials=int(away.sum()),
                phase_grid_points=n_phase,
                point_to_point_ppm=_f(p.white_ppm))

    r.metrics.update({
        "n_phase": n_phase,
        "phase_scan": {"phase": [float(x) for x in phases],
                       "depth_ppm": [_f(x) for x in depths],
                       "z": [_f(x) for x in z]},
        "depth_limit_3sigma_ppm": 3.0 * sigma,
        "best_phase": best_phase,
        "best_depth_ppm": best_depth,
        "best_sigma": best_z,
        "best_phase_offset_from_0p5": float(best_phase - 0.5),
        "z_at_phase_0.5": z_half,
        "depth_at_phase_0.5_ppm": _f(depths[i_half] - offset),
        "ecc_cos_omega_if_secondary": ecc_cos_w,
        "ellipsoidal": harm["ellipsoidal"],
        "beaming": harm["beaming"],
        "primary_depth_ppm": ctx.candidate.depth_ppm,
        "secondary_over_primary": (
            _f(best_depth / ctx.candidate.depth_ppm)
            if ctx.candidate.depth_ppm else None),
    })

    # ---- self-check -------------------------------------------------------
    checks, ok = [f"{int(away.sum())} of {n_phase} phases usable"], True
    med_in = float(np.median(n_in[away])) if away.any() else 0
    checks.append(f"{med_in:.0f} cadences per trial (median)")
    if med_in < 20:
        checks.append("too few cadences per phase trial to measure a depth")
        ok = False
    if sigma <= 0 or not np.isfinite(sigma):
        checks.append("phase-scan scatter is not measurable")
        ok = False

    if n_trials and np.isfinite(recovery):
        checks.append(f"recovers {recovery:.0%} of a {inj_depth:.0f} ppm "
                      f"injected eclipse")
        if recovery < MIN_RECOVERY:
            ok = False
    else:
        checks.append("injection-recovery check could not run")
        ok = False
    r.set_self_check(ok, "; ".join(checks))

    limit_note = (f"3-sigma depth limit {3 * sigma:.0f} ppm at any phase "
                  f"(1 sigma = {sigma:.0f} ppm, from the {sigma_source})")
    ell = harm["ellipsoidal"]

    # ---- does the full-width detection repeat? -----------------------------
    full_repeats, full_rep_note = None, ""
    if np.isfinite(best_z) and best_z >= SECONDARY_STRONG_SIGMA and best_depth > 0:
        try:
            _, _, eps_f = _epoch_residuals(p, best_phase, 0.5 * 0.8 * full_dur / period,
                                           0.75 * full_dur / period, 3.0 * full_dur / period, exclude=exclude)
            ed = np.array([e[1] for e in eps_f], float)
            wo = float(np.mean(np.sort(ed)[:-1])) if ed.size > 1 else np.nan
            med = float(np.median(ed)) if ed.size else np.nan
            full_repeats = bool(ed.size >= MIN_EPOCHS_PER_PHASE and med >= NARROW_EPOCH_MEDIAN_FRAC * best_depth
                                and wo >= FULL_WITHOUT_DEEPEST_FRAC * best_depth)
            r.metrics["full_width_repeat"] = {
                "n_epochs": int(ed.size), "n_epochs_dipping": int((ed > 0).sum()),
                "epoch_median_over_depth": _f(med / best_depth), "mean_without_deepest_over_depth": _f(wo / best_depth),
                "epoch_depths_ppm": [_f(x) for x in ed[:60]], "repeats": full_repeats}
            full_rep_note = (f"{int(ed.size)} epoch(s) cover that phase, {int((ed > 0).sum())} dip; the median epoch is "
                             f"{med / best_depth:.2f} of the depth"
                             + (f" and {wo / best_depth:.2f} of it is left without the deepest epoch" if np.isfinite(wo) else ""))
        except Exception as exc:  # noqa: BLE001 -- without the check the detection cannot refute
            full_repeats = False
            full_rep_note = f"the per-epoch check failed ({exc!r})"

    narrow_note = ""
    v_frac = 1.0     # width of the box the verdict is about, as a fraction of the transit duration
    if ok and narrow is not None and narrow["best_z"] > best_z:
        v_frac = float(narrow["frac"])
        # The verdict below is then about the narrow-box detection; the full-width numbers
        # stay in the metrics above.
        best_phase, best_depth, best_z = narrow["best_phase"], narrow["best_depth"], narrow["best_z"]
        ecc_cos_w = float(np.pi / 2 * (best_phase - 0.5))
        r.metrics["ecc_cos_omega_if_secondary"] = ecc_cos_w
        narrow_note = (f" Found with a box {narrow['frac']:g} x the transit duration "
                       f"({full_dur * 24 * narrow['frac']:.1f} h); the full-width box gives "
                       f"{S['best_z']:.1f} sigma, the neighbouring widths see it at the same phase, "
                       f"and {narrow_epochs[0]} of {narrow_epochs[1]} epochs dip there.")
        limit_note += narrow_note

    # ---- do the epochs agree with each other? ------------------------------
    consistent, consist_note = None, ""
    if ok and np.isfinite(best_z) and best_z >= SECONDARY_STRONG_SIGMA and best_depth > 0:
        try:
            cs = _epoch_consistency(p, best_phase, full_dur * v_frac, exclude,
                                    bin_days=float(getattr(a, "bin", 600.0)) / 86400.0)
            consistent = bool(cs["consistent"])
            r.metrics["epoch_consistency"] = cs
            consist_note = (f"of {cs['n_epochs']} epoch(s) covering that phase, {cs['n_good']} show a dip of "
                            f"comparable depth in place, {cs['n_bad']} do not ({cs['n_absent']} no dip, "
                            f"{cs['n_too_deep']} far deeper, {cs['n_displaced']} displaced) and "
                            f"{cs['n_too_noisy']} are too noisy to say")
        except Exception as exc:  # noqa: BLE001 -- without the check the detection cannot refute
            consistent = False
            consist_note = f"the epoch-consistency check failed ({exc!r})"

    if not ok:
        r.inconclusive("self-check failed: " + r.self_check["detail"])
    elif best_z >= SECONDARY_STRONG_SIGMA:
        where = ("at phase 0.5" if abs(best_phase - 0.5) < 0.02 else
                 f"at phase {best_phase:.3f}, off-centre by "
                 f"{best_phase - 0.5:+.3f} (e cos w = {ecc_cos_w:+.3f})")
        # A refutation cannot rest on an ephemeris the package declined to
        # measure.  ctx.candidate.source is "pc_fit" only when a fit converged
        # and passed its own self-check; anything else means the phase axis
        # here came from the input table, and a secondary's *phase* is the
        # whole claim.  Two FAILs in an early run sat on INCONCLUSIVE
        # fits, one of them at phase 0.047 with an implied e cos w of -0.71.
        ephemeris_measured = getattr(ctx.candidate, "source", None) == "pc_fit"
        r.metrics["ephemeris_source"] = getattr(ctx.candidate, "source", None)
        if not ephemeris_measured:
            # 0.3.1: a fit that failed its self-check for another reason
            # (variability model as large as the dip, a parameter on a bound) can still
            # have pinned down P and t0.  When it did, and they put every epoch in the
            # data at the same phase as the input ephemeris, the phase axis here is
            # measured after all.
            fit_ok, fit_note = _fit_confirms_ephemeris(ctx, p.t, period)
            r.metrics["fit_confirms_ephemeris"] = fit_ok
            r.metrics["fit_ephemeris_check"] = fit_note
            if fit_ok:
                ephemeris_measured = True
                limit_note = (limit_note + " " if limit_note else "") + (
                    "Ephemeris: input, confirmed by pc_fit's own P and t0 (" + fit_note + ").")
        if best_depth >= SECONDARY_FAIL_DEPTH_PPM and not ephemeris_measured:
            r.flag(f"secondary eclipse {where}: {best_depth:.0f} ppm "
                   f"({best_depth / 1e4:.2f}%) at {best_z:.1f} sigma -- deep "
                   f"enough that no planet produces it, but the ephemeris "
                   f"this phase is measured against came from "
                   f"{getattr(ctx.candidate, 'source', 'the input') or 'the input'}, "
                   f"not from a converged fit. Flagging rather than refuting: "
                   f"a secondary's phase is the whole claim. Re-run once "
                   f"pc_fit produces a usable ephemeris. {limit_note}")
        elif best_depth >= SECONDARY_FAIL_DEPTH_PPM and not narrow_note and not full_repeats:
            r.flag(f"secondary eclipse {where}: {best_depth:.0f} ppm "
                   f"({best_depth / 1e4:.2f}%) at {best_z:.1f} sigma, too deep for a planet -- "
                   f"but it does not repeat: {full_rep_note}. A refutation needs "
                   f"{MIN_EPOCHS_PER_PHASE} epochs at that phase with a median of "
                   f"{NARROW_EPOCH_MEDIAN_FRAC:g} of the depth and {FULL_WITHOUT_DEEPEST_FRAC:g} of it "
                   f"left without the deepest one; with fewer, one bad epoch at one of "
                   f"{n_phase} trial phases makes this. {limit_note}")
        elif best_depth >= SECONDARY_FAIL_DEPTH_PPM and not consistent:
            r.flag(f"secondary eclipse {where}: {best_depth:.0f} ppm "
                   f"({best_depth / 1e4:.2f}%) at {best_z:.1f} sigma, too deep for a planet -- "
                   f"but the epochs do not agree with each other: {consist_note}. An eclipse is the "
                   f"same event every orbit; a refutation needs {CONSIST_MIN_GOOD} such epochs and "
                   f"{CONSIST_MIN_FRAC:.0%} of the informative ones. Dips that come and go, or move, "
                   f"are what a star that dips at random gives at one of {n_phase} trial phases. "
                   f"{limit_note}")
        elif best_depth >= SECONDARY_FAIL_DEPTH_PPM:
            r.fail(f"secondary eclipse {where}: {best_depth:.0f} ppm "
                   f"({best_depth / 1e4:.2f}%) at {best_z:.1f} sigma. No "
                   f"planet produces a secondary this deep in the TESS band: "
                   f"reflection off a hot Jupiter reaches ~100 ppm, and even "
                   f"a self-luminous young giant at 3000 K stays under "
                   f"{SECONDARY_FAIL_DEPTH_PPM:.0f}. Not a planet: an "
                   f"eclipsing stellar companion, or a dip in the star's own "
                   f"light that repeats at this phase. Epochs: {consist_note}. {limit_note}")
        else:
            r.flag(f"secondary eclipse {where}: {best_depth:.0f} ppm at "
                   f"{best_z:.1f} sigma -- significant, but shallow enough "
                   f"({best_depth:.0f} < {SECONDARY_FAIL_DEPTH_PPM:.0f} ppm) "
                   f"that thermal emission from a very hot young giant is "
                   f"not excluded. {limit_note}")
    elif best_z >= SECONDARY_FLAG_SIGMA:
        r.flag(f"possible secondary at phase {best_phase:.3f}: "
               f"{best_depth:.0f} ppm at {best_z:.1f} sigma. {limit_note}")
    elif ell.get("sigma") is not None and ell["sigma"] >= ELLIPSOIDAL_FLAG_SIGMA:
        r.flag(f"no secondary ({limit_note}) but ellipsoidal modulation at P/2 "
               f"is detected at {ell['sigma']:.1f} sigma "
               f"({ell['amplitude_ppm']:.0f} ppm) -- tidal distortion by a "
               f"massive companion often survives where a secondary does not")
    else:
        r.passed(f"no secondary at any phase and no ellipsoidal modulation: "
                 f"deepest phase {best_phase:.3f} at {best_z:.1f} sigma, "
                 f"{limit_note}")

    if ctx.make_plots:
        try:
            show = narrow if (narrow is not None and narrow["best_z"] >= S["best_z"]) else S
            _plot(ctx, r, p, phases, depths - offset, z, sigma, guard, harm,
                  show=show, full_dur=full_dur, exclude=exclude)
        except Exception as exc:  # noqa: BLE001
            r.provenance.setdefault("notes", []).append(f"plotting failed: {exc!r}")
    return r


def _recovery_check(p, phases, depth_ppm, base_lo, half, prim, exclude=None):
    """Inject a box eclipse and re-measure it with the scan's own machinery.

    A secondary-eclipse limit is a claim about sensitivity, and this is the
    only thing that substantiates it.  Without it the test reported clean
    non-detections on four candidates a human had already annotated
    "secondary eclipse", because the variability model was deleting the
    signal before the scan ran.

    Returns the median recovered fraction over a few trial phases.
    """
    ph_frac = ephem.phase_frac(p.t, p.period, p.t0)
    got = []
    for ph0 in phases:
        d = _wrap(ph_frac - ph0)
        in_m = np.abs(d) < half
        oot_m = (np.abs(d) >= base_lo) & (np.abs(d) < 3.0 * p.duration_days / p.period)
        oot_m &= ~prim
        if in_m.sum() < 10 or oot_m.sum() < 30:
            continue
        injected = copy.copy(p)
        injected.f = p.f.copy()
        injected.f[in_m] -= depth_ppm / 1e6
        base_hi = 3.0 * p.duration_days / p.period
        meas = _local_depth_at(injected, ph0, half, base_lo, base_hi,
                               exclude=exclude)
        base = _local_depth_at(p, ph0, half, base_lo, base_hi, exclude=exclude)
        if not (np.isfinite(meas) and np.isfinite(base)):
            continue
        got.append((meas - base) / depth_ppm)
    return (float(np.median(got)) if got else float("nan")), len(got)


def _local_depth_at(p, phase, half, base_lo, base_hi, poly_order=2,
                    exclude=None):
    """Depth at a trial phase, from a polynomial baseline fitted per epoch.

    Each epoch's window around the trial phase is levelled with a low-order
    polynomial fitted to its own out-of-dip points, and the depths are
    combined.  This is the notch form, and it is used here for the same
    reason ``pc_fit`` uses it: a quadratic over a few durations cannot follow
    a dip that narrow, so it can neither absorb a real eclipse nor
    interpolate a fake one.

    Both failure modes were live.  The original scan ran on a single
    GP-detrended series whose mask covered only the primary, so a secondary
    anywhere else was in the data the GP was conditioned on and was removed
    along with the star -- injected eclipses came back at 40% of their depth
    at 500 ppm and **1%** at 15000 ppm.  Masking each trial phase before
    conditioning fixed the absorption but introduced the opposite problem:
    the GP then interpolates across a gap in every epoch at once, and the
    difference between that interpolation and the data is a broad, correlated
    structure that is not an eclipse.  On one binary it reported 64393 ppm
    where a local baseline measures 21951 -- a real secondary, overestimated
    threefold.
    """
    t, f = p.t, p.f
    period = p.period
    tc = p.t0 + phase * period
    d = ((t - tc + 0.5 * period) % period) - 0.5 * period
    ep = np.round((t - tc) / period).astype(int)
    win = base_hi * period
    keep = np.ones(t.size, bool) if exclude is None else ~np.asarray(exclude, bool)

    ds, ns = [], []
    for e in np.unique(ep[np.abs(d) < win]):
        m = (ep == e) & (np.abs(d) < win) & keep
        if m.sum() < 12:
            continue
        x, y = d[m], f[m]
        inb = np.abs(x) < half * period
        out = np.abs(x) >= base_lo * period
        if inb.sum() < 3 or out.sum() < 8:
            continue
        try:
            c = np.polyfit(x[out], y[out], poly_order)
        except (np.linalg.LinAlgError, ValueError):
            continue
        ds.append(float(np.mean(np.polyval(c, x[inb]) - y[inb])) * 1e6)
        ns.append(int(inb.sum()))
    if len(ds) < MIN_EPOCHS_PER_PHASE:
        return np.nan
    # Combine the epochs the way pc_depths combines the primary's: a weighted
    # mean, but only after throwing out epochs that disagree with the rest.
    #
    # A plain weighted mean let one bad polynomial fit carry the whole
    # measurement -- in a four-planet system with nothing deeper
    # than 5000 ppm, it produced a "22865 ppm secondary at 16 sigma" and
    # refuted a real planet.  A plain median fixed that and cost the real
    # detection on the binary above, because with a 12.6 d period only some
    # epochs have coverage at a given phase and the rest dilute it to nothing.
    # Clipping then weighting keeps both: an eclipse seen in several epochs
    # survives, an artifact seen in one does not.
    d_arr, n_arr = np.asarray(ds, float), np.asarray(ns, float)
    med = float(np.median(d_arr))
    mad = float(1.4826 * np.median(np.abs(d_arr - med)))
    keep_e = (np.abs(d_arr - med) <= EPOCH_CLIP_MAD * mad) if mad > 0 else \
        np.ones(d_arr.size, bool)
    if keep_e.sum() < MIN_EPOCHS_PER_PHASE:
        keep_e = np.ones(d_arr.size, bool)
    return float(np.sum(d_arr[keep_e] * n_arr[keep_e]) / np.sum(n_arr[keep_e]))


def _detrended_for(p, phase_mask):
    """Flux with the variability removed, computed *without* seeing the dip.

    The scan used to run on the single detrended series from
    :func:`petcare.prep.prepare`, whose variability model masks only the
    primary transit.  A secondary at any other phase is therefore left in the
    data the GP is conditioned on, and the GP removes it along with the
    star -- so the search ran on a series the signal had been deleted from.

    Measured on one star by injecting box eclipses into the real light
    curve and re-measuring them: 500 ppm came back as 40%, 5000 ppm as 19%,
    and 15000 ppm as **1%**.  The deeper the eclipse, the harder the GP
    worked to erase it.  That is the same failure as a GP eating a transit,
    and it made every secondary-eclipse non-detection in this package
    meaningless.

    The fix is the same one the primary already gets: mask the thing being
    searched for before conditioning.  One trend per trial phase.
    """
    return p.f - pcprep._trend_at(p, p.t0, extra_mask=phase_mask)


def _wrap(x):
    """Wrap a phase difference into [-0.5, 0.5)."""
    return (np.asarray(x, float) + 0.5) % 1.0 - 0.5


def _harmonics(ph_frac, f, exclude) -> dict:
    """Least-squares amplitudes of ellipsoidal (P/2) and beaming (P) terms.

    Fitted together with a constant and the quadrature terms, on the
    out-of-transit cadences only, so the transit cannot leak into either.
    Uncertainties come from the residual scatter, so they contain the stellar
    variability the GP left behind rather than photon noise alone.
    """
    keep = ~np.asarray(exclude, bool) & np.isfinite(f)
    if keep.sum() < 100:
        return {"ellipsoidal": {"amplitude_ppm": None, "sigma": None,
                                "note": "too few out-of-transit cadences"},
                "beaming": {"amplitude_ppm": None, "sigma": None}}
    x = 2 * np.pi * np.asarray(ph_frac, float)[keep]
    y = (np.asarray(f, float)[keep] - 1.0) * 1e6

    A = np.column_stack([np.ones_like(x), np.cos(x), np.sin(x),
                         np.cos(2 * x), np.sin(2 * x)])
    try:
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    except np.linalg.LinAlgError:
        return {"ellipsoidal": {"amplitude_ppm": None, "sigma": None},
                "beaming": {"amplitude_ppm": None, "sigma": None}}

    resid = y - A @ coef
    s2 = float(np.sum(resid ** 2) / max(len(y) - A.shape[1], 1))
    try:
        cov = s2 * np.linalg.inv(A.T @ A)
        err = np.sqrt(np.abs(np.diag(cov)))
    except np.linalg.LinAlgError:
        err = np.full(5, np.nan)

    # ellipsoidal is the cos(2 phi) term with a *minimum* at quadrature, so a
    # physical signal has a negative coefficient in this convention
    ell_amp = float(-coef[3])
    ell_err = float(err[3])
    beam_amp = float(coef[2])
    beam_err = float(err[2])
    return {
        "ellipsoidal": {
            "amplitude_ppm": ell_amp, "err_ppm": ell_err,
            "sigma": float(ell_amp / ell_err) if ell_err > 0 else None,
            "note": "cos(2*phase) term; positive means the flux dips at "
                    "quadrature as tidal distortion predicts"},
        "beaming": {
            "amplitude_ppm": beam_amp, "err_ppm": beam_err,
            "sigma": float(abs(beam_amp) / beam_err) if beam_err > 0 else None,
            "note": "sin(phase) term"},
        "residual_rms_ppm": float(np.sqrt(s2)),
        "n_used": int(keep.sum()),
    }


def _epoch_residuals(p, phase, half, base_lo, base_hi, exclude=None, poly_order=2):
    """What ``_local_depth_at`` measures, kept per point: for each epoch around ``phase``,
    hours from mid-eclipse, residual from that epoch's own polynomial baseline (ppm), and
    the epoch's depth with its error.  For the plot, so a person sees what the number saw."""
    t, f = p.t, p.f
    period = p.period
    tc = p.t0 + phase * period
    d = ((t - tc + 0.5 * period) % period) - 0.5 * period
    ep = np.round((t - tc) / period).astype(int)
    win = base_hi * period
    keep = np.ones(t.size, bool) if exclude is None else ~np.asarray(exclude, bool)
    xs, rs, eps = [], [], []
    for e in np.unique(ep[np.abs(d) < win]):
        m = (ep == e) & (np.abs(d) < win) & keep
        if m.sum() < 12:
            continue
        x, y = d[m], f[m]
        inb = np.abs(x) < half * period
        out = np.abs(x) >= base_lo * period
        if inb.sum() < 3 or out.sum() < 8:
            continue
        try:
            c = np.polyfit(x[out], y[out], poly_order)
        except (np.linalg.LinAlgError, ValueError):
            continue
        res = (y - np.polyval(c, x)) * 1e6
        xs.append(x * 24.0)
        rs.append(res)
        eps.append((float(tc + e * period), float(-np.mean(res[inb])),
                    float(np.std(res[out]) / np.sqrt(inb.sum()))))
    if not xs:
        return np.array([]), np.array([]), []
    return np.concatenate(xs), np.concatenate(rs), eps


def _epoch_consistency(p, phase, dur, exclude=None, bin_days=600.0 / 86400.0, poly_order=2):
    """Is the dip at ``phase`` the same event in every epoch?  See CONSIST_MIN_GOOD.

    Per epoch: the depth and its error exactly as ``_epoch_residuals`` measures them, and where
    in the window the dip actually sits -- a box of the scan's width slid over +-1.25 durations
    against a straight line fitted to the far wings (>= 1.5 durations) only, so that a displaced
    dip is not absorbed by the baseline.  Returns the counts, the per-epoch table and the verdict.
    """
    t, f, P = p.t, p.f, p.period
    half, base_lo, win = 0.5 * 0.8 * dur, 0.75 * dur, 3.0 * dur          # days
    tc = p.t0 + phase * P
    d = ((t - tc + 0.5 * P) % P) - 0.5 * P
    ep = np.round((t - tc) / P).astype(int)
    keep = np.ones(t.size, bool) if exclude is None else ~np.asarray(exclude, bool)
    rows = []
    for e in np.unique(ep[np.abs(d) < win]):
        m = (ep == e) & (np.abs(d) < win) & keep
        if m.sum() < 12:
            continue
        x, y = d[m], f[m]
        inb = np.abs(x) < half
        out = np.abs(x) >= base_lo
        if inb.sum() < 3 or out.sum() < 8:
            continue
        try:
            c = np.polyfit(x[out], y[out], poly_order)
        except (np.linalg.LinAlgError, ValueError):
            continue
        res = (y - np.polyval(c, x)) * 1e6
        depth = float(-np.mean(res[inb]))
        err = float(np.std(res[out]) / np.sqrt(inb.sum()))
        shift = None
        far = np.abs(x) >= 1.5 * dur
        if far.sum() >= 8:
            try:
                r2 = (y - np.polyval(np.polyfit(x[far], y[far], 1), x)) * 1e6
                best = None
                for s in np.linspace(-1.25 * dur, 1.25 * dur, 51):
                    b = np.abs(x - s) < half
                    if b.sum() < max(3, 0.6 * inb.sum()):
                        continue
                    dd = float(-np.mean(r2[b]))
                    if best is None or dd > best[1]:
                        best = (float(s), dd)
                if best:
                    shift = best[0] / dur
            except (np.linalg.LinAlgError, ValueError):
                pass
        cover = float((np.abs(x) < 1.5 * dur).sum() * bin_days / (3.0 * dur))
        rows.append((float(tc + e * P), depth, err, shift, cover))
    use = [w for w in rows if w[4] >= CONSIST_MIN_COVER]
    out = {"n_epochs": len(use), "n_epochs_low_coverage": len(rows) - len(use), "n_good": 0, "n_bad": 0,
           "n_too_noisy": 0, "n_absent": 0, "n_too_deep": 0, "n_displaced": 0, "median_epoch_depth_ppm": None,
           "good_fraction": None, "consistent": False, "width_h": float(dur * 24.0),
           "thresholds": {"min_good": CONSIST_MIN_GOOD, "min_fraction": CONSIST_MIN_FRAC,
                          "depth_factor": CONSIST_DEPTH_FACTOR, "max_shift_durations": CONSIST_MAX_SHIFT,
                          "shift_snr": CONSIST_SHIFT_SNR, "min_coverage": CONSIST_MIN_COVER},
           "epochs": []}
    if not use:
        return out
    dp = np.array([w[1] for w in use], float)
    er = np.array([w[2] for w in use], float)
    sh = np.array([np.nan if w[3] is None else w[3] for w in use], float)
    med = float(np.median(dp))
    out["median_epoch_depth_ppm"] = med
    if med <= 0:
        absent = np.ones(dp.size, bool)
        deep = displaced = good = np.zeros(dp.size, bool)
    else:
        present = (dp >= 3.0 * er) & (dp >= med / CONSIST_DEPTH_FACTOR)
        absent = dp + 2.0 * er < med / CONSIST_DEPTH_FACTOR
        deep = dp - 2.0 * er > CONSIST_DEPTH_FACTOR * med
        displaced = present & ~deep & (dp >= CONSIST_SHIFT_SNR * er) & (np.abs(sh) > CONSIST_MAX_SHIFT)
        good = present & ~deep & ~displaced
    bad = absent | deep | displaced
    n_good, n_bad = int(good.sum()), int(bad.sum())
    out.update(n_good=n_good, n_bad=n_bad, n_too_noisy=int((~good & ~bad).sum()), n_absent=int(absent.sum()),
               n_too_deep=int(deep.sum()), n_displaced=int(displaced.sum()),
               good_fraction=(n_good / (n_good + n_bad) if n_good + n_bad else None),
               consistent=bool(n_good >= CONSIST_MIN_GOOD and n_good / (n_good + n_bad) >= CONSIST_MIN_FRAC))
    for w, g, b in list(zip(use, good, bad))[:60]:
        out["epochs"].append({"tc_btjd": w[0], "depth_ppm": _f(w[1]), "err_ppm": _f(w[2]),
                              "shift_durations": _f(w[3]), "coverage": _f(w[4]),
                              "class": "good" if g else "bad" if b else "too noisy"})
    return out


def _plot(ctx, r, p, phases, depths, z, sigma, guard, harm, show=None, full_dur=None,
          exclude=None):
    fig, axes = figure(2, 2, figsize=(13, 8))
    period = p.period
    detected = r.status in ("FAIL", "FLAG") and (r.metrics.get("best_sigma") or 0) >= SECONDARY_FLAG_SIGMA \
        or r.metrics.get("narrow_box_detection") is not None

    ax = axes[0, 0]
    ax.plot(phases, depths, "-", color=C_BINNED, lw=1.0, label="full-width box")
    if show is not None and show.get("frac", 1.0) < 1.0:
        ax.plot(show["phases"], show["depths"] - show["offset"], "-", color=C_ALT, lw=0.8, alpha=0.8,
                label=f"{show['frac']:g} x width box")
        ax.plot([show["best_phase"]], [show["best_depth"]], "v", ms=8, color=C_BAD,
                label=f"narrow box: {show['best_z']:.1f} sigma")
    ax.axhspan(-3 * sigma, 3 * sigma, color=C_OK, alpha=0.12,
               label=f"+/-3 sigma ({3 * sigma:.0f} ppm)")
    ax.axhline(0, color="k", lw=0.5, alpha=0.4)
    ax.axvspan(0, guard, color=C_MODEL, alpha=0.12)
    ax.axvspan(1 - guard, 1, color=C_MODEL, alpha=0.12, label="primary (excluded)")
    ax.axvline(0.5, color=C_ALT, ls="--", lw=0.9, label="phase 0.5")
    bp = r.metrics.get("best_phase")
    if bp is not None:
        ax.plot([bp], [r.metrics["best_depth_ppm"]], "v", ms=7, color="k", mfc="none",
                label=f"full width deepest: {r.metrics['best_sigma']:.1f} sigma")
    # Scale to the *searched* phases only.  The primary leaks into the edge of
    # its own guard band, and left to autoscale it sets the y-limits: the
    # secondary search -- the entire point of the panel -- is then a flat line
    # at the bottom of a 3700 ppm axis.
    searched = (phases > guard) & (phases < 1 - guard) & np.isfinite(depths)
    if searched.any():
        lo, hi = np.min(depths[searched]), np.max(depths[searched])
        if show is not None and show.get("frac", 1.0) < 1.0:
            hi = max(hi, show["best_depth"])
        pad = max(0.25 * (hi - lo), 4 * sigma)
        ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("orbital phase (0 = transit)")
    ax.set_ylabel("depth [ppm]")
    ax.set_title("depth of a box at every phase (scaled to the searched phases)")
    ax.legend(ncol=2, loc="lower right", fontsize=7)

    # ---- the eclipse itself, or its absence -------------------------------
    eps = []
    if show is not None and full_dur:
        dur = full_dur * show.get("frac", 1.0)
        half, base_lo, base_hi = 0.5 * 0.8 * dur / period, 0.75 * dur / period, 3.0 * dur / period
        ph0 = show["best_phase"]
        x, res, eps = _epoch_residuals(p, ph0, half, base_lo, base_hi, exclude=exclude)
        ax = axes[0, 1]
        if x.size:
            ax.plot(x, res, ".", ms=2, color="0.75", zorder=1)
            xb, yb, eb, _ = bin_series(x, res, max(dur * 24 / 6, 0.1), min_points=3)
            ax.errorbar(xb, yb, yerr=eb, fmt="o", ms=4, color=C_BINNED, lw=1.0, zorder=3)
            lim = max(3.0 * abs(show["best_depth"]), 6.0 * float(np.nanmedian(eb)) if len(eb) else 0, 100.0)
            ax.set_ylim(-1.6 * lim, lim)
        ax.axvspan(-half * period * 24, half * period * 24, color=C_BAD if detected else C_OK, alpha=0.12)
        ax.axhline(0, color="k", lw=0.5, alpha=0.4)
        ax.axhline(-show["best_depth"], color=C_BAD if detected else "0.5", ls="--", lw=0.9)
        ax.set_xlabel("hours from this phase's mid-point")
        ax.set_ylabel("flux - local baseline [ppm]")
        what = ("secondary eclipse" if (r.status == "FAIL" or show["best_z"] >= SECONDARY_STRONG_SIGMA)
                else "possible secondary (flagged)" if detected
                else "deepest dip in the scan (not a detection)")
        ax.set_title(f"{what}: phase {ph0:.3f}, {show['best_depth']:.0f} ppm at {show['best_z']:.1f} sigma, "
                     f"{dur * 24:.1f} h box, {len(eps)} epochs", fontsize=9)

    ax = axes[1, 0]
    if eps:
        tcs = np.array([e[0] for e in eps]); dd = np.array([e[1] for e in eps]); ee = np.array([e[2] for e in eps])
        ax.errorbar(np.arange(len(eps)), dd, yerr=ee, fmt="o", ms=5, color=C_BINNED, lw=1.0)
        ax.axhline(0, color="k", lw=0.5, alpha=0.4)
        ax.axhline(show["best_depth"], color=C_BAD if detected else "0.5", ls="--", lw=0.9, label="scan depth")
        ax.set_xticks(np.arange(len(eps)))
        ax.set_xticklabels([f"{t:.0f}" for t in tcs], rotation=60, fontsize=6)
        ax.set_xlabel("epoch (BTJD)")
        ax.set_ylabel("depth at this phase [ppm]")
        ax.set_title(f"the same phase, epoch by epoch: {int((dd > 0).sum())} of {len(dd)} are dips", fontsize=9)
        ax.legend(fontsize=7)
    else:
        ax.set_axis_off()

    ax = axes[1, 1]
    ph = ephem.phase_frac(p.t, p.period, p.t0)
    y = (p.f_detrended - 1) * 1e6
    xb, yb, eb, _ = bin_series(ph, y, 1.0 / 120, min_points=5)
    ax.errorbar(xb, yb, yerr=eb, fmt="o", ms=2.5, color=C_BINNED, lw=0.8,
                label="binned fold")
    ell = harm.get("ellipsoidal", {})
    if ell.get("amplitude_ppm") is not None:
        xx = np.linspace(0, 1, 400)
        ax.plot(xx, -ell["amplitude_ppm"] * np.cos(4 * np.pi * xx), "-",
                color=C_MODEL, lw=1.3,
                label=f"ellipsoidal {ell['amplitude_ppm']:.0f} ppm"
                      + (f" ({ell['sigma']:.1f} sigma)"
                         if ell.get("sigma") is not None else ""))
    ax.axhline(0, color="k", lw=0.5, alpha=0.4)
    lim = max(4 * sigma, 50)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("orbital phase")
    ax.set_ylabel("flux - 1 [ppm]")
    ax.set_title("full phase fold (zoomed to the out-of-transit level)")
    ax.legend(ncol=2)

    annotate_status(fig, r)
    r.add_plot(save(fig, ctx.plot_path("secondary")))


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def main(argv=None) -> int:
    ap = add_arguments(cli.base_parser(
        TEST, "Scan every phase for a secondary eclipse, and fit ellipsoidal "
              "modulation and Doppler beaming."))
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


#: pc_fit's P and t0 confirm the input ephemeris when they put every epoch in the data
#: within this fraction of an orbit of the input phase, and their own uncertainty is
#: no larger (0.3.1).
FIT_EPHEM_PHASE_TOL = 0.01


def _fit_confirms_ephemeris(ctx, t, period_in):
    """(ok, note): does pc_fit's P/t0, even from a fit that failed its self-check,
    agree with the input ephemeris to FIT_EPHEM_PHASE_TOL in phase over the whole
    data span, with its own phase uncertainty below the same tolerance?"""
    import json
    path = ctx.out / ctx.target.slug / (
        f"fit_c{ctx.candidate.index}.json" if ctx.candidate.index else "fit.json")
    try:
        m = (json.loads(path.read_text()).get("metrics") or {})
    except (OSError, ValueError):
        return False, "no fit.json"
    try:
        P, Pe = float(m["period"]), float(m["period_err"])
        T0, T0e = float(m["t0_btjd"]), float(m["t0_err"])
        P0, T00 = float(period_in), float(ctx.candidate.t0_btjd)
    except (KeyError, TypeError, ValueError):
        return False, "fit has no P/t0 with errors"
    if not all(np.isfinite(x) for x in (P, Pe, T0, T0e, P0, T00)) or Pe <= 0 or T0e <= 0:
        return False, "fit P/t0 errors not finite"
    t = np.asarray(t, float)
    n = np.round((np.array([np.nanmin(t), np.nanmax(t)]) - T0) / P)
    # predicted mid-times of the first and last epochs in the data, fit vs input
    fit_tc = T0 + n * P
    in_tc = T00 + np.round((fit_tc - T00) / P0) * P0
    drift = float(np.max(np.abs(fit_tc - in_tc)) / P0)
    sig = float(np.max(np.sqrt(T0e ** 2 + (n * Pe) ** 2)) / P0)
    note = (f"fit vs input phase drift {drift:.4f}, fit phase error {sig:.4f} over the data; "
            f"tolerance {FIT_EPHEM_PHASE_TOL:g}")
    return bool(drift <= FIT_EPHEM_PHASE_TOL and sig <= FIT_EPHEM_PHASE_TOL), note
