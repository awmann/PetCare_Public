# PetCare

**Vetting transiting planet candidates around young stars.**

PetCare is a set of small, single-purpose tools. Each one answers exactly one
question about one candidate, writes a JSON record and a figure, and exits.
A driver runs the ones you ask for and merges their answers into a single
record per candidate.

It is built for the regime where the usual vetting tools quietly break: stars
of 0–50 Myr, rotating in under a day, varying by several percent, flaring
constantly, and frequently in binaries. Most of the design decisions in here
exist because a conventional choice failed on exactly such a star.

```
pc-fit --tic 410214986 --period 8.138268 --t0 1332.30991 --duration 3.4
```

---

## What it answers, and what it does not

PetCare answers **"is this signal an astrophysical transit of this star?"**

It does not answer **"is this signal significant?"** Detection thresholds,
null light curves and false-alarm rates belong to the search pipeline.
PetCare assumes it is handed something that already cleared a significance
bar, and asks only whether it looks like a planet.

It also does not decide for you. **There is no overall score.** The driver
reports the per-test statuses side by side, because *which* test objected is
the information, and a scalar hides it.

---

## Install

```bash
git clone https://github.com/awmann/PetCare_Public.git
cd PetCare_Public
pip install -e ".[all]"
pc-doctor
pc-companion --fetch-models   # optional: the Sonora grid; without it pc-companion is INCONCLUSIVE
```

Python 3.10+. [`docs/setup.md`](docs/setup.md) covers getting light curves
(including [tessquicklook](https://github.com/awmann/tessquicklook)), rotation
periods and environment variables. **PetCare assumes your light
curve is already corrected for dilution.**

### Accounts

PetCare needs no accounts: MAST, TESScut, Gaia, the TIC, ExoFOP and the LCO
archive are all queried anonymously.

---

## Quick start

PetCare reads light curves you already have; it does not download them. The
commands below use the DS Tuc A light curves that ship in `examples/`, so
point PetCare at them first (or pass `--lc-root` on each command). For your
own stars see [`docs/setup.md`](docs/setup.md).

```bash
export PETCARE_LC_ROOTS=$PWD/examples/ds_tuc/data
```

**One test, one candidate.** Every test takes the same target and candidate
vocabulary, and each runs standalone:

```bash
pc-fit      --tic 410214986 --period 8.138268 --t0 1332.30991 --duration 3.4 --out out/
pc-oddeven  --tic 410214986 --use-fit --out out/
pc-centroid --tic 410214986 --use-fit --out out/
```

`--use-fit` reads the ephemeris that `pc-fit` refined out of its JSON, so the
later tests work at the measured period rather than the input one. No test
imports another.

**Everything, for one candidate:**

```bash
petcare --tic 410214986 --period 8.138268 --t0 1332.30991 --duration 3.4 \
        --tiers 0 1 --out out/
```

**A table of candidates:**

```bash
petcare --candidates candidates.csv --tiers 0 1 2 --out out/
```

which writes a plot and a JSON per test under `out/<target>/`, a merged
`petcare.json` per candidate with its vetting metrics, and a one-row-per-candidate
`summary.csv` with every status, reason and metric (`m_*` columns). The plots are
what to read; the metrics are for sorting and cutting.

**Injected planets.** To vet transits you injected into a light curve (an
injection-recovery test), add `--injected_planet`. It skips the tests that cannot see an
injection: the pixel tests, the Gaia lookups and the archives. See
[docs/batch_runs.md](docs/batch_runs.md#injection-recovery-runs).

See [`Notebooks/`](Notebooks/) for worked examples with plots, and
[`examples/`](examples/) for three complete runs with their data: DS Tuc A
([`ds_tuc`](examples/ds_tuc/README.md), a shallow planet on an active star),
HIP 67522 ([`hip67522`](examples/hip67522/README.md), what a test does when it cannot
see a planet), and TOI-1556.01 ([`toi1556`](examples/toi1556/README.md), a nearby
eclipsing binary caught in the TESS pixels).

---

## What it looks like

Every test writes a figure with its verdict across the top. These are from the
[DS Tuc A example](examples/ds_tuc/README.md), the outer planet (DS Tuc A c, a 21.6 d,
~800 ppm transit on a star that varies by 6-9% every 2.9 days), and the
[TOI-1556 example](examples/toi1556/README.md).

**The light curve, by sector,** with the predicted transits shaded and PetCare's
variability model in green (two of ten sectors shown). The transit is smaller than the
line width; this is the regime PetCare is built for.

![DS Tuc A c light curve by sector](docs/images/dstuc_c_lightcurve_sectors.png)

**Each transit, before and after removing the variability** (`pc-phasecurve`; the four
best-covered of fourteen shown; frame color gives the epoch parity, blue even and green odd).

![DS Tuc A c individual transits](docs/images/dstuc_c_transits_individual.png)

**Is the dip bigger than what the detrending invents?** (`pc-interp`) The same mask
dropped at 399 random times on this star shows what interpolating the GP across a gap
leaves behind on its own; the real epochs are compared with that.

![DS Tuc A c interpolation test](docs/images/dstuc_c_interp.png)

**Each transit fitted jointly with the variability, against the same fit where there is
no transit** (`pc-jointgp`). The candidate (red line, right) stands 10.3σ above the
null phases.

![DS Tuc A c joint GP test](docs/images/dstuc_c_jointgp.png)

**Which star is the signal on?** (`pc-centroid`, TOI-1556.01) The depth image (middle)
peaks on a neighbour 37″ away (green ×), not the target (black +), in each sector shown.

![TOI-1556.01 difference imaging](examples/toi1556/figures/centroid.png)

---

## The tests

Tiered by cost. Tiers 0 and 1 are cheap enough to run on everything.

### Tier 0 — catalogue only, no light curve needed

| tool | question |
|---|---|
| `pc-stellar` | what are this star's parameters, and how well known are they? |
| `pc-neighbours` | which nearby star could reproduce this depth if it were eclipsing? Neighbor list from Gaia DR4; a viable neighbor that Gaia solved as a binary is named, with Gaia's period compared to the candidate's (flag only). |
| `pc-astrometry` | does Gaia astrometry indicate an unresolved companion? Context only. Reads Gaia DR4 (RUWE, the DR4 binary solutions and flags) and, for stars brighter than G ~ 13, searches the DR4 residual image for companions inside 1.5 arcsec and draws it (`residual_image.png`). The plot lists each of Gaia's binary tables with yes/no and the period or separation. |

### Tier 1 — light curve only

| tool | question |
|---|---|
| `pc-fit` | simultaneous variability + transit fit: refined P, t0, depth, T14, b, a/R★ |
| `pc-depths` | are the per-epoch depths mutually consistent, and does one epoch carry the detection? |
| `pc-oddeven` | do odd and even transits have the same depth? |
| `pc-secondary` | is there a secondary eclipse at *any* phase? ellipsoidal or beaming signal? |
| `pc-duration` | is the duration physical for this star's density? (flags only; never refutes) |
| `pc-shape` | is the ingress fraction planet-like, or V-shaped and grazing? |
| `pc-companion` | at this age, is the radius a planet, a brown dwarf, or a star? |
| `pc-rotation` | is the period a harmonic of the rotation period? |
| `pc-phasecurve` | is the dip a sharp transit, or the star's own modulation at that period — does it repeat where the star repeats? Modulation is blamed only in a view that could see a transit of the candidate's depth. |
| `pc-shapetime` | does the transit keep its duration and depth over the years, as a planet's does? |
| `pc-epochaudit` | do the transits agree when each is fitted together with the star's variability? Overrules a FAIL from `pc-depths`, `pc-shapetime` or `pc-oddeven` when they do |
| `pc-flares` | is the fold carried by flare-adjacent cadences, and does the flux rise just after egress more than it does at other phases on this star? |
| `pc-interp` | is the dip bigger than what the masked-GP interpolation invents on its own at phases with no transit? |
| `pc-jointgp` | fitted transit by transit together with a restrained GP, is the depth significant against the same fit at null phases? |
| `pc-uniqueness` | ModShift and the related Robovetter metrics: is the dip unique in the fold, and is it a dip? Reports numbers only; gives no verdict. |
| `pc-transitlike` | in raw flux, is the dip shaped like a transit rather than a rotation minimum or a flare decay? Grazing (V-shaped) transits count as transits. |
| `pc-gap` | is the transit ever seen with data on both sides, or only at the edges of gaps? (on request: `--only gap`) |
| `pc-instrument` | does the signal track the spacecraft rather than the star? |

### Tier 2 — pixels

| tool | question |
|---|---|
| `pc-centroid` | does the flux deficit come from the target's pixels? |
| `pc-pixels` | what does the folded light curve of every pixel around the target look like? (a figure for vetters) |

### Tier 3 — external archives

| tool | question |
|---|---|
| `pc-crossmatch` | does an independent light curve of the same star measure the same depth? |
| `pc-followup` | what has already been observed, on ExoFOP and in the LCO archive? |

### Cross-target — run once over a whole candidate list

| tool | question |
|---|---|
| `pc-dedup` | is the same signal appearing on several nearby stars? |
| `pc-known` | is this already a catalogued TOI, eclipsing binary or variable? |

`pc-dedup` matters more than its size suggests: one bright eclipsing binary
contaminates every star within a few arcminutes and produces an apparently
independent candidate on each. It is close to free and catches them wholesale,
before any pixel work.

---

## How a run works

What happens when `petcare` is run on one candidate, in order. The test list
and the order are `TESTS` in `petcare/driver.py`.

**1. The driver.** It builds each test's own argument parser and calls its
`run(ctx)`, so a test behaves the same from the driver as from its own
command. It merges the JSONs. Tier 0 runs first, then `pc-fit`, then every
test that reads the fit. Tier 2 and tier 3 run only when asked for (`--tiers`,
or `--only name`). The driver makes one decision of its own, the duration
retry:

- *Duration retry* (`driver.t14_retry_seed`). A box search's duration is
  biased short on active stars, and when the fit cannot converge every
  duration-dependent test is judged on that short box. If the fit did not
  converge and the input T14 is under 0.6 of the central-transit duration the
  star's density allows, the whole pass is run again at 0.8 of the central
  duration, and that run is the one recorded. The merged record says so
  (`t14_retry`), and later passes (tier 2, `--only`) start from the same
  duration. `--no-t14-retry` switches it off.

- *Injection-recovery mode* (`--injected_planet`). A transit injected into a
  light curve is in the light curve only: the pixels do not hold it, and
  Gaia, ExoFOP and the archives know nothing of it. With this flag the driver
  never runs `pc-centroid`, `pc-pixels`, `pc-astrometry`,
  `pc-neighbours`, `pc-followup` or `pc-crossmatch`, whatever
  `--tiers` or `--only` ask for; the stellar parameters and every light-curve
  test run as usual. The merged record lists what was skipped (`injected`),
  and results of those tests left in the folder by an ordinary run are not
  carried into it. Once the star's parameters are cached (or come from
  `--catalog`) a run in this mode makes no network request. The recovery rate
  it gives is that of the light-curve tests alone: the skipped tests can
  reject real planets too, in a crowded field for example, and injections do
  not measure that.

**2. `pc-fit` makes the input; it is not a test.** It produces the ephemeris,
depth, duration and geometry that the later tests use. Its status says whether
the fit is a measurement. It never refutes anything.

- *Variability model.* GP hyperparameters are fitted on transit-masked data,
  then held fixed while the transit is fitted (design rule 2).
- *Two fits.* A GP + transit fit and a local fit (a polynomial baseline per
  transit window, fitted together with the transit) both run. `_choose_fit`
  keeps the GP fit unless its depth falls a factor of 2 short of the local
  fit's, which means the GP absorbed the transit. A fit is disqualified first
  if it did not converge, its depth is not positive, it is no better than no
  transit, or Rp/R* (or a/R* with no stellar density) sits on a bound.
- *Search* (0.4.0, `fitting._seeded_search`). The likelihood in mid-time and
  period is a field of local minima for a weak or sparsely sampled transit,
  and an optimizer started at the center of the box reached a different one
  for every tiny change in the data. So the fit first evaluates the likelihood
  on a 17 × 17 grid in (mid-time, period) at the starting shape, keeps the
  five best local minima of the grid, and from each runs a descent confined to
  ±1.5 grid cells around it (the box moves if the answer leans on its wall).
  Each seed is tried in three starting shapes: the seed duration at b = 0.3,
  at b = 0.75, and grazing. The best result wins. If t0 or the period finishes
  on the outer bound, that bound is widened (×3, capped at 1 T14 and 2% of P)
  and the search continues from there, once.
- *Parameters* (0.4.0). The mid-time is fitted at the transit nearest the
  middle of the data, where it is nearly uncorrelated with the period; the
  reported t0 and its error are projected back to the input epoch. The impact
  parameter is fitted as b / (1 + Rp/R*) in [0, 0.999], so a grazing fit
  approaches b = 1 + Rp/R* smoothly. b = 0 is a physical edge, not a railed
  parameter.
- *Stellar density* (0.4.0). When the star's density is known, ln a/R★ has a
  Gaussian prior centered on the density's value, σ = 0.25 (a 50% density
  error, or e ≈ 0.2, at one sigma), inside the hard bounds above. Transit
  photometry of these stars leaves b and a/R★ degenerate to a few hundredths
  in lnL, and without the prior which of two such fits was reported, and with
  it the duration and depth every later test uses, was decided by round-off.
  The reported lnL is the data's alone.
- *Optimizer* (0.4.0, `fitting._minimize`). Every optimization (the
  variability model's hyperparameters and both transit fits) runs on
  parameters scaled to [−1, 1] across their bounds, with the objective
  measured from its value at the start, then a Newton polish on a wide
  central-difference stencil. Without this, finite-difference gradients were
  lost in the likelihood's own round-off and the optimizer stopped 10⁻⁶ to
  10⁻³ of the parameter range short of the minimum, at a point that differed
  between machines.
- *Duration re-seed.* If the fitted T14 exceeds the seed by more than 25%,
  the variability model and the fit are redone with the fitted duration. A
  second pass whose depth collapses falls back to the first pass's ephemeris.
  Re-seeding only ever lengthens the duration. If instead the first pass ends
  with a/R* on the upper bound set by the stellar density (a transit shorter
  than the star allows, usually from a short search seed), the second pass is
  seeded with the density's T14 at b = 0.5. Whichever pass has the larger
  ΔlnL against no transit is kept (0.3.4).
- *Error rescale.* If the GP-fit residual is noisier than the errors claimed,
  the fit is redone once with the errors scaled up.
- *Self-check.* The fit is INCONCLUSIVE when Rp/R* or b (or an unbounded
  a/R*) is railed, or when there are fewer than 2 usable epochs. It is a FLAG
  when a/R* sits on its density-derived bound, or when the ephemeris drifted
  by more than 0.25 T14 over the baseline. The ratio of GP amplitude to depth
  is reported and judged by nothing (0.3.6): a large ratio is normal on young
  stars.

**3. `--use-fit`.** Every test after the fit reads `fit.json`
(`cli.Context._apply_fit_refinement`):

- *Fit is PASS or FLAG:* the test works at the fitted P, t0, duration and
  depth.
- *Fit is INCONCLUSIVE or ERROR:* the test keeps the input ephemeris, takes
  the fitted T14 only if no duration was given, and marks the depth as
  unverified.

**4. Tests that need a measured ephemeris.** `pc-secondary` reports a
too-deep secondary as a FAIL only when the ephemeris it folds on was
measured. That is the case when the fit refined it, or (0.3.1) when the
fit's own P and t0 agree with the input ephemeris to 0.01 in phase across
the data span and their own phase error is below 0.01. This holds even if
the fit as a whole was INCONCLUSIVE. Otherwise a deep secondary is a FLAG.

A FAIL also needs the eclipse to be the same event in every orbit (0.4.0).
Each epoch that covers the phase is classed as good (a dip of at least
3 sigma, within a factor 3 of the median epoch depth, centered within half
a duration), bad (no dip, a dip more than 3 times deeper, or a displaced
dip) or too noisy to say. A FAIL needs 4 good epochs and 70% of the
informative epochs good; otherwise the detection is a FLAG. A star that
dips at random gives deep dips at one of several hundred trial phases, but
not the same dip each time.

**5. Tests scored against the same star at other phases.** Several tests
measure a statistic at the transit and the same statistic where there is no
transit, because on an active star white-noise errors are far too small.

- *`pc-flares`, the post-egress rise* (0.4.0). A dip that folds onto a flare
  or a data gap shows a rise just after egress. Each epoch gets a quadratic
  baseline through 2 to 4 T14 either side of mid-transit; the mean residual
  0.5 to 1.5 T14 after mid-transit, the same before ingress, and each epoch's
  own post-egress rise are then recomputed with t0 moved to 40 phases clear of
  the transit, and scored as z = (observed − null median) / max(1, robust
  scatter of the null). The test FAILs when the rise has z > 3, the epochs that
  rise carry at least 40% of the depth, and the pre-ingress window is not
  depressed by more than 3 (a hump on both sides is a baseline or ephemeris
  problem, not a flare). On a star rotating in 2.85 d with percent-level
  amplitude, the uncalibrated (0.3.0) version of this check exceeded its
  threshold at half of all random ephemerides and refuted about 10% of
  injected planets; the calibrated one refuted none of 5,749. Where 4.75 T14 is
  more than half the period there are too few clean off-transit phases, and the
  rise is not judged; the reason text says so and `egress_rise_judged` is
  false.
- *`pc-interp`* places random windows on a comb every 10 T14 along the light
  curve and measures what the masked-GP interpolation invents in each. Since
  0.3.1 the comb is laid out with T14 rounded to a quarter of a cadence, the
  offsets of all batches are drawn before any is measured, and the bootstraps
  have their own random stream. A change of 10⁻⁶ in the fitted duration
  previously moved the far end of the comb by a cadence and gave a different
  set of windows and a different verdict. The verdict on a short-period
  candidate, where only 30 to 40 windows fit between transits, still depends
  on which windows those are: the result is repeatable, not more certain.
- *`pc-jointgp`* and *`pc-centroid`* calibrate in the same way (null phases;
  see their module docstrings).

**6. One test overrules others** (`petcare/verdict.py`). If `pc-epochaudit`
passes, a FAIL from `pc-depths`, `pc-shapetime` or `pc-oddeven` counts as a
FLAG. If the audit finds odd and even depths consistent, a FAIL from
`pc-oddeven` counts as a FLAG. The per-test records are never edited; the
merged summary lists every overrule.

The same module gives the one-word **disposition** in the merged summary
(`verdict.disposition`). It is not a score:

- `REFUTED`: a test failed (after the overrules above).
- `NO TRANSIT RECOVERED`: nothing failed, but the fit is neither PASS nor
  FLAG and `pc-phasecurve` found no sharp dip, so passes from the other tests
  mean nothing.
- `SURVIVING`: everything else.

One rule looks across a star's candidates (`eb_host`, written by
`driver.apply_eb_host` after the last candidate of a run). If one signal on a
star is an eclipsing binary by its secondary eclipse (`pc-secondary` is its
only FAIL and its primary was recovered), every other signal on that star gets an `eb_host` FAIL
and is `REFUTED`: the alternatives are a blend of the same binary or a
circumbinary planet, and neither is a target of this search. The record also
gives the period ratio to the binary and where the candidate's transits fall
in the binary's cycle. Stars with
several candidates and no binary get an `eb_host` PASS. The rule needs the
star's candidates in the same run; a candidate run on its own keeps whatever
`eb_host` record it had.

`pc-instrument` also reports how far each transit sits from the nearest break
in the data, in transit durations (`epochs.gap_distance_t14`), and the vetting
metrics give the share of the detection that sits within two durations of a
break (`ve_gap_signal_share`). These are measures only; no verdict uses them.

**7. Every light-curve test leaves a plot.** A test that stops before drawing
its own figure still gets one (`plotting.fallback_plot`, called from
`driver._run_one` and `cli.finish` before the JSON is written). The fallback
plot has four panels, stamped with the verdict:

- the light curve with the variability model;
- the full-orbit fold with variability kept;
- the full-orbit fold with variability removed (transit and phase 0.5
  shaded);
- the transit window.

`FALLBACK_TESTS` lists which tests get one.

**8. Pixels** (`pc-centroid`, engine in `petcare/diffimage.py`).

- *Difference image.* Per sector, each pixel gets its own quadratic baseline
  in every transit window. The baseline minus the in-transit mean is a depth
  image, and the epochs are combined with inverse-variance weights.
- *Scene.* The scene is every Gaia star (DR4, DR3 as the fallback) in the cutout, propagated to the
  sector's epoch. It is drawn with the SPOC PRF (from MAST, interpolated to
  the detector position, with a fitted Gaussian blur) and registered to the
  out-of-transit image. That fit has a global shift, free fluxes for bright
  neighbors and a background plane.
- *Position and source.* One PRF fitted at a free position gives the offset.
  One PRF fitted at each star's position in turn gives a chi-square for each
  star as the source.
- *Noise.* It comes from the same image built at 24 null phases. The
  position error comes from injecting the fitted signal into those nulls and
  refitting.
- *Combining sectors.* Each sector's error is inflated by its reduced
  chi-square, its registration shift and a 0.03 px floor. Sectors are then
  combined, with a Birge-ratio scaling when they disagree.
- *Verdicts.* A neighbor must beat the target by more than the null-derived
  look-elsewhere margin before it is named as the source. An offset that
  rotates with spacecraft roll is a PRF systematic and only a FLAG.
- *Precision.* Position precision is about 2 px divided by the transit S/N.

**9. What the driver writes.** `out/<target>/<test>.json` per test,
`petcare.json` merged, and `summary.csv` with each test's status and reason and
the vetting metrics as `m_*` columns. Turning a set of statuses into a shortlist
or a plot gallery is left to your own scripts (see
[`docs/batch_runs.md`](docs/batch_runs.md)).

**10. Reproducibility and stability draws.** A verdict should be a property of
the data, not of the machine or the last digit of a flux. Before pc-fit 0.4.0
and pc-interp 0.3.1 it often was not: multiplying every flux by
(1 + 10⁻¹² g), with g a unit Gaussian, nine orders of magnitude below the
photometric noise, changed the light-curve verdict of 22% of 240 young-star
candidates judged by eye and the fitted depth by more than 10% for a third of
them. The causes were optimizers stopping short of the minimum, starts falling
into different local minima, ties between neighboring cells of a grid search,
the b–a/R★ degeneracy, and pc-interp's window comb. With the changes described
above, the same test gives 4.6% (11 of 240), the fitted depth agrees to 10⁻⁶ in
140 of the 240, and an Apple-silicon and an Intel machine disagree on 4% of
verdicts. All ten known planets in the set survive in every draw.

What remains are candidates whose data do not pick one answer: near-tied
fits, and statistics that land on a threshold. To expose them, setting
`PETCARE_STABILITY_DRAW=n` (n ≥ 1) makes the light-curve loader multiply every
flux by (1 + 10⁻¹² g), with g seeded by the TIC and n; the record notes the
draw. A survey can run draws 1 and 2 beside the ordinary run and take the
majority verdict of each test, flagging candidates whose draws disagree. Count
only the runs in which the test returned PASS, FLAG or FAIL: a run that finds
no transits (for example, because they fall inside another candidate's mask)
returns INCONCLUSIVE, and counting that as "not FAIL" lets empty runs out-vote
a real FAIL. If the runs that count are tied, keep the ordinary run's status. Our
survey does this for candidates that survive, or are refuted only by
the tests that changed between draws (`pc-jointgp`, `pc-interp`,
`pc-shapetime`, `pc-depths`, `pc-duration`, `pc-secondary`, `pc-flares`,
`pc-oddeven`, `pc-phasecurve`), about 12% of its candidates. `pc-transitlike`,
the pixel tests and the catalogue tests did not change in any draw.

---

## The result schema

Every test writes `out/<target>/<test>.json`:

```json
{
  "test": "odd_even",
  "version": "0.1.0",
  "target": {"tic": 410214986, "gaia_dr3": 6387058411482257536, "name": "DS Tuc A"},
  "candidate": {"period": 8.138268, "t0_btjd": 1332.30991, "duration_h": 3.4,
                "depth_ppm": 2936, "index": 0},
  "status": "PASS",
  "reason": "one sentence a human can read",
  "metrics": {"odd_depth_ppm": 3059, "even_depth_ppm": 2841,
              "difference_sigma": 0.6},
  "noise": {"white_ppm": 1496, "estimator": "1.4826*MAD(diff)/sqrt(2)"},
  "self_check": {"passed": true, "detail": "5 odd and 4 even transits covered"},
  "plots": ["out/TIC410214986/odd_even.png"],
  "provenance": {"lightcurve": "...", "n_points": 18342,
                 "run_utc": "2026-09-21T18:03:11Z", "git_sha": "abc1234"}
}
```

`status`:

- **`PASS`** — ran, self-check passed, candidate looks fine.
- **`FLAG`** — ran cleanly; something here needs a human.
- **`FAIL`** — ran cleanly and the candidate is refuted *by this test alone*.
- **`INCONCLUSIVE`** — could not be applied: too few epochs, no pixels, or the
  self-check failed. Not a pass and not a fail.
- **`ERROR`** — crashed. The traceback is recorded, never swallowed.

Four fields are load-bearing and easy to omit:

- **`self_check`** — every test proves it measured what it claims before it is
  allowed to report. A centroid test that cannot recover the light-curve depth
  from its own difference image returns `INCONCLUSIVE`, not a 3.6σ offset.
- **`noise`** — a null result means nothing without the level it rules out at.
- **`provenance`** — which light curve, how many points, which commit.
- **`human`** — a block for your own disposition and notes. Re-running a test
  preserves it and files the machine's previous answer under `previous`.

---

## Design rules

Each of these is here because the obvious alternative failed on a real star in
this sample.

1. **Fit the transit and the stellar variability simultaneously.** Never
   flatten first. On a star rotating in a day with a 3% amplitude, a filter
   wide enough to leave the transit alone leaves the variability too, and a
   filter narrow enough to remove the variability removes the transit.
2. **Mask the transit when fitting variability hyperparameters, and hold them
   fixed in the joint fit.** The hyperparameter likelihood on these stars is
   nearly flat along an (amplitude, quality-factor) degeneracy, and a joint fit
   free to move along it buys flexibility for free and pays for it with the
   transit.
3. **A global GP is not always the right variability model.** On the most
   active stars the marginalised likelihood prefers *no transit* to a real one.
   `pc-fit` therefore also fits a local polynomial baseline per transit window
   simultaneously with the transit (the "notch" form) and, by default, keeps
   whichever model the two agree on. Both fits and the reason for the choice go
   into the record.
4. **Match known signals by transit overlap, never by period proximity.** A
   known planet at half or twice the candidate's period must still be
   recognised.
5. **Measure uncertainties, do not propagate them.** Per-epoch depth errors
   come from repeating the measurement at off-transit phases. Propagated white
   errors were 60× too small here, which made every candidate look internally
   inconsistent.
6. **Flag, do not veto, anything that rests on young-star parameters.**
   Rotation proximity as a veto previously deleted 25 signals including a
   published one. Odd/even at the textbook 3σ would delete 18% of the known
   planets in this sample — the two worst offenders are both real planets with
   spot crossings.
7. **Record dilution; do not silently apply it.** Say which convention the
   depth is in.
8. **Thresholds are calibrated, not chosen.** Every threshold in the source is
   annotated with the cost it was measured to carry, or marked `PROVISIONAL`
   if it has not been measured yet. See [`calibration/`](calibration/).
9. **Score against the same star, not against white noise.** A statistic in
   units of single-point scatter / √N treats rotation residuals as signal: the
   post-egress rise was a "5σ" event at half of all random ephemerides on one
   star. Measure the statistic again where there is no transit and score
   against that.
10. **A verdict must survive round-off.** Change the fluxes by one part in
    10¹² and run again (section 10 of *How a run works*). If the answer moves,
    the optimizer is not converged, a search found a different local minimum,
    or a grid tie was broken arbitrarily — and the same will happen on
    someone else's computer.

---

## Tests

```bash
pytest -q
```

Unit tests cover the schema, ephemeris arithmetic, the fitting primitives and
the light-curve loaders, using synthetic data only — no network, no files from
disk.

The scientific validation is separate and runs against known young planets
(HIP 67522, V1298 Tau, DS Tuc A, AU Mic and others), checking that each test
does not refute a real planet and that the recovered depth, duration and
radius agree with the literature. That sample is
`calibration/samples/known_young_planets.csv`, and `calibration/calibrate.py` measures each test's catch rate and cost
and scans its thresholds.

---

## Credits

PetCare is by Madyson Barber and Andrew Mann, with the paper in preparation
(Barber et al.). The code was written with substantial help from Claude
(Anthropic).

Many of these tests are existing transit-vetting methods adapted to young stars,
not new inventions, and those methods deserve the citation. They include ModShift
(Thompson et al. 2018), SHP from LEO-vetter (Kunimoto et al. 2025), and LATTE's
pixel-level plots (Eisner et al. 2020). PetCare also relies on the Sonora Diamondback models (Morley et al. 2024), and the TIC, Gaia, and
MAST archives.

---

## Status

The versions used for our survey vetting are pc-fit
0.4.0, pc-interp 0.3.1 and pc-flares 0.4.0, with the other tests at the
versions in their modules at that commit; a record's `version` field and
`provenance.git_sha` say which ran. Known limitations are listed in
`calibration/README.md` and in the module docstrings.

Contributions and bug reports are welcome. If a test refutes a planet you know
to be real, that is the most useful bug report there is — please include the
JSON record.
