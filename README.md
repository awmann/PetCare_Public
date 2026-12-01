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
```

Python 3.10+. [`docs/setup.md`](docs/setup.md) covers getting light curves
(including [tessquicklook](https://github.com/awmann/tessquicklook)), rotation
periods, environment variables and credentials. **PetCare assumes your light
curve is already corrected for dilution.**

### Accounts and credentials

Tiers 0–2 need no accounts: MAST, TESScut, Gaia, the TIC, ExoFOP and the LCO
archive are all queried anonymously. Only `pc-archival` (tier 3) logs in to
anything, and it reads everything from the environment:

| for | PetCare looks for | how to set it up |
|---|---|---|
| DEATHSTAR (all of `pc-archival`) | `$PETCARE_DEATHSTAR` (the checkout) and `$PETCARE_DEATHSTAR_PYTHON` (its interpreter), or `--deathstar` / `--deathstar-python` | [setup.md § Ground-based archives](docs/setup.md#ground-based-archives) |
| ATLAS forced photometry | `$ATLAS_API_TOKEN` (or `$ATLAS_TOKEN`), else `$ATLAS_USERNAME` + `$ATLAS_PASSWORD` | register at <https://fallingstar-data.com/forcedphot/>, a separate account from any other ATLAS login |
| ZTF | the IRSA login `ztfquery` stores in `~/.ztfquery` | run `ztfquery.io.set_account('irsa')` once, in DEATHSTAR's environment |

Without them `pc-archival` returns INCONCLUSIVE and says which one is missing;
nothing else is affected. Export them in `~/.zshenv` (or source a file in your
job), not `~/.zshrc`, which batch jobs don't read. `pc-doctor --check-credentials`
tries each login without printing it. Details in
[`docs/setup.md`](docs/setup.md#credentials).

---

## Quick start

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
eclipsing binary caught in the TESS pixels and resolved in ZTF).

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
best-covered of thirteen shown).

![DS Tuc A c individual transits](docs/images/dstuc_c_transits_individual.png)

**Is the dip bigger than what the detrending invents?** (`pc-interp`) The same mask
dropped at 408 random times on this star shows what interpolating the GP across a gap
leaves behind on its own; the real epochs are compared with that.

![DS Tuc A c interpolation test](docs/images/dstuc_c_interp.png)

**Each transit fitted jointly with the variability, against the same fit where there is
no transit** (`pc-jointgp`). The candidate (red line, right) stands 10.3σ above the
null phases.

![DS Tuc A c joint GP test](docs/images/dstuc_c_jointgp.png)

**Which star is the signal on?** (`pc-centroid`, TOI-1556.01) The depth image (middle)
peaks on a neighbour 37″ away (green ×), not the target (black +), in each sector shown.
DEATHSTAR then finds that neighbour eclipsing in ZTF.

![TOI-1556.01 difference imaging](examples/toi1556/figures/centroid.png)

---

## The tests

Tiered by cost. Tiers 0 and 1 are cheap enough to run on everything.

### Tier 0 — catalogue only, no light curve needed

| tool | question |
|---|---|
| `pc-stellar` | what are this star's parameters, and how well known are they? |
| `pc-neighbours` | which nearby star could reproduce this depth if it were eclipsing? |
| `pc-astrometry` | does Gaia astrometry indicate an unresolved companion? |

### Tier 1 — light curve only

| tool | question |
|---|---|
| `pc-fit` | simultaneous variability + transit fit: refined P, t0, depth, T14, b, a/R★ |
| `pc-depths` | are the per-epoch depths mutually consistent, and does one epoch carry the detection? |
| `pc-oddeven` | do odd and even transits have the same depth? |
| `pc-secondary` | is there a secondary eclipse at *any* phase? ellipsoidal or beaming signal? |
| `pc-duration` | is the duration physical for this star's density? |
| `pc-shape` | is the ingress fraction planet-like, or V-shaped and grazing? |
| `pc-companion` | at this age, is the radius a planet, a brown dwarf, or a star? |
| `pc-rotation` | is the period a harmonic of the rotation period? |
| `pc-phasecurve` | is the dip a sharp transit, or the star's own modulation at that period — does it repeat where the star repeats? Modulation is blamed only in a view that could see a transit of the candidate's depth. |
| `pc-shapetime` | does the transit keep its duration and depth over the years, as a planet's does? |
| `pc-epochaudit` | do the transits agree when each is fitted together with the star's variability? Overrules a FAIL from `pc-depths`, `pc-shapetime` or `pc-oddeven` when they do |
| `pc-flares` | is the fold carried by flare-adjacent cadences? |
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
| `pc-archival` | is the transit present in ground-based archival photometry (via DEATHSTAR)? |
| `pc-crossmatch` | does an independent light curve of the same star measure the same depth? |
| `pc-followup` | what has already been observed, on ExoFOP and in the LCO archive? |

`pc-archival` is a thin driver: it calls
[DEATHSTAR](https://github.com/awmann/DEATHSTAR) (Ross et al. 2024) as a
subprocess rather than vendoring it, so DEATHSTAR stays at its own checkout,
in its own environment, and keeps its own citation. Point `--deathstar` (or
`$PETCARE_DEATHSTAR`) at that checkout and `--deathstar-python` at the
interpreter it was installed into.

### Cross-target — run once over a whole candidate list

| tool | question |
|---|---|
| `pc-dedup` | is the same signal appearing on several nearby stars? |
| `pc-known` | is this already a catalogued TOI, TCE, eclipsing binary or variable? |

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
  `pc-neighbours`, `pc-followup`, `pc-archival` or `pc-crossmatch`, whatever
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
- *Starts* (0.3.4). Each fit is optimized from a structured set of starts:
  - the default start;
  - a grid in b (0.1, 0.45, 0.75, 0.92), each with the a/R* that reproduces
    the seed duration;
  - a grazing start (b = 1);
  - one random start.

  The best result is then polished from where it landed. If t0 or the
  period finishes on its bound, that bound is widened (×3, capped at 1 T14
  and 2% of P) and the fit continues from there, once.
- *Grazing* (0.3.3). b runs up to 1 + Rp/R*. b = 0 is a physical edge, not a
  railed parameter.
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

**5. One test overrules others** (`petcare/verdict.py`). If `pc-epochaudit`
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

**6. Every light-curve test leaves a plot.** A test that stops before drawing
its own figure still gets one (`plotting.fallback_plot`, called from
`driver._run_one` and `cli.finish` before the JSON is written). The fallback
plot has four panels, stamped with the verdict:

- the light curve with the variability model;
- the full-orbit fold with variability kept;
- the full-orbit fold with variability removed (transit and phase 0.5
  shaded);
- the transit window.

`FALLBACK_TESTS` lists which tests get one.

**7. Pixels** (`pc-centroid`, engine in `petcare/diffimage.py`).

- *Difference image.* Per sector, each pixel gets its own quadratic baseline
  in every transit window. The baseline minus the in-transit mean is a depth
  image, and the epochs are combined with inverse-variance weights.
- *Scene.* The scene is every Gaia DR3 star in the cutout, propagated to the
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

**8. What the driver writes.** `out/<target>/<test>.json` per test,
`petcare.json` merged, and `summary.csv` with each test's status and reason and
the vetting metrics as `m_*` columns. Turning a set of statuses into a shortlist
or a plot gallery is left to your own scripts (see
[`docs/batch_runs.md`](docs/batch_runs.md)).

---

## The result schema

Every test writes `out/<target>/<test>.json`:

```json
{
  "test": "odd_even",
  "version": "0.1.0",
  "target": {"tic": 410214986, "gaia_dr3": "6387058411482257536", "name": "DS Tuc A"},
  "candidate": {"period": 8.138268, "t0_btjd": 1332.30991, "duration_h": 3.4,
                "depth_ppm": 2936, "index": 0},
  "status": "PASS",
  "reason": "one sentence a human can read",
  "metrics": {"odd_depth_ppm": 3059, "even_depth_ppm": 2841,
              "difference_sigma": 0.6},
  "noise": {"white_ppm": 1496, "estimator": "1.4826*MAD(diff)/sqrt(2)"},
  "self_check": {"passed": true, "detail": "5 odd and 4 even transits covered"},
  "plots": ["out/DS_Tuc_A/odd_even.png"],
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
pixel-level plots (Eisner et al. 2020). PetCare also relies on DEATHSTAR (Ross et al.
2024), the Sonora Diamondback models (Morley et al. 2024), and the TIC, Gaia, and
MAST archives.

---

## Status

Working and validated against known planets; thresholds still being
calibrated. Known limitations are listed in `calibration/README.md` and in the
module docstrings. `pc-archival` depends on an external DEATHSTAR checkout and
is exercised least.

Contributions and bug reports are welcome. If a test refutes a planet you know
to be real, that is the most useful bug report there is — please include the
JSON record.
