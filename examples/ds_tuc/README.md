# Worked example: DS Tuc A

DS Tuc A is a 45 Myr G star that rotates in 2.9 days with spots large enough to
vary by a few percent. It hosts DS Tuc A b (8.14 d) and DS Tuc A c (21.62 d, Barber
et al., in preparation). Planet c is the useful case: at about 800 ppm it is much
shallower than the star's variability.

## Run it

```bash
cd examples/ds_tuc
./run.sh
```

`data/` holds the light curves, trimmed to what PetCare reads (16 MB). Tiers 0 and 1
use them directly; tier 2 downloads about 400 MB of TESS cutouts on the first run.
Allow about 15 minutes the first time and 2 minutes after that.

Results go to `out/TIC410214986/`: one plot and one JSON per test, `fit.png` for planet c
and `fit_c1.png` for planet b, and so on. `out/summary.csv` has one row per candidate, with
each test's status and reason and the vetting metrics as `m_*` columns.

To make the light curves yourself (about 5 GB of downloads and 4 minutes):

```bash
pip install -e "../..[extract]"
pc-extract --tic 410214986 --out data
```

## What it finds

Neither planet is refuted by any test; both come out `SURVIVING` in `summary.csv`.

| | planet c | planet b |
|---|---|---|
| fit | PASS, 922 ppm, GP | PASS, 4001 ppm, GP |
| PASS / FLAG / INCONCLUSIVE / FAIL | 19 / 3 / 1 / 0 | 17 / 5 / 1 / 0 |

Each planet's row in `candidates.csv` masks the other, because the table lists both.
The INCONCLUSIVE on each is `epoch_audit`, which runs only to overrule a FAIL from
`depths`, `odd_even` or `shapetime`; none failed.
(`companion` also reports INCONCLUSIVE until the Sonora grid is downloaded, so a fresh install
shows one more INCONCLUSIVE than the counts above; `pc-companion --fetch-models` downloads it.)

(The count includes `eb_host`, a PASS here: it checks that no other signal on the star is an
eclipsing binary by its secondary eclipse, and exists only when a star has several candidates in the run.)

**A FLAG asks you to look; it isn't a verdict.** Planet b, a confirmed planet, has five
of them. That is what vetting looks like on a star this active. Worth reading for c:

- **`neighbours` FLAG:** one star could reproduce the depth if it were eclipsing. It is
  DS Tuc B, a bound companion 5.4" away. PetCare can't rule it out from the catalogue
  alone, which is why the pixel tests exist.
- **`jointgp` FLAG:** the transit stands 10.3 sigma above the same fit at null phases, but
  its depth varies between epochs more than the errors allow.
- **`flares` FLAG:** 11% of in-transit cadences are flare-affected; masking them makes
  the transit 22% deeper.
- **`centroid` and `pixels` PASS, but read them with care:** the centroid puts c on
  target only to 4.7 +/- 5.3", which cannot separate DS Tuc A from B 5.4" away, and the
  per-pixel map can only say the loss is within a 21" pixel. For planet b, at about
  4000 ppm, the centroid is on target to 0.2 +/- 0.5". Pixel tests have a depth limit,
  and near it they lose the power to tell the two stars apart.

There is deliberately no overall score. Which test objected, and why, is the information.

## The light curve matters

Planet c shows what the input costs. These are the same candidate and ephemeris, on the
same TESS sectors:

| input | epochs | fit depth | joint GP, above the null phases | result |
|---|---:|---:|---:|---|
| tessquicklook, via `pc-extract` | 12 | 922 ppm | 10.3 sigma | no FAIL |
| SPOC 120 s PDCSAP | 10 | 985 ppm | 2.2 sigma | `jointgp` FAIL |

The public SPOC light curve is too noisy to recover this planet with confidence. A
local-baseline fit still finds a dip of about the right depth, but it is not significant
once the variability is fitted alongside it. PDCSAP removes systematics before the
variability is modelled; tessquicklook fits both at once, which keeps precision on fast
rotators. Planet b, at five times the depth, is recovered from SPOC too.

The SPOC result isn't always stable either. On that light curve, tiny changes in the
assumed rotation period can send the ephemeris refinement off the transit, so if you
see a depth near zero there, check the fitted `t0` against your input. The SPOC row above was run with `--prot 2.85`;
without it the fit lands 9 hours off the transit.

## Your own targets

`candidates.csv` shows the columns. `ra` and `dec` here are Gaia positions; add them, or a
stellar catalogue, for high proper motion stars. Give `age_myr` where you know it, and a
`prot` column if you know the rotation period better than a Lomb-Scargle will. Here it
measures 2.93 d.
