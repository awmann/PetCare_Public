# Worked example: TOI-1556.01, a nearby eclipsing binary

TOI-1556.01 is a 1.44 d, roughly 0.1–0.2% signal on TIC 405794804 (T = 9.8). TFOPWG
has dispositioned it a false positive: a nearby eclipsing binary (NEB). This example
shows PetCare reaching the same answer from the TESS data alone: the depth depends on
the aperture, and the pixels place the signal on a neighbor.

## Run it

```bash
cd examples/toi1556
./run.sh
```

`data/` holds the tessquicklook light curves for 12 sectors (2 MB). Tiers 0 and 1 use
them directly; tier 2 downloads TESS cutouts on the first run, and tier 3 fetches the
QLP and TESS-SPOC light curves from MAST.

## What it finds

24 tests: 11 PASS, 9 FLAG, 1 FAIL, 3 INCONCLUSIVE (`companion`, which needs the star's
age; `followup`, which finds nothing bearing on this candidate; and `epoch_audit`, which
runs only to overrule a FAIL from `depths`, `odd_even` or `shapetime`). The one FAIL is
`centroid` (below), and it is enough: the candidate comes out `REFUTED` in `summary.csv`.

Most of the light-curve tests pass: the dip is box-shaped, odd and even transits match,
the duration fits the star, and there is no secondary eclipse. A blend that dilutes a
deep eclipse down to a shallow one looks like a planet in the light curve alone. The
tests that catch it are the ones that look at *where* the light comes from.

**1. The depth depends on the aperture** (`instrument` FLAG). Per sector, the depth
ranges from 162 to 1619 ppm (chi2 = 307 for 11 dof). A planet's depth does not care which
detector recorded it. A neighbour's contribution does, because how much of it falls in
the aperture changes with the pointing. `crossmatch` sees the same thing between
pipelines: 746 ppm in tessquicklook, 1011 in TESS-SPOC and 2668 in QLP, each with its own
aperture, against errors of 20-30 ppm. It is also why the fit's pooled depth (785 ppm) is lower than the
TOI catalogue's: there is no single depth to measure.

**2. The pixels point at a neighbour** (`centroid` FAIL).

![centroid](figures/centroid.png)

Each row is one sector. In the middle column (where the flux goes missing in transit)
the dip sits on a star 37.9" to the south-west of the target (red circle, green cross),
not on the target (black +). In the right column the target-only model leaves almost
all of the signal behind. Across 10 sectors the offset is 37.3 +/- 0.3" (119 sigma), and
the neighbour fits the depth image better than the target by delta-chi2 = 13394, where
chance alone reaches 25. `pixels` agrees: in every sector where the transit is detected
per pixel, the deepest pixel is off target.

## Reading it

The light-curve tests say the dip looks like a transit, and that is all they can say.
`instrument` and `crossmatch` say the depth depends on the aperture, which a blend does
and a planet does not. `centroid` says which star the light is coming from, and its FAIL
alone refutes the candidate. Read together, they make a stronger case than any one of
them alone.
