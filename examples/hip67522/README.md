# Worked example: HIP 67522

HIP 67522 is a 17 Myr G star rotating in 1.42 days, twice as fast as DS Tuc A, with two
published transiting planets. Start with [`../ds_tuc`](../ds_tuc/README.md); this example
adds what a faster rotator does, and what a test does when it cannot see a planet.

```bash
cd examples/hip67522
./run.sh
```

`data/` holds the light curves (6 MB), made with `pc-extract --tic 166527623 --out data`.
Tier 2 downloads about 170 MB of cutouts. Allow about 10 minutes the first time.
Plots for planet b are `out/TIC166527623/<test>.png`, and for planet c `<test>_c1.png`.

The rotation period comes from a per-sector Lomb-Scargle: 1.4185 d. One sector lands on
the harmonic at 0.708 d, and taking the median across sectors stops it deciding the answer.

## What it finds

| | planet b | planet c |
|---|---|---|
| fit | PASS, 5432 ppm | PASS, 3013 ppm |
| PASS / FLAG / INCONCLUSIVE / FAIL | 16 / 6 / 1 / 0 | 16 / 5 / 2 / 0 |
| joint GP, above the null phases | FLAG, 40 sigma | PASS, 9.9 sigma |
| `interp` | PASS | FLAG |

The INCONCLUSIVE on both is `epoch_audit`, which runs only to overrule a FAIL from
`depths`, `odd_even` or `shapetime`; none failed. Planet c's second is `centroid`: the
transit is detected at 4.0 sigma in the pixels, under the 5 sigma needed to place it.
(`companion` also reports INCONCLUSIVE until the Sonora grid is downloaded, which moves one
PASS to INCONCLUSIVE in the counts above; `pc-companion --fetch-models` downloads it.)

**Planet c shows what a test does when it cannot see a planet.** On its own statistics,
`interp` objects to c: only 6 epochs, and on a star this active the same detrending at
random times scatters by 83 times the white noise. Judged epoch by epoch against the random windows
of its own sector, the shoulder-corrected excess stands at 1.6 sigma.

Before it fails a candidate, the test injects copies of the candidate's own depth at 12
other phases and asks how often those pass. For c, 42% do: on this star the test would
also object to a real transit this deep, so it cannot refute it, and the result is a FLAG
that records the power. A deeper transit, or one the tests could have seen and did
not, still fails.

b's `jointgp` FLAG is not about significance: b stands 40 sigma above the same fit at 46
phases with no transit, but its 18 per-transit depths scatter more than their errors
allow (chi2 180 for 17 dof). Spots crossed by the planet, or unocculted spots changing
between transits, do that to a real planet, so depth consistency only ever flags.

Read a FLAG as "look at this, for this reason". c's other flags are worth reading too:
`flares` finds the transit 46% deeper with flares masked, and `secondary` reports a
possible 5.0 sigma dip at phase 0.11, 15,500 ppm deep. A secondary FAIL needs 6 sigma,
so this is a FLAG. With only 7 transits on a star this active, the phase scan's 1-sigma
noise is 3,100 ppm, as deep as the transit itself, so look at the plot before reading
anything into it.
