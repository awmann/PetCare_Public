# Running many candidates

Nothing in PetCare knows where your files are. Every test takes its light curves, stellar
catalogue and candidate list as arguments, or reads them from environment variables (the
full list is in [setup.md](setup.md#environment-variables)). For a large run, keep those
settings in a small script of your own, outside the repository, so the checkout stays
shareable and nobody inherits one machine's directory layout:

```bash
#!/bin/sh
export PETCARE_LC_ROOTS=/data/lightcurves          # colon-separated
export PETCARE_STELLAR_CATALOG=/data/stellar.parquet
export PETCARE_CACHE=/scratch/petcare_cache
petcare --candidates "$1" --tiers 0 1 --out /data/petcare_out
```

The repository's `.gitignore` ignores `local/`, `*_local.py`, `local_*.py` and `env.sh`, so
a copy kept in the checkout under one of those names will not be committed by accident.

## Getting it right at scale

**Run cheap tiers first.** Tiers 0 and 1 use only the light curve and catalogues. Run
tier 2 (pixels and cutouts) and tier 3 (follow-up archives) on what survives; it downloads per star.

**Skip the plots.** Every test writes a PNG, and on a large run those dominate the disk.
Pass `--no-plot` for a bulk run, then re-run the candidates you want to read. The
`m_*` columns of `summary.csv` carry the vetting metrics for sorting and cutting.

**Keep outputs and caches off synced folders.** A large run rewrites its outputs and cache
constantly; cloud sync clients struggle with that, and some evict
files to free space mid-run.

**Resuming.** `--start N` skips the first N rows of the table; results are keyed on
(TIC, candidate index), so rows before it keep their numbering and are not overwritten.
`--only` and `--skip` re-run or leave out named tests, and a pass with `--only` merges into
the existing `petcare.json`.

## Injection-recovery runs

To measure how often the tests keep a planet, inject transits into your own light curves
and vet them like any candidate, with one extra flag:

```bash
petcare --candidates injected.csv --lc-root /data/injected_lcs --tiers 0 1 \
        --injected_planet --no-plot --out /data/petcare_injections
```

PetCare does not do the injecting: the light curves you point it at must already contain
the transit, and the table gives its period, epoch and duration as for a real candidate.

An injected transit exists only in the light curve. The pixels do not hold it, and no
catalogue or archive knows about it, so the tests that look there would return the host
star's own answer for every injection on it. With `--injected_planet` the driver never
runs them, whatever `--tiers` or `--only` ask for:

| skipped | why |
|---|---|
| `pc-centroid`, `pc-pixels` | pixel-level: the cutouts do not contain the transit |
| `pc-astrometry`, `pc-neighbours` | Gaia lookups: they describe the star, not the injection |
| `pc-followup`, `pc-crossmatch` | ground-based and other-pipeline data: none of it contains the transit |

The stellar parameters and every light-curve test run as usual. `petcare --list-tests
--injected_planet` prints which tests run. Each merged record lists what was skipped
(`injected`), `summary.csv` has an `injected` column, and results of the skipped tests
left in the output folder by an ordinary run are not carried into the record. Once the
star's parameters are cached (or come from `--catalog`), a run in this mode makes no
network request, so it can be run in bulk.

Two things to keep in mind when reading the result:

- **It is the recovery rate of the light-curve tests only.** The skipped tests can reject
  real planets too (in a crowded field, for example), and injections cannot measure that.
- **Use a separate output folder** from the real candidates on the same star, so records
  of injected and real signals never merge.

**Look for repeated signals.** `pc-dedup` finds the same signal on several nearby stars,
which is usually one bright eclipsing binary contaminating its neighbours.
