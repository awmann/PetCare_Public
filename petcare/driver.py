"""The driver: run the tests and merge their JSONs and vetting metrics.

It runs each test by building that test's own argument parser and calling its
``run(ctx)``.  Nothing is reimplemented here, and the driver has no vetting
logic of its own -- it merges JSONs, it does not re-derive anything.  The one
place a test's status is superseded by another's is ``petcare.verdict`` (the
per-epoch audit), and the summary lists every case.  The one thing the driver
decides is the duration retry (``t14_retry_seed``): when the fit did not
converge and the search duration is far shorter than the star allows, the
tests are run again from a longer starting duration.  A test
must behave identically whether it is invoked from here or from the command
line, and reusing its parser is what guarantees that.

**No overall score is computed.**  The per-test statuses are reported side by
side, because *which* test objected is the information and a scalar hides it.
The standing preference on this project is to let a few bad candidates through
and disprove them with follow-up rather than to build an aggressive automatic
cut; a single number invites the opposite.

This module is deliberately free of hardcoded paths.  The light-curve roots,
the stellar catalogue and the candidate list are inputs.  The local script
that knows where those live on a particular machine lives outside the
repository.
"""

from __future__ import annotations

import json
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from . import cli
from . import metrics as vetting_metrics
from .redact import redact
from .result import Status, utc_now
from .verdict import (EB_HOST, disposition, eb_host_record, effective_statuses,
                      is_eclipsing_binary)

#: Every test, with its tier and whether it consumes ``pc_fit``'s output.
#: Tier 0 is catalogue-only, 1 is light-curve-only, 2 needs pixels, 3 hits
#: external archives.  Order within a tier is the order they run in.
#: Tier 9 runs on request only (``--only name``): a test not yet adopted for
#: every candidate.
TESTS = [
    # (name, module, tier, uses_fit)
    ("stellar",    "pc_stellar",    0, False),
    ("followup",   "pc_followup",   3, True),
    ("astrometry", "pc_astrometry", 0, False),
    ("neighbours", "pc_neighbours", 0, True),
    ("fit",        "pc_fit",        1, False),
    ("depths",     "pc_depths",     1, True),
    ("odd_even",   "pc_oddeven",    1, True),
    ("shape",      "pc_shape",      1, True),
    ("duration",   "pc_duration",   1, True),
    ("companion",  "pc_companion",  1, True),
    ("secondary",  "pc_secondary",  1, True),
    ("instrument", "pc_instrument", 1, True),
    ("rotation",   "pc_rotation",   1, True),
    ("phasecurve", "pc_phasecurve", 1, True),
    ("shapetime",  "pc_shapetime",  1, True),
    ("interp",     "pc_interp",     1, True),
    ("jointgp",    "pc_jointgp",    1, True),
    ("uniqueness", "pc_uniqueness", 1, True),
    ("flares",     "pc_flares",     1, True),
    ("transitlike", "pc_transitlike", 1, False),   # tier 1 since 0.3.0
    ("gap",        "pc_gap",        9, True),
    # after the three tests it overrules, so it can see whether one of them failed
    ("epoch_audit", "pc_epochaudit", 1, True),
    ("centroid",   "pc_centroid",   2, True),
    ("pixels",     "pc_pixels",     2, True),
    ("archival",   "pc_archival",   3, True),
    ("crossmatch", "pc_crossmatch", 3, True),
]

TEST_BY_NAME = {name: (mod, tier, uses_fit) for name, mod, tier, uses_fit in TESTS}

#: Injection-recovery runs (``--injected_planet``).  A transit injected into
#: a light curve exists nowhere else: the pixels do not hold it, and Gaia, ExoFOP and the
#: archives know nothing of it.  These tests would return the host star's own answer for
#: every injection on it (and query the same catalogues each time), so the mode never runs
#: them, whatever ``--tiers`` or ``--only`` ask for.  What is left measures the recovery of
#: the light-curve tests only; the skipped tests can reject real planets too (a crowded
#: field), and injections cannot measure that.
INJECTED_SKIP = ("astrometry", "neighbours", "followup",
                 "centroid", "pixels", "archival", "crossmatch")
INJECTED_WHY = ("an injected transit is in the light curve only: tests of the pixels, the "
                "catalogues and the archives cannot respond to it and were not run")

#: Duration retry.  A box
#: search's duration is biased short on active stars (its local window eats the transit
#: wings), and when pc_fit cannot converge every duration-dependent test is then judged on
#: that short box: AU Mic b (search T14 1.4 h) was refuted by pc_interp.  When the fit did
#: not converge and the input T14 is under T14_RETRY_RATIO_MAX of the central-transit
#: duration the star's density allows, the pass is run again at T14_RETRY_SEED_FRAC x
#: central (b ~ 0.6) and that run is the one recorded.  Validated on benchmark planets
#: seeded at 0.4 x T14 (AU Mic b 4 -> 0 FAILs, none worse) and on 60 random refuted
#: candidates (2 gained no FAIL; the rest stayed refuted).
T14_RETRY_RATIO_MAX = 0.6
T14_RETRY_SEED_FRAC = 0.8
#: pc_transitlike durations above this multiple of the central crossing are not trusted as a seed.
SHAPE_T14_RATIO_MAX = 1.25


def t14_retry_seed(records: dict) -> dict | None:
    """The retry duration after a pass that ran pc_fit and pc_duration, or None."""
    fit, dur = records.get("fit") or {}, records.get("duration") or {}
    m = dur.get("metrics") or {}
    ratio, t14 = m.get("duration_ratio_observed_over_central"), m.get("duration_h")
    if not fit or not ratio or not t14 or ratio >= T14_RETRY_RATIO_MAX:
        return None
    if fit.get("status") in (Status.PASS, Status.FLAG):
        # Second trigger: the fit converged, but on a transit under
        # T14_RETRY_RATIO_MAX of both the central crossing and the duration pc_transitlike measures
        # independently on the raw flux, and pc_transitlike passes without sitting near its own upper
        # duration bound.  pc_fit keeps the basin its seed starts in: V1298 Tau c (search seed 1.96 h)
        # settled at 2.17 h on one reduction and 4.8 h on another, and at 2.17 h pc_interp and pc_flares
        # judged half a transit.  The pass is run again from pc_transitlike's duration and kept only if
        # its fit shows the transit more strongly (run_candidate); a blunt re-seed of every short fit
        # ran away to wide "transits" that absorb variability.  On 60 short-duration candidates it
        # fired on 7, was kept on 3 and changed 1 verdict.
        tl = records.get("transitlike") or {}
        tm = tl.get("metrics") or {}
        t_shape, r_shape = tm.get("t14_h"), tm.get("t14_ratio")
        if tl.get("status") != Status.PASS or not t_shape or not r_shape or r_shape > SHAPE_T14_RATIO_MAX \
                or float(t14) >= T14_RETRY_RATIO_MAX * float(t_shape):
            return None
        return {"input_t14_h": float(t14), "ratio_to_central": float(ratio), "seed_t14_h": float(t_shape),
                "kind": "fit converged short of pc_transitlike's duration"}
    return {"input_t14_h": float(t14), "ratio_to_central": float(ratio),
            "seed_t14_h": T14_RETRY_SEED_FRAC * float(t14) / float(ratio)}


def _fit_delta_logl(records: dict):
    """pc_fit's delta lnL against no transit, or None when it is missing or not a usable number."""
    v = ((records.get("fit") or {}).get("metrics") or {}).get("delta_logl_vs_no_transit")
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if abs(v) < 1e8 else None      # a collapsed-error fit reports ~5e11


@dataclass
class DriverOptions:
    """Everything the driver needs, all of it passed in."""

    out: str = "out"
    tiers: tuple = (0, 1)
    only: tuple = ()
    skip: tuple = ()
    catalog: str | None = None
    lc_root: tuple = ()
    lc: tuple = ()
    known: tuple = ()
    no_plot: bool = False
    quiet: bool = False
    t14_retry: bool = True
    injected: bool = False                      # injection-recovery mode: see INJECTED_SKIP
    extra: dict = field(default_factory=dict)   # {test_name: [cli tokens]}

    def selected(self) -> list:
        names = [n for n, _, tier, _ in TESTS if tier in self.tiers]
        if self.only:
            names = [n for n in names if n in self.only]
            # --only overrides the tier filter: asking for a test by name is
            # asking for it, not asking whether its tier was enabled
            for n in self.only:
                if n not in names and n in TEST_BY_NAME:
                    names.append(n)
            names = [n for n, *_ in TESTS if n in names]
        names = [n for n in names if n not in self.skip]
        if self.injected:
            names = [n for n in names if n not in INJECTED_SKIP]

        # A test that reads the fit has to run after it, whatever tier it is
        # in.  pc_neighbours is tier 0 and needs the depth: run in catalogue
        # order it has no depth to attribute to a neighbour and returns
        # INCONCLUSIVE on every candidate whose input table lacks one.
        if "fit" in names:
            before = [n for n in names
                      if n != "fit" and not TEST_BY_NAME[n][2]]
            after = [n for n in names if n != "fit" and TEST_BY_NAME[n][2]]
            names = before + ["fit"] + after
        return names


# --------------------------------------------------------------------------


def run_candidate(target: dict, candidate: dict, opts: DriverOptions) -> dict:
    """Run the selected tests on one candidate and merge the records.

    ``target`` carries ``tic``/``gaia``/``name``/``ra``/``dec``;
    ``candidate`` carries ``period``/``t0``/``duration``/``depth``/``index``.
    Both are plain dicts so the caller need not import anything from here.
    """
    t_start = time.time()
    slug = _slug(target)
    outdir = Path(opts.out) / slug
    idx = candidate.get("index") or 0
    path = outdir / (f"petcare_c{idx}.json" if idx else "petcare.json")
    selected = opts.selected()

    # A pass that does not re-run the fit (tier 2 after tiers 0-1, or --only) starts from
    # the duration an earlier duration retry settled on, so every test sees the same box.
    retry = None
    if opts.t14_retry and "fit" not in selected and path.exists():
        try:
            retry = json.loads(path.read_text()).get("t14_retry")
        except (OSError, json.JSONDecodeError):
            retry = None
        if retry and retry.get("seed_t14_h"):
            candidate = dict(candidate, duration=float(retry["seed_t14_h"]))

    records, order = _run_pass(selected, target, candidate, opts)
    if opts.t14_retry and "fit" in selected and "duration" in selected:
        retry = t14_retry_seed(records)
        if retry:
            shape = bool(retry.get("kind"))
            why = ("the fit converged short of pc_transitlike's duration" if shape else "the fit did not converge")
            retry["note"] = (f"input T14 {retry['input_t14_h']:.2f} h is {retry['ratio_to_central']:.2f} of the "
                             f"central-transit duration and {why}; this pass was run again "
                             f"at {retry['seed_t14_h']:.2f} h and that run is the one recorded")
            retry["first_pass"] = {n: r.get("status") for n, r in records.items()}
            if not opts.quiet:
                print(f"    duration retry: {retry['note']}")
            first_candidate, first_dl = candidate, _fit_delta_logl(records)
            candidate = dict(candidate, duration=float(retry["seed_t14_h"]))
            records, order = _run_pass(selected, target, candidate, opts)
            if shape:
                # The first fit converged, so the retry is kept only if its fit shows the transit more
                # strongly; otherwise the first pass is run again so the files on disk are its own.
                new_dl = _fit_delta_logl(records)
                retry["first_delta_logl"], retry["retry_delta_logl"] = first_dl, new_dl
                ok = ((records.get("fit") or {}).get("status") in (Status.PASS, Status.FLAG)
                      and new_dl is not None and first_dl is not None and new_dl > first_dl)
                if not ok:
                    retry["tried_seed_t14_h"] = retry.pop("seed_t14_h")
                    retry["kept"] = "first pass"
                    retry["note"] = (f"a retry at pc_transitlike's {retry['tried_seed_t14_h']:.2f} h gave a weaker "
                                     f"fit (delta lnL {new_dl} against {first_dl}); the first pass is the one recorded")
                    candidate = first_candidate
                    records, order = _run_pass(selected, target, candidate, opts)
                else:
                    retry["kept"] = "retry"

    merged = {
        "schema": "petcare-merged/1.0",
        "run_utc": utc_now(),
        "seconds": round(time.time() - t_start, 2),
        "target": target,
        "candidate": candidate,
        "tests_run": order,
        "tests": records,
        "summary": summarise(records),
        "note": ("no overall score is computed on purpose: which test "
                 "objected is the information, and a scalar hides it"),
    }
    if retry:
        merged["t14_retry"] = retry
    if opts.injected:
        merged["injected"] = {"skipped": list(INJECTED_SKIP), "why": INJECTED_WHY}

    outdir.mkdir(parents=True, exist_ok=True)
    # Merge into the previous record rather than replacing it.  The intended
    # workflow is tiers 0-1 over everything and then tier 2 on a shortlist, and
    # a --only run that replaced the record threw away the twelve tests that
    # had already run -- which is how a tier-2 pass on one candidate list left
    # each merged record holding one test.  Tests not re-run are carried
    # forward, with the newer answer winning wherever both exist.
    if path.exists():
        try:
            old = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            old = {}
        if old.get("human"):
            merged["human"] = old["human"]
        kept = {k: v for k, v in (old.get("tests") or {}).items()
                if k not in records}
        if opts.injected:    # an earlier, ordinary run of this folder must not lend its answers
            kept = {k: v for k, v in kept.items() if k not in INJECTED_SKIP}
        if kept:
            merged["tests"] = {**kept, **records}
            merged["tests_run"] = ([n for n, *_ in TESTS
                                    if n in merged["tests"]]
                                   + [n for n in merged["tests"]
                                      if n not in TEST_BY_NAME])
            merged["summary"] = summarise(merged["tests"])
            merged["carried_forward"] = sorted(kept)
            merged["ran_this_pass"] = list(order)
    # Reported, never graded: recomputed from every test on record, so a --only
    # pass refreshes it too (see petcare.metrics).
    try:
        merged["vetting_metrics"] = vetting_metrics.collect(merged)
    except Exception as exc:  # noqa: BLE001 -- the metrics must never cost a verdict
        merged["vetting_metrics"] = {"version": vetting_metrics.VERSION,
                                     "error": f"{type(exc).__name__}: {exc}"}
    merged = redact(merged)      # a crashed test's message and traceback are built here, not in Result
    path.write_text(json.dumps(merged, indent=2, allow_nan=False, default=str))
    merged["path"] = str(path)
    return merged


def _run_pass(names, target, candidate, opts) -> tuple:
    """Run ``names`` in order; ``({test: record}, [order])``."""
    records, order = {}, []
    for name in names:
        module, _, uses_fit = TEST_BY_NAME[name]
        started = time.time()
        try:
            record = _run_one(name, module, target, candidate, opts, uses_fit)
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - a crashing test must not
            # take the candidate down with it; record it and carry on
            record = {"test": name, "status": Status.ERROR,
                      "reason": f"{type(exc).__name__}: {exc}",
                      "traceback": traceback.format_exc()}
        record["seconds"] = round(time.time() - started, 2)
        records[name] = record
        order.append(name)
        if not opts.quiet:
            _print_line(name, record)
    return records, order


def _run_one(name, module_name, target, candidate, opts, uses_fit) -> dict:
    import importlib

    mod = importlib.import_module(f".scripts.{module_name}", package="petcare")
    parser = cli.base_parser(name, mod.__doc__ or name)
    if hasattr(mod, "add_arguments"):
        parser = mod.add_arguments(parser)

    argv = _argv(target, candidate, opts, uses_fit)
    argv += list(opts.extra.get(name, []))
    args = parser.parse_args(argv)
    ctx = cli.Context.from_args(args)
    result = mod.run(ctx)
    from .plotting import fallback_plot
    fallback_plot(ctx, result)          # a test that stopped early still shows its data
    result.write(ctx.out)
    return result.to_dict()


def _argv(target, candidate, opts, uses_fit) -> list:
    argv = []
    for key, flag in (("tic", "--tic"), ("gaia", "--gaia"), ("name", "--name"),
                      ("ra", "--ra"), ("dec", "--dec"), ("age_myr", "--age"),
                      ("prot", "--prot")):
        if target.get(key) is not None:
            argv += [flag, str(target[key])]
    for key, flag in (("period", "--period"), ("t0", "--t0"),
                      ("duration", "--duration"), ("depth", "--depth"),
                      ("index", "--index")):
        if candidate.get(key) is None:
            continue
        # A non-positive search depth is no depth at all (and "--depth -12"
        # is not even parseable): the tests then treat the depth as unknown.
        if key == "depth" and float(candidate[key]) <= 0:
            continue
        argv += [f"{flag}={candidate[key]}"]

    argv += ["--out", str(opts.out)]
    if opts.catalog:
        argv += ["--catalog", str(opts.catalog)]
    if opts.lc_root:
        argv += ["--lc-root", *[str(p) for p in opts.lc_root]]
    if opts.lc:
        argv += ["--lc", *[str(p) for p in opts.lc]]
    # Known signals: the driver's global list plus anything specific to this
    # candidate (the other planets on the same star, which every modelling
    # test has to mask).
    known = list(opts.known) + list(candidate.get("known") or [])
    if known:
        argv += ["--known", *[str(k) for k in known]]
    if opts.no_plot:
        argv += ["--no-plot"]
    argv += ["--quiet"]
    if uses_fit:
        argv += ["--use-fit"]
    return argv


# --------------------------------------------------------------------------


def summarise(records: dict) -> dict:
    """Counts by status, and the tests that objected, worst first."""
    # The statuses counted are the effective ones: a passing per-epoch audit
    # turns the FAIL of a test it overrules into a FLAG (petcare.verdict).  The
    # records themselves are untouched, and "overruled" says what changed.
    status, overruled = effective_statuses(records)
    counts = {s: 0 for s in Status.ALL}
    for st in status.values():
        counts[st] = counts.get(st, 0) + 1

    def sev(item):
        return Status.SEVERITY.get(status[item[0]], 9)

    ranked = sorted(records.items(), key=sev)
    return {
        # not a score: REFUTED = a test failed; NO TRANSIT RECOVERED = nothing failed but neither
        # the fit nor the phase curve found a dip; SURVIVING otherwise (petcare.verdict)
        "disposition": disposition(records, status),
        "counts": counts,
        "n_tests": len(records),
        "objections": [
            {"test": n, "status": status[n], "reason": rec.get("reason")}
            for n, rec in ranked
            if status[n] in (Status.FAIL, Status.FLAG, Status.ERROR)],
        "overruled": overruled,
        "inconclusive": [n for n in records if status[n] == Status.INCONCLUSIVE],
        "passed": [n for n in records if status[n] == Status.PASS],
    }


def apply_eb_host(paths: list) -> list:
    """The star-level rule, after every candidate of a run has its record.

    ``paths`` are the merged records just written.  For each star with more
    than one candidate in the run, every candidate that is not itself an
    eclipsing binary gets an ``eb_host`` record (FAIL if another signal on the
    star is one, PASS if not), its summary is recomputed and its file
    rewritten.  Returns the re-read merged records of the files it changed.
    """
    stars = {}
    for path in paths:
        try:
            m = json.loads(Path(path).read_text())
        except (OSError, json.JSONDecodeError):
            continue
        tic = (m.get("target") or {}).get("tic")
        if tic is not None:
            stars.setdefault(str(tic), []).append((Path(path), m))
    changed = []
    for group in stars.values():
        if len(group) < 2:
            continue
        ebs = {}
        for path, m in group:
            tests = m.get("tests") or {}
            if is_eclipsing_binary({k: v for k, v in tests.items() if k != EB_HOST}):
                c = m.get("candidate") or {}
                ebs[path] = {"label": c.get("index") or 0, "period": c.get("period"), "t0": c.get("t0"),
                             "reason": (tests.get("secondary") or {}).get("reason")}
        for path, m in group:
            tests = m.setdefault("tests", {})
            if path in ebs:
                if tests.pop(EB_HOST, None) is None:
                    continue
            else:
                tests[EB_HOST] = eb_host_record([b for q, b in ebs.items() if q != path],
                                                m.get("candidate"))
            m["summary"] = summarise(tests)
            if EB_HOST in tests and EB_HOST not in (m.get("tests_run") or []):
                m.setdefault("tests_run", []).append(EB_HOST)
            path.write_text(json.dumps(redact(m), indent=2, allow_nan=False, default=str))
            m["path"] = str(path)
            changed.append(m)
    return changed


def summary_row(merged: dict) -> dict:
    """One flat row per candidate, for the cross-target summary table."""
    t, c = merged.get("target", {}), merged.get("candidate", {})
    row = {"tic": t.get("tic"), "name": t.get("name"),
           "candidate_index": c.get("index") or 0,
           "period": c.get("period"), "t0_btjd": c.get("t0"),
           "duration_h": c.get("duration"), "depth_ppm": c.get("depth"),
           "n_known_signals": len(c.get("known") or [])}

    fit = (merged.get("tests", {}).get("fit") or {}).get("metrics") or {}
    for key in ("period", "t0_btjd", "depth_ppm", "duration_h", "b", "rp_rs",
                "rp_earth", "gp_sigma_over_depth"):
        if fit.get(key) is not None:
            row[f"fit_{key}"] = fit[key]

    for name, rec in (merged.get("tests") or {}).items():
        row[f"{name}_status"] = rec.get("status")
        row[f"{name}_reason"] = rec.get("reason")

    s = merged.get("summary", {})
    row["disposition"] = s.get("disposition")
    row["t14_retry_h"] = (merged.get("t14_retry") or {}).get("seed_t14_h")
    row["injected"] = bool(merged.get("injected"))
    row["n_fail"] = s.get("counts", {}).get(Status.FAIL, 0)
    row["n_flag"] = s.get("counts", {}).get(Status.FLAG, 0)
    row["n_inconclusive"] = s.get("counts", {}).get(Status.INCONCLUSIVE, 0)
    row["n_error"] = s.get("counts", {}).get(Status.ERROR, 0)
    row["objections"] = "; ".join(
        f"{o['test']}:{o['status']}" for o in s.get("objections", []))
    # the vetting metrics, one column each, so a run is one table to sort and cut
    for key, val in ((merged.get("vetting_metrics") or {}).get("metrics") or {}).items():
        if not isinstance(val, (dict, list)):
            row[f"m_{key}"] = val
    return row


def _print_line(name, record) -> None:
    status = record.get("status", "?")
    reason = (record.get("reason") or "")[:96]
    print(f"    {name:<12s} {status:<13s} {reason}")


def _slug(target: dict) -> str:
    if target.get("tic"):
        return f"TIC{int(target['tic'])}"
    if target.get("gaia"):
        return f"GDR3{int(target['gaia'])}"
    name = target.get("name") or "target"
    return "".join(ch if ch.isalnum() else "_" for ch in name)
