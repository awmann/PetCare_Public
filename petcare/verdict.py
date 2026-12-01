"""Which test's answer stands when two tests measure the same thing.

PetCare computes no overall score, and nothing here adds one.  This module
holds the one place where a test's status is superseded by another's: the
per-epoch audit (``pc_epochaudit``) fits each transit together with the star's
variability, which is the better measurement of what ``pc_depths``,
``pc_shapetime`` and ``pc_oddeven`` measure on a masked-GP detrend.  So:

* audit PASS: a FAIL from any of those three counts as a FLAG;
* audit FAIL: it is a FAIL in its own right (nothing here is needed);
* audit odd/even consistent (whatever its overall verdict): a FAIL from
  ``pc_oddeven`` counts as a FLAG.

The per-test records are never edited.  ``effective_statuses`` returns the
statuses to count, and the list of what was overruled and why, and the driver
writes both into the merged summary.

``disposition`` is the one-word outcome that follows from those statuses.  It
is not a score: REFUTED means a test failed, NO TRANSIT RECOVERED means no test
failed but neither the fit nor the phase curve found a dip to vet (so a pass
from the other tests means nothing), SURVIVING is everything else.

``eb_host`` is the one rule that looks across a star's candidates: when one
signal on a star is an eclipsing binary by its secondary
eclipse, every other signal on that star fails.  The alternatives are a blend
of the same binary or a circumbinary planet, and neither is what a transit
search for planets around single young stars is after.
"""

from __future__ import annotations

from .result import Status

#: Tests whose FAIL a passing per-epoch audit turns into a FLAG.
EPOCH_AUDIT_OVERRULES = frozenset({"depths", "shapetime", "odd_even"})


def effective_statuses(records: dict) -> tuple:
    """``({test: status}, [overruled])`` for a ``{test: record}`` mapping."""
    status = {name: rec.get("status", Status.ERROR) for name, rec in records.items()}
    overruled = []
    audit = records.get("epoch_audit") or {}
    metrics = audit.get("metrics") or {}

    def demote(name, why):
        if status.get(name) == Status.FAIL:
            status[name] = Status.FLAG
            overruled.append({"test": name, "from": Status.FAIL, "to": Status.FLAG,
                              "by": "epoch_audit", "why": why})

    if audit.get("status") == Status.PASS:
        for name in sorted(EPOCH_AUDIT_OVERRULES):
            demote(name, "the transits agree when each is fitted together with the star")
    if audit.get("status") in (Status.PASS, Status.FAIL) and metrics.get("oddeven_consistent"):
        demote("odd_even", "odd and even transits agree when fitted together with the star")
    return status, overruled


#: The three outcomes ``disposition`` can give.
SURVIVING, REFUTED, NO_TRANSIT = "SURVIVING", "REFUTED", "NO TRANSIT RECOVERED"


def has_transit(records: dict, status: dict | None = None) -> bool:
    """Did anything recover a transit worth vetting?

    The fit (PASS or FLAG), or the phase-curve test finding a sharp dip.  Either
    is enough: the fit's self-checks can fail on a shallow signal that the phase
    curve still measures at many sigma.
    """
    if status is None:
        status, _ = effective_statuses(records)
    if status.get("fit") in (Status.PASS, Status.FLAG):
        return True
    pc = records.get("phasecurve") or {}
    return bool((pc.get("metrics") or {}).get("sharp_in"))


def disposition(records: dict, status: dict | None = None) -> str:
    """REFUTED, NO TRANSIT RECOVERED or SURVIVING for a ``{test: record}`` mapping.

    ``status`` lets a caller that re-grades older records pass its own effective statuses.
    """
    if status is None:
        status, _ = effective_statuses(records)
    if any(v == Status.FAIL for v in status.values()):
        return REFUTED
    if not has_transit(records, status):
        return NO_TRANSIT
    return SURVIVING


# --------------------------------------------------------------------------
# one star, several signals

#: Name and version of the star-level record written by the driver.
EB_HOST, EB_HOST_VERSION = "eb_host", "0.4.0"


def is_eclipsing_binary(records: dict, status: dict | None = None) -> bool:
    """Is this signal an eclipsing binary by its own secondary eclipse?

    ``pc_secondary`` must FAIL it, its primary must have been recovered, and
    nothing else may fail it.  The last condition matters most: on the survey,
    96% of the signals with a secondary FAIL also failed the shape, joint-GP or
    systematics tests, i.e. they were not real dips, and a "secondary" at the
    ephemeris of a signal that is not there says nothing about the star.
    ``eb_host`` itself is ignored, so two binaries on one star do
    not clear each other.
    """
    if status is None:
        status, _ = effective_statuses(records)
    fails = {k for k, v in status.items() if v == Status.FAIL and k != EB_HOST}
    return fails == {"secondary"} and has_transit(records, status)


def eb_host_record(binaries: list, candidate: dict | None = None) -> dict:
    """The ``eb_host`` record for one candidate, given the *other* signals on
    its star that are eclipsing binaries (``[{"label", "period", "t0", "reason"}]``).

    FAIL when there is one, PASS when the star's other signals were looked at
    and none is (on our survey it would have refuted no candidate
    judged planet-like by eye and no known planet).  With the candidate's own
    ``period`` and ``t0`` the record also says how its period and transit times
    relate to the first binary's: an integer period ratio with transits on the
    binary's primary (cycle phase near 0) or secondary (near 0.5) is the binary
    seen again.  A candidate that is itself the binary gets no record.
    """
    if not binaries:
        return {"test": EB_HOST, "version": EB_HOST_VERSION, "status": Status.PASS,
                "reason": "no other signal on this star is an eclipsing binary by its secondary eclipse",
                "metrics": {"n_eclipsing_binaries_on_star": 0, "binaries": []}}
    b = binaries[0]
    per = b.get("period")
    what = f"the {float(per):.5f} d signal" if per else f"signal {b.get('label')}"
    more = f" (and {len(binaries) - 1} more)" if len(binaries) > 1 else ""
    metrics = {"n_eclipsing_binaries_on_star": len(binaries),
               "binaries": [{"label": x.get("label"), "period": x.get("period"),
                             "secondary_reason": x.get("reason")} for x in binaries]}
    extra = ""
    try:
        P, Pb = float((candidate or {}).get("period")), float(per)
        ratio = max(P, Pb) / min(P, Pb)
        metrics["period_ratio_to_binary"] = ratio
        metrics["period_ratio_offset_from_integer"] = abs(ratio - round(ratio))
        extra = f"; period ratio {ratio:.3f}"
        t0, tb = float(candidate.get("t0")), float(b.get("t0"))
        ph = ((t0 - tb) / Pb) % 1.0
        metrics["t0_phase_in_binary_cycle"] = ph
        extra += f", transit at phase {ph:.2f} of the binary's cycle"
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    return {"test": EB_HOST, "version": EB_HOST_VERSION, "status": Status.FAIL,
            "reason": (f"{what} on this star{more} is an eclipsing binary by its secondary eclipse{extra}. "
                       f"Every other signal on such a star fails: a blend of the same binary or a "
                       f"circumbinary planet, and neither is a target of this search"),
            "metrics": metrics}
