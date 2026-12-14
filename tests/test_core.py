"""Unit tests for the parts that are easy to get quietly wrong.

These are not tests of whether a candidate is a planet -- that is what the
calibration run is for.  They cover the bookkeeping underneath, where a
mistake produces a plausible number rather than an error: epoch numbering,
transit-overlap matching, the density inversion, the noise estimators, and
the schema's promise not to overwrite a human's disposition.

Every test here corresponds to something that actually went wrong, either in
this package during development or in the pipelines that preceded it.

    pytest tests/
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from petcare import ephem, noise
from petcare.result import Candidate, Human, KnownSignal, Result, Status, Target
from petcare.stellar import (Star, a_over_rs, duration_range, duration_t14,
                             implied_b, quadratic_ld, reconcile_density, rho_circ)


# --------------------------------------------------------------------------
# epoch numbering


def test_epoch_number_rounds_not_floors():
    """A transit centred on a cycle boundary must be one epoch, not two.

    With floor((t - t0)/P) the cadences just before mid-transit land in one
    epoch and those just after land in the next, so a per-epoch depth test
    sees two half-covered events and reports an inconsistency that is not
    there.
    """
    period, t0 = 5.0, 100.0
    t = np.array([104.9, 104.95, 105.0, 105.05, 105.1])
    assert np.all(ephem.epoch_number(t, period, t0) == 1)
    # the failure mode, for contrast
    assert len(np.unique(np.floor((t - t0) / period).astype(int))) == 2


def test_phase_is_signed_and_centred():
    period, t0 = 3.0, 10.0
    assert ephem.phase(10.0, period, t0) == pytest.approx(0.0)
    assert ephem.phase(11.4, period, t0) == pytest.approx(1.4)
    assert ephem.phase(8.6, period, t0) == pytest.approx(-1.4)
    # wraps rather than growing without bound
    assert abs(ephem.phase(1000.3, period, t0)) <= period / 2


# --------------------------------------------------------------------------
# matching known signals: overlap, never period proximity


def test_match_known_recognises_a_half_period_harmonic():
    """A candidate at P/2 of a known planet is the same object.

    This is the failure that lost 23% of the known planets in the 2026
    search: the search proposed P/2, a period-proximity test did not
    recognise it as the known planet, the known planet was masked at its own
    period anyway, and the candidate was subtracted from its own light curve.
    """
    known = [KnownSignal(label="b", period=8.0, t0_btjd=100.0, duration_h=3.0)]
    m = ephem.match_known(4.0, 100.0, 3.0, known, 90.0, 200.0)
    assert m is not None
    assert m["label"] == "b"
    assert "1/2" in m["relation"]


def test_match_known_recognises_double_period():
    known = [KnownSignal(label="b", period=4.0, t0_btjd=100.0, duration_h=3.0)]
    m = ephem.match_known(8.0, 100.0, 3.0, known, 90.0, 200.0)
    assert m is not None and m["label"] == "b"


def test_match_known_rejects_an_unrelated_period():
    known = [KnownSignal(label="b", period=8.0, t0_btjd=100.0, duration_h=3.0)]
    assert ephem.match_known(7.3, 103.7, 3.0, known, 90.0, 200.0) is None


def test_match_known_rejects_the_same_period_at_the_wrong_epoch():
    """Same period, antiphase: not the same object."""
    known = [KnownSignal(label="b", period=8.0, t0_btjd=100.0, duration_h=3.0)]
    assert ephem.match_known(8.0, 104.0, 3.0, known, 90.0, 200.0) is None


def test_mask_known_is_wider_than_the_transit():
    """The default mask is 2x T14, not 1x.

    Masking exactly one duration leaves the detrending filter's ringing just
    outside the mask, and that ringing was itself detected as three separate
    5-6 sigma candidates.
    """
    t = np.linspace(99.0, 101.0, 2001)
    known = [KnownSignal(label="b", period=100.0, t0_btjd=100.0, duration_h=2.4)]
    m = ephem.mask_known_transits(t, known)
    covered = t[m].max() - t[m].min()
    assert covered == pytest.approx(2 * 2.4 / 24.0, rel=0.05)


# --------------------------------------------------------------------------
# coverage


class _FakeLC:
    """The minimum interface epoch_coverage needs."""

    def __init__(self, t, cadence_s, sectors):
        self.t = t
        self.cadence_s = np.full(t.size, cadence_s, float)
        self.sector_id = np.full(t.size, sectors[0][0], int)
        self.sectors = [type("S", (), {"sector": s, "t_start": a, "t_stop": b})()
                        for s, a, b in sectors]
        self.exp_time_days = cadence_s / 86400.0


def test_coverage_uses_per_point_cadence():
    """A 120 s sector must not be scored against a 20 s global median.

    HIP 67522 has both; using the global median discarded two of its five
    sectors as 17%-covered.
    """
    cad = 120.0
    t = np.arange(0.0, 10.0, cad / 86400.0)
    lc = _FakeLC(t, cad, [(11, t.min(), t.max())])
    cov = ephem.epoch_coverage(lc, period=5.0, t0=2.5, duration_days=0.2)
    usable = [c for c in cov if c.usable]
    assert usable, "a fully sampled transit must be usable"
    assert usable[0].coverage == pytest.approx(1.0, abs=0.05)


def test_coverage_marks_a_partial_transit():
    cad = 120.0
    t = np.arange(0.0, 10.0, cad / 86400.0)
    # remove the second half of the transit at t = 2.5
    t = t[(t < 2.5) | (t > 2.62)]
    lc = _FakeLC(t, cad, [(11, t.min(), t.max())])
    cov = ephem.epoch_coverage(lc, period=5.0, t0=2.5, duration_days=0.2)
    c = next(c for c in cov if c.epoch == 0)
    assert c.coverage < 0.75
    assert not c.egress_covered


# --------------------------------------------------------------------------
# stellar geometry


def test_duration_inverts_consistently():
    """duration_t14 and implied_b must be inverses of one another."""
    period, rho, k = 8.0, 1.5, 0.05
    a = a_over_rs(period, rho)
    for b_true in (0.0, 0.3, 0.6, 0.85):
        t14 = duration_t14(period, a, k, b=b_true)
        b_back = implied_b(period, rho, t14, k)
        assert b_back == pytest.approx(b_true, abs=1e-3)


def test_implied_b_is_none_when_the_transit_is_too_long():
    """A transit longer than a central crossing has no b that explains it."""
    period, rho, k = 8.0, 1.5, 0.05
    _, t_max = duration_range(period, rho, k)
    assert implied_b(period, rho, t_max * 1.5, k) is None


def test_reconcile_density_is_symmetric_in_the_right_way():
    """Required eccentricity depends only on |log ratio|, not its sign."""
    up = reconcile_density(1.0, 2.0)
    down = reconcile_density(2.0, 1.0)
    assert up["ecc_required"] == pytest.approx(down["ecc_required"], rel=1e-6)
    # a larger star lengthens the transit, so a transit that is too long
    # asks for a larger radius
    assert reconcile_density(1.0, 0.5)["radius_error_required"] > 0


def test_rho_circ_round_trips_a_over_rs():
    for period in (1.0, 8.0, 40.0):
        for rho in (0.3, 1.4, 5.0):
            assert rho_circ(period, a_over_rs(period, rho)) == pytest.approx(rho)


def test_density_prefers_mass_and_radius_over_a_catalogue_column():
    """Two derivations of one quantity must not be mixed.

    The TIC's rho is itself derived from M and R; carrying both invites the
    kind of disagreement that had two depth estimators differing by a median
    factor of 0.68 on this project.
    """
    s = Star(mass=1.0, radius=1.0, rho=99.0)
    rho, _ = s.density()
    assert rho == pytest.approx(1.408, rel=1e-3)


def test_density_falls_back_to_the_catalogue_when_it_has_to():
    s = Star(rho=2.5)
    assert s.density()[0] == pytest.approx(2.5)


def test_limb_darkening_has_a_labelled_default():
    u1, u2, src = quadratic_ld(None)
    assert 0 < u1 < 1 and 0 < u2 < 1
    assert "default" in src
    _, _, src2 = quadratic_ld(5500.0)
    assert "Claret" in src2


# --------------------------------------------------------------------------
# noise


def test_point_to_point_ignores_smooth_variability():
    """Differencing must remove a trend, not measure it.

    This is why the estimator is MAD(diff)/sqrt(2) and not the standard
    deviation: on a star with 3% spot modulation the standard deviation is
    the star, not the noise.
    """
    rng = np.random.default_rng(0)
    t = np.linspace(0, 10, 5000)
    white = 300e-6
    f = 1.0 + 0.03 * np.sin(2 * np.pi * t / 1.4) + rng.normal(0, white, t.size)
    measured = noise.point_to_point_ppm(f)
    assert measured == pytest.approx(white * 1e6, rel=0.15)


def test_red_noise_factor_is_one_for_white_noise():
    rng = np.random.default_rng(1)
    t = np.linspace(0, 20, 20000)
    f = 1.0 + rng.normal(0, 500e-6, t.size)
    rn = noise.red_noise_factor(t, f, bin_days=0.2)
    assert rn["red_noise_factor"] == pytest.approx(1.0, abs=0.25)


def test_red_noise_factor_exceeds_one_for_correlated_noise():
    rng = np.random.default_rng(2)
    t = np.linspace(0, 20, 20000)
    slow = np.cumsum(rng.normal(0, 3e-5, t.size))
    f = 1.0 + slow + rng.normal(0, 200e-6, t.size)
    rn = noise.red_noise_factor(t, f, bin_days=0.2)
    assert rn["red_noise_factor"] > 1.5


def test_depth_uncertainty_includes_the_baseline_term():
    """The out-of-transit term is routinely dropped and matters."""
    a = noise.depth_uncertainty_ppm(100, 100, 1000.0)
    b = noise.depth_uncertainty_ppm(100, 10_000_000, 1000.0)
    assert a > b * 1.3


# --------------------------------------------------------------------------
# the result schema


def _result(**kw):
    r = Result(test="demo", version="0.1.0",
               target=Target(tic=12345), candidate=Candidate(period=3.0, index=0))
    for k, v in kw.items():
        setattr(r, k, v)
    return r


def test_result_json_has_no_nan(tmp_path):
    """NaN is not valid JSON and breaks every non-Python reader."""
    r = _result()
    r.metrics = {"a": float("nan"), "b": [1.0, float("inf")], "c": {"d": np.nan}}
    r.passed("fine")
    path = r.write(tmp_path)
    payload = json.loads(path.read_text())    # would raise on a bare NaN
    assert payload["metrics"]["a"] is None
    assert payload["metrics"]["b"][1] is None
    assert payload["metrics"]["c"]["d"] is None


def test_rerun_preserves_a_human_disposition(tmp_path):
    """Most of the value in the last vetting round was the written notes."""
    first = _result()
    first.human = Human(disposition="probable planet", note="looks clean",
                        by="reviewer", date="2026-09-21")
    first.passed("ok")
    first.write(tmp_path)

    second = _result()
    second.flag("something changed")
    path = second.write(tmp_path)

    payload = json.loads(path.read_text())
    assert payload["human"]["disposition"] == "probable planet"
    assert payload["human"]["by"] == "reviewer"
    assert payload["status"] == "FLAG"
    assert payload["previous"]["status"] == "PASS"


def test_error_records_the_traceback():
    r = _result()
    try:
        raise ValueError("deliberate")
    except ValueError as exc:
        r.error(exc)
    assert r.status == Status.ERROR
    assert "deliberate" in r.reason
    assert "ValueError" in (r.traceback or "")


def test_dilution_is_recorded_not_applied():
    r = _result()
    r.set_dilution(factor=0.8, source="tessquicklook", applied=False)
    d = r.to_dict()["dilution"]
    assert d["factor"] == 0.8
    assert d["applied"] is False
    assert d["source"] == "tessquicklook"


def test_filename_separates_candidates_on_one_star():
    a = Result(test="fit", version="0", target=Target(tic=1),
               candidate=Candidate(index=0))
    b = Result(test="fit", version="0", target=Target(tic=1),
               candidate=Candidate(index=1))
    assert a.filename() != b.filename()


def test_target_slug_is_filesystem_safe():
    assert Target(tic=166527623).slug == "TIC166527623"
    assert Target(gaia_dr3=123).slug == "GDR3123"
    assert "/" not in Target(name="HD 1/2").slug


# --------------------------------------------------------------------------
# follow-up archives


def test_required_depth_on_companion_inverts_the_flux_ratio():
    """An equal-brightness companion must eclipse twice as deep as observed.

    Both stars contribute half the blended light, so a 1% observed dip needs a
    2% eclipse on the companion.  Getting the ``1 + 1/ratio`` the wrong way up
    gives 0.5% and turns every companion into a viable blend.
    """
    from petcare.followup import required_depth_on_companion

    assert required_depth_on_companion(10_000.0, 0.0) == pytest.approx(0.02)

    # 5 magnitudes fainter contributes 1% of the light, so a 1% dip needs a
    # 101% eclipse: impossible, and the companion is excluded.
    deep = required_depth_on_companion(10_000.0, 5.0)
    assert deep > 1.0
    assert deep == pytest.approx(0.01 * (1.0 + 10.0 ** 2.0), rel=1e-6)

    assert required_depth_on_companion(1000.0, None) is None


def test_required_depth_rises_with_companion_faintness():
    """Monotonic in dmag: a fainter companion always needs a deeper eclipse."""
    from petcare.followup import required_depth_on_companion

    depths = [required_depth_on_companion(2000.0, d) for d in (0.0, 1.0, 3.0, 6.0)]
    assert depths == sorted(depths)


def test_iso_to_btjd_matches_a_known_epoch():
    """BTJD 0 is BJD 2457000, which is 2014-12-08 12:00 UTC.

    An hour of error here would put an archival frame in the wrong transit
    window, so the zero point is pinned to a date rather than trusted.
    """
    from petcare.followup import iso_to_btjd

    assert iso_to_btjd("2014-12-08T12:00:00Z") == pytest.approx(0.0, abs=1e-6)
    # ...and a day later is BTJD 1.
    assert iso_to_btjd("2014-12-09T12:00:00Z") == pytest.approx(1.0, abs=1e-6)
    assert iso_to_btjd(None) is None
    assert iso_to_btjd("not a date") is None


def test_iso_to_btjd_accepts_the_formats_both_archives_emit():
    """LCO sends ISO with a Z, ExoFOP sends a space-separated stamp."""
    from petcare.followup import iso_to_btjd

    a = iso_to_btjd("2023-02-05T09:30:00Z")
    b = iso_to_btjd("2023-02-05 09:30:00")
    assert a is not None and b is not None
    assert a == pytest.approx(b, abs=1e-9)


# --------------------------------------------------------------------------
# archival frames: an observation of the target, or an image containing it?


def test_looks_targeted_rejects_serendipitous_field_coverage():
    """A cone search matches footprints, not pointings.

    One star came back with 100 public frames over 10 nights "inside a
    predicted transit".  Every one was pointed at a pulsar or a transient
    elsewhere in the field, six frames a night, with our star sitting 5.4
    arcmin off the field centre as an ordinary field object.  Reporting that as
    archival follow-up sent somebody looking for data that does not exist.

    Cadence is the discriminator: a transit series is tens to hundreds of
    frames in a night, serendipitous coverage is one to six.
    """
    from petcare.scripts.pc_followup import _looks_targeted

    def night(n, prop="PROP2021A-001"):
        return {"2021-04-25": [{"obstype": "EXPOSE", "proposal": prop}
                               for _ in range(n)]}

    rec = {"date": "2021-04-25T23:11:01Z", "obstype": "EXPOSE",
           "proposal": "PROP2021A-001", "offset_arcmin": 5.38}
    assert _looks_targeted(rec, night(6)) is False      # the real case
    assert _looks_targeted(rec, night(100)) is True     # same field, real series


def test_looks_targeted_keeps_real_tfop_observations_off_centre():
    """The pointing tolerance must not be tight.

    LCO's own TFOP transit observations routinely place the target 3-6 arcmin
    off the field centre.  An earlier 2 arcmin cut rejected TOI-837 (4.96') and
    TOI-22 (4.79'), both of which ExoFOP records as observed -- while a
    wide-field mosaic of an extended object leaves our star 11-37 arcmin out
    and must still be rejected.
    """
    from petcare.scripts.pc_followup import _looks_targeted

    dense = {"2023-02-05": [{"obstype": "EXPOSE", "proposal": "KEY2020B-005"}
                            for _ in range(100)]}
    base = {"date": "2023-02-05T09:00:00Z", "obstype": "EXPOSE",
            "proposal": "KEY2020B-005"}
    assert _looks_targeted(dict(base, offset_arcmin=4.96), dense) is True   # TOI-837
    assert _looks_targeted(dict(base, offset_arcmin=4.79), dense) is True   # TOI-22
    assert _looks_targeted(dict(base, offset_arcmin=15.03), dense) is False  # mosaic
    assert _looks_targeted(dict(base, offset_arcmin=36.27), dense) is False  # mosaic


def test_pointing_offset_unwraps_ra_near_zero():
    """The archive wraps footprint longitudes to [-180, 180].

    A field at RA 244 deg comes back as -116, so the polygon must be un-wrapped
    against the target's own RA or the offset lands half a sky away.
    """
    from petcare.scripts.pc_followup import _pointing_offset

    wrapped = {"coordinates": [[[-115.6, -50.39], [-115.6, -50.39],
                                [-115.6, -50.39], [-115.6, -50.39]]]}
    off = _pointing_offset(wrapped, 244.40, -50.39)
    assert off is not None
    assert off < 1.0          # 244.4 and -115.6 are the same place
    assert _pointing_offset(None, 244.40, -50.39) is None


# --------------------------------------------------------------------------
# pc_phasecurve: a transit, or the star's own modulation at that period?


def _synthetic(period=1.4, prot=0.35, amp=0.01, depth=0.0, dur=0.05,
               days=60.0, cad=600.0, noise=3e-4, seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(0, days, cad / 86400.0)
    f = 1 + amp * np.sin(2 * np.pi * t / prot) + rng.normal(0, noise, t.size)
    ph = ((t / period) + 0.5) % 1.0 - 0.5
    f -= depth * (np.abs(ph * period) < dur / 2)
    return t, f


def test_phasecurve_explains_a_rotation_trough_at_a_harmonic():
    """At P = 4 Prot the rotation folds coherently, and its trough at phase 0
    looks like a deep dip against the median.  A smooth Fourier model fitted
    outside the window follows the trough down, leaving nothing.  In the case
    that prompted this, every other test passed the candidate."""
    from petcare.scripts.pc_phasecurve import _measure

    prot, period, dur = 0.35, 1.4, 0.05
    t, f = _synthetic(period=period, prot=prot, amp=0.01, depth=0.0, dur=dur)
    # put a rotation trough at phase 0
    t0 = prot * 0.75
    m = _measure(t, f, period, t0, dur, order=int(period / (3 * dur)))
    assert m["raw_dip"] > 5 * m["sigma"]                 # it looks like a dip
    assert m["explained"] is not None and m["explained"] > 0.8
    assert abs(m["resid_dip"]) < 3 * m["sigma"]          # ...and it is not one


def test_phasecurve_keeps_a_sharp_transit_on_top_of_rotation():
    """The same star with a real transit at the same phase: the model still
    follows the trough, but cannot represent a feature as short as the
    transit, so the transit survives at close to its injected depth."""
    from petcare.scripts.pc_phasecurve import _measure

    prot, period, dur, depth = 0.35, 1.4, 0.05, 0.004
    t, f = _synthetic(period=period, prot=prot, amp=0.01, depth=depth, dur=dur)
    t0 = 0.0
    m = _measure(t, f, period, t0, dur, order=int(period / (3 * dur)))
    assert m["resid_dip"] > 5 * m["sigma"]
    assert 0.6 * depth < m["resid_dip"] < 1.4 * depth


def test_phasecurve_flat_star_transit_is_entirely_sharp():
    from petcare.scripts.pc_phasecurve import _measure

    period, dur, depth = 3.7, 0.1, 0.002
    t, f = _synthetic(period=period, prot=1.0, amp=0.0, depth=depth, dur=dur)
    m = _measure(t, f, period, 0.0, dur, order=int(period / (3 * dur)))
    assert m["explained"] is not None and abs(m["explained"]) < 0.3
    assert 0.7 * depth < m["resid_dip"] < 1.3 * depth


def test_siblings_catch_a_dip_that_repeats_at_a_rotation_harmonic():
    """A candidate at P = 6.0004 x Prot.  The raw light curve repeats every
    P/6, so the "transit" at phase 0 is one of six identical rotation minima.
    A transit happens once per orbit; this happens six times."""
    from petcare.scripts.pc_phasecurve import _siblings

    prot, n, dur = 0.70, 6, 0.12
    period = n * prot
    t = np.arange(0, 120, 300 / 86400.0)
    rng = np.random.default_rng(4)
    f = 1 + 0.03 * np.cos(2 * np.pi * t / prot) + rng.normal(0, 1e-3, t.size)
    s = _siblings(t, f, period, t0=prot / 2, dur=dur)
    assert s is not None and s["n"] in (2, 3, 6)
    assert s["significance"] > 5
    assert abs(s["sibling_dip"] / s["dip0"] - 1) < 0.2      # it repeats


def test_siblings_leave_a_transit_off_any_harmonic_alone():
    """A transit at a period unrelated to the rotation: siblings land on random
    rotation phases and average to nothing, whatever n is tried."""
    from petcare.scripts.pc_phasecurve import _siblings

    prot, period, dur, depth = 0.70, 3.913, 0.12, 0.004
    t = np.arange(0, 120, 300 / 86400.0)
    rng = np.random.default_rng(5)
    f = 1 + 0.01 * np.cos(2 * np.pi * t / prot) + rng.normal(0, 1e-3, t.size)
    ph = ((t / period) + 0.5) % 1.0 - 0.5
    f -= depth * (np.abs(ph * period) < dur / 2)
    s = _siblings(t, f, period, t0=0.0, dur=dur)
    assert s is None or s["significance"] < 5 or s["sibling_dip"] < 0.5 * s["dip0"]


def test_shapetime_extra_scatter_is_zero_when_values_agree():
    """The headline statistic: the fractional scatter that has to be added,
    beyond errors and floor, for the groups to agree."""
    from petcare.scripts.pc_shapetime import _extra

    assert _extra([1.0, 1.02, 0.98], [0.05, 0.05, 0.05], 0.10) == 0.0
    big = _extra([0.5, 1.0, 1.5], [0.02, 0.02, 0.02], 0.10)
    assert 0.3 < big < 0.6


def test_gaia_id_survives_catalogue_lookup():
    from petcare.stellar import _int, _pick_id
    assert _int(6387058411482257536) == 6387058411482257536
    assert _int("6387058411482257536") == 6387058411482257536
    assert _pick_id({"gaia_dr3_source_id": 6387058411482257536}, "gaia_dr3") == 6387058411482257536


def test_negated_off_target_note_is_not_adverse():
    from petcare.scripts.pc_followup import _off_target_phrase as f
    assert f("no neb on any star") is None
    assert f("not off target; cleared") is None
    assert f("neb on tic 123") == "neb on"
    assert f("event is not on target") == "not on target"
    assert f("no ttv. neb on the 5 arcsec neighbour") == "neb on"


def test_candidate_table_edge_rows(tmp_path):
    """Float TIC columns, blank cells, period_d, --start: each used to crash or mis-mask."""
    from types import SimpleNamespace
    from petcare.scripts import petcare as pc
    tab = tmp_path / "c.csv"
    tab.write_text("tic,period_d,t0,duration_h,depth_ppm,name\n"
                   "100.0,2.0,1500.0,2.0,1000,\n"
                   "100.0,3.0,1501.0,2.0,1000,b\n"
                   "200.5,4.0,1502.0,2.0,1000,c\n")
    args = SimpleNamespace(candidates=str(tab), start=1, limit=None)
    jobs = pc._jobs(args)
    assert jobs[0][0]["tic"] == 100 and jobs[0][1]["index"] == 1
    assert [k.split(":")[1] for k in jobs[0][1]["known"]] == ["2.0"]
    assert jobs[1][1]["known"] == []


def test_comma_csv_columns_by_name(tmp_path):
    from petcare.io import _read_plain_csv
    p = tmp_path / "lc.csv"
    p.write_text("time,quality,flux,flux_err\n" + "".join(f"{1500 + i * .1},0,1.0,0.001\n" for i in range(5)))
    out = _read_plain_csv(str(p), "flux")
    assert np.allclose(out[0]["f"], 1.0)


def test_followup_note_is_only_a_flag():
    src = Path(__file__).parent.parent / "petcare" / "scripts" / "pc_followup.py"
    assert "r.fail(" not in src.read_text()


def test_epoch_metrics_single_event_and_kfold():
    from petcare import metrics
    # four equal transits: no event dominates, dropping one costs sqrt(4/3) in S/N
    even = metrics.epoch_metrics([{"depth_ppm": 1000, "depth_err_ppm": 250}] * 4)
    assert abs(even["max_event_share"] - 0.25) < 1e-9
    assert abs(even["snr"] / even["kfold_snr_min"] - (4 / 3) ** 0.5) < 1e-9
    # one deep event among noise: it carries the signal, and removing it kills it
    one = metrics.epoch_metrics([{"depth_ppm": 3000, "depth_err_ppm": 250}]
                                + [{"depth_ppm": 0, "depth_err_ppm": 250}] * 3)
    assert one["max_event_share"] == 1.0
    assert one["kfold_snr_min"] == 0.0 and one["drop1_snr"] == 0.0
    assert metrics.epoch_metrics([]) == {"n_epochs": 0}


def test_vetter_epoch_metrics_flat_lines_and_flares():
    from petcare import metrics

    def rec(depths, flare=None):
        eps = [{"epoch": i, "depth_ppm": d, "depth_err_ppm": 100, "t_center": 1000.0 + 5 * i,
                "coverage": 1.0} for i, d in enumerate(depths)]
        return {"tests": {"depths": {"metrics": {"epochs": eps}},
                          "flares": {"metrics": {"per_epoch_flare_fraction": flare or {}}},
                          "rotation": {"metrics": {"prot_days": 5.0}}}}
    # six real transits at the fitted depth: every epoch votes for it, none is flat
    good = metrics.vetter_epoch_metrics(rec([1000] * 6), 1000)
    assert good["vote_frac"] == 1.0 and good["flat_frac"] == 0.0
    assert abs(good["top2_share"] - 2 / 6) < 1e-9
    # two deep "transits" and four flat lines: the vetters' commonest reject
    bad = metrics.vetter_epoch_metrics(rec([3000, 3000, 0, 0, 0, 0], {"0": 0.5}), 1000)
    assert bad["flat_frac"] == 4 / 6 and bad["vote_frac"] == 2 / 6
    assert bad["top2_share"] == 1.0 and bad["flare_signal_share"] == 0.5
    assert bad["n_clean"] == 5
    # transit times every 5 d on a 5 d rotator: always the same rotation phase
    assert abs(good["rot_phase_coherence"] - 1.0) < 1e-9
    assert metrics.vetter_epoch_metrics({"tests": {}}, 1000) == {}


def test_vetting_metrics_from_an_empty_record():
    from petcare import metrics
    out = metrics.collect({"tests": {}})
    assert out["version"] == metrics.VERSION
    assert out["metrics"]["depth_ppm"] is None and out["metrics"]["MS4"] is None


def test_jointgp_restrained_fit_recovers_a_transit_on_a_quiet_star():
    from petcare.fitting import GPSpec
    from petcare.scripts import pc_jointgp as jg
    rng = np.random.default_rng(3)
    t14 = 0.12
    tw = np.arange(-0.48, 0.48, 0.004)
    sw = np.clip((0.5 * t14 - np.abs(tw)) / (0.2 * t14), 0, 1)
    ew = np.full(tw.size, 5e-4)
    # a weak, slow Matern: the restrained fit should return the injected depth
    spec = GPSpec(kind="matern", names=("log_sigma", "log_rho"),
                  values=np.log([2e-4, 2.0]), success=True)
    yw = -2e-3 * sw + rng.normal(0, 5e-4, tw.size)
    d, sd, _ = jg._restrained(spec, tw, yw, ew, sw, tw, t14)
    assert abs(d - 2e-3) < 3 * sd and d / sd > 10
    # and no dip gives a depth consistent with zero
    d0, sd0, _ = jg._restrained(spec, tw, yw + 2e-3 * sw, ew, sw, tw, t14)
    assert abs(d0) < 3 * sd0


def test_crossmatch_per_transit_depth_ignores_rotation():
    from petcare.scripts import pc_crossmatch as xm
    rng = np.random.default_rng(5)
    P, t0, dur = 7.3, 1000.2, 0.15
    t = np.arange(1000.0, 1060.0, 0.01)
    # 2% rotation at 2.9 d dwarfs a 1000 ppm transit; a pooled fold would not survive it
    f = 1 + 0.02 * np.sin(2 * np.pi * t / 2.9) + rng.normal(0, 3e-4, t.size)
    x = ((t - t0 + 0.5 * P) % P) - 0.5 * P
    f[np.abs(x) < dur / 2] -= 1e-3
    m = xm._measure(t, f, P, t0, dur)
    assert abs(m["depth_ppm"] - 1000) < 3 * m["depth_err_ppm"] and m["depth_err_ppm"] < 300


def test_epoch_audit_pass_overrules_the_three_masked_gp_tests():
    from petcare.driver import summarise
    from petcare.verdict import effective_statuses
    rec = {"depths": {"status": "FAIL"}, "shapetime": {"status": "FAIL"},
           "odd_even": {"status": "FAIL"}, "interp": {"status": "FAIL"},
           "epoch_audit": {"status": "PASS", "metrics": {"oddeven_consistent": True}}}
    status, over = effective_statuses(rec)
    assert [status[k] for k in ("depths", "shapetime", "odd_even", "interp")] == \
        ["FLAG", "FLAG", "FLAG", "FAIL"]
    assert {o["test"] for o in over} == {"depths", "shapetime", "odd_even"}
    assert rec["depths"]["status"] == "FAIL"          # records are never edited
    s = summarise(rec)
    assert s["counts"]["FAIL"] == 1 and len(s["overruled"]) == 3


def test_epoch_audit_fail_overrules_only_a_consistent_odd_even():
    from petcare.verdict import effective_statuses
    rec = {"depths": {"status": "FAIL"}, "odd_even": {"status": "FAIL"},
           "epoch_audit": {"status": "FAIL", "metrics": {"oddeven_consistent": True}}}
    status, _ = effective_statuses(rec)
    assert status == {"depths": "FAIL", "odd_even": "FLAG", "epoch_audit": "FAIL"}
    rec["epoch_audit"] = {"status": "INCONCLUSIVE", "metrics": {}}
    assert effective_statuses(rec)[0]["odd_even"] == "FAIL"


def test_epoch_audit_verdict_thresholds():
    from petcare.scripts.pc_epochaudit import verdict
    ok = [{"depth": 0.010, "depth_err": 0.001}] * 4
    assert verdict(ok, 1.0)["pass"] and verdict(ok, None)["pass"]
    assert not verdict(ok, 3.5)["pass"]
    assert verdict(ok[:2], 1.0) is None
    wild = [{"depth": d, "depth_err": 0.001} for d in (0.002, 0.020, 0.004, 0.018)]
    assert not verdict(wild, 0.5)["pass"]


# --------------------------------------------------------------------------
# shape, gaps, multiples and the ranking order


def _synthetic_lc(period=5.0, t0=2.0, dur=0.12, depth=0.004, kind="transit", seed=3):
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, 27.0, 600.0 / 86400.0)
    f = 1.0 + 0.002 * np.sin(2 * np.pi * t / 3.3) + rng.normal(0, 4e-4, t.size)
    x = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    if kind == "transit":
        f -= depth * (np.abs(x) < dur / 2)
    elif kind == "flare":          # a dip with one sharp edge and an exponential recovery
        f -= depth * np.where(x >= -dur / 2, np.exp(-np.clip(x + dur / 2, 0, None) / 0.03), 0.0)
    return t, f


def test_transitlike_tells_a_box_from_a_flare_shaped_dip():
    from petcare.scripts import pc_transitlike as tl
    rho = 1.41 * (13.0 / 24.0 / 0.12) ** 3 * (5.0 / 365.25)      # central T14 = 0.12 d
    expo = np.full(3888, 600.0 / 86400.0)
    for kind, want in (("transit", True), ("flare", False)):
        t, f = _synthetic_lc(kind=kind)
        m = tl.shape_fit(t, f, expo, 5.0, 2.0, rho)
        m.pop("_plot")
        assert tl.judge(m)[0] is want, (kind, m)
    t, f = _synthetic_lc(depth=0.0)
    m = tl.shape_fit(t, f, expo, 5.0, 2.0, rho)
    m.pop("_plot")
    assert not tl.judge(m)[0]          # no dip is not transit-like


def test_transitlike_flare_margin_scales_with_the_dip():
    """0.3.0: the flare alternative must lose by 5 AND by 5% of the transit's lead over no dip."""
    from petcare.scripts import pc_transitlike as tl
    base = {"depth_ppm": 500.0, "dBIC_Gs": 0.0}
    assert tl.judge(dict(base, dBIC_0=100.0, dBIC_Fs=6.0))[0]          # 6 > max(5, 5)
    assert not tl.judge(dict(base, dBIC_0=400.0, dBIC_Fs=15.0))[0]     # 15 < 20 = 5% of 400
    assert not tl.judge(dict(base, dBIC_0=100.0, dBIC_Fs=4.0))[0]      # under the floor of 5


def test_transitlike_accepts_a_grazing_v_shaped_transit():
    from petcare.scripts import pc_transitlike as tl
    assert max(tl.IMPACT_GRID) > 1.0


def test_gap_rule_needs_data_on_both_sides():
    from types import SimpleNamespace
    from petcare.scripts import pc_gap
    t, f = _synthetic_lc()
    lc = SimpleNamespace(t=t, f=f, cadence_s=np.full(t.size, 600.0))
    status, m = pc_gap.judge(pc_gap.epochs(lc, 5.0, 2.0, 0.12))
    assert status == "PASS" and m["n_bracketed"] >= 4
    # keep only the egress side of every transit: nothing is bracketed
    x = ((t - 2.0 + 2.5) % 5.0) - 2.5
    keep = ~((x > -0.4) & (x < 0.0))
    lc = SimpleNamespace(t=t[keep], f=f[keep], cadence_s=np.full(keep.sum(), 600.0))
    status, m = pc_gap.judge(pc_gap.epochs(lc, 5.0, 2.0, 0.12))
    assert status == "FAIL" and m["n_bracketed"] == 0


def test_period_multiple_is_integer_and_at_least_two():
    from petcare.survey import period_multiple
    assert period_multiple(44.55461, [3.1, 0.92821]) == (48, 0.92821)
    assert period_multiple(10.0, [10.0]) is None            # the same period is not a multiple
    assert period_multiple(10.0, [4.0, None, "x", 0.0]) is None
    assert period_multiple(10.01, [5.0]) is None            # 0.1% off is outside the tolerance


def test_rank_score_adds_capped_terms_and_ignores_missing():
    from petcare import rank
    model = rank.fit({"a": np.r_[np.full(60, 5.0), np.full(10, 0.0)]},
                     {"a": np.linspace(0, 6, 1000)}, cap=1.5)
    hi, lo = rank.score({"a": 5.0}, model), rank.score({"a": 1.0}, model)
    assert hi > 0 > lo and abs(lo) <= 1.5 and abs(hi) <= 1.5
    assert rank.score({"a": None, "b": 3}, model) == 0.0
    assert rank.score({"a": float("nan")}, model) == 0.0
    shipped = rank.load_model()
    assert shipped["features"] and all(len(v["logodds"]) == len(v["edges"]) + 1
                                       for v in shipped["features"].values())


def test_b_at_zero_is_not_railed_but_rp_on_a_bound_is():
    # 0.3.3 and before called a central-crossing fit (b = 0) "at a bound" and
    # INCONCLUSIVE; b = 0 is a physical edge, not a limit the fit was denied.
    from petcare.fitting import GPSpec, _railed
    spec = GPSpec(kind="local polynomial", success=True)
    bounds = [(-0.1, 0.1), (-1e-3, 1e-3), (np.log(0.002), np.log(0.6)), (1.0, 5.0), (0.0, 1.6)]
    x = [0.0, 0.0, np.log(0.05), 3.0, 0.0]
    assert _railed(x, bounds, spec) == []
    x[2] = np.log(0.6)
    assert _railed(x, bounds, spec) == ["rp_rs"]


def test_structured_starts_cover_every_geometry_whatever_the_bounds():
    # 0.3.3: widening only the b bound moved 9 of 39 eye-vetted fits; the
    # structured starts must not depend on the random draw.
    from petcare.fitting import START_B, GRAZE_START_B, _transit_starts
    rng = np.random.default_rng(0)
    s = _transit_starts(10.0, 0.12, 0.05, 25.0, 2.0, 300.0, 1, rng)
    assert len(s) == 1 + len(START_B) + 1 + 1
    bs = [float(v[4]) for v in s[1:1 + len(START_B)]]
    assert bs == list(START_B)
    assert float(s[1 + len(START_B)][4]) == GRAZE_START_B
    # a duration-matched start: larger b, shorter chord, smaller a/R*
    a = [float(np.exp(v[3])) for v in s[1:1 + len(START_B)]]
    assert all(a[i] > a[i + 1] for i in range(len(a) - 1))


def test_railed_ephemeris_bound_is_widened_once():
    from petcare.fitting import _widen_if_railed
    from scipy.optimize import OptimizeResult
    fun = lambda th: (th[0] - 0.08) ** 2 + th[1] ** 2   # minimum beyond t0's +/-0.05 bound
    bounds = [(-0.05, 0.05), (-1e-3, 1e-3)]
    best = OptimizeResult(x=np.array([0.05, 0.0]), fun=fun([0.05, 0.0]))
    res, nb, note = _widen_if_railed(fun, best, bounds, dur_days=0.1, period=10.0, bad=1e9)
    assert note and "t0" in note
    assert nb[0] == (-0.1, 0.1)
    assert abs(res.x[0] - 0.08) < 1e-4


def test_required_depth_on_a_companion_does_not_count_dilution_twice():
    # DS Tuc B: flux ratio 0.4325 to A.  The light curve is already corrected for
    # it, so a 908 ppm depth on A needs 908 / 0.4325 = 2100 ppm on B, not 3007.
    from petcare.followup import required_depth_on_companion
    dmag = -2.5 * np.log10(0.4325)
    blend = required_depth_on_companion(908.0, dmag)
    corrected = required_depth_on_companion(908.0, dmag, in_dilution_correction=True)
    assert abs(blend * 1e6 - 908 * (1 + 1 / 0.4325)) < 1
    assert abs(corrected * 1e6 - 908 / 0.4325) < 1


def test_imaged_companion_is_matched_to_a_gaia_neighbour_by_separation():
    from petcare.scripts.pc_followup import _in_dilution_correction
    assert _in_dilution_correction(5.4, [5.38, 40.0])       # DS Tuc B, in Gaia
    assert not _in_dilution_correction(0.3, [5.38, 40.0])   # a speckle companion Gaia does not list
    assert not _in_dilution_correction(None, [5.38])


# ---- disposition and the duration retry  ----

def test_disposition_rules():
    from petcare import verdict
    ok = {"fit": {"status": "PASS"}, "interp": {"status": "PASS"}}
    assert verdict.disposition(ok) == "SURVIVING"
    assert verdict.disposition({**ok, "interp": {"status": "FAIL"}}) == "REFUTED"
    # no failure, but neither the fit nor the phase curve found a dip
    nofit = {"fit": {"status": "INCONCLUSIVE"}, "interp": {"status": "PASS"}}
    assert verdict.disposition(nofit) == "NO TRANSIT RECOVERED"
    sharp = {**nofit, "phasecurve": {"status": "PASS", "metrics": {"sharp_in": True}}}
    assert verdict.disposition(sharp) == "SURVIVING"
    # a FAIL the per-epoch audit overrules does not refute
    over = {"fit": {"status": "FLAG"}, "depths": {"status": "FAIL"}, "epoch_audit": {"status": "PASS"}}
    assert verdict.disposition(over) == "SURVIVING"
    from petcare import driver
    assert driver.summarise(over)["disposition"] == "SURVIVING"


def test_t14_retry_seed():
    from petcare import driver
    dur = {"status": "PASS", "metrics": {"duration_ratio_observed_over_central": 0.3, "duration_h": 1.5}}
    r = driver.t14_retry_seed({"fit": {"status": "INCONCLUSIVE"}, "duration": dur})
    assert r and abs(r["seed_t14_h"] - 0.8 * 1.5 / 0.3) < 1e-9
    assert driver.t14_retry_seed({"fit": {"status": "PASS"}, "duration": dur}) is None      # the fit converged
    long = {"status": "PASS", "metrics": {"duration_ratio_observed_over_central": 0.7, "duration_h": 3.5}}
    assert driver.t14_retry_seed({"fit": {"status": "INCONCLUSIVE"}, "duration": long}) is None
    assert driver.t14_retry_seed({"duration": dur}) is None                                  # no fit in this pass
    # second trigger: the fit converged far short of pc_transitlike's own duration
    tl = {"status": "PASS", "metrics": {"t14_h": 4.7, "t14_ratio": 1.0}}
    r = driver.t14_retry_seed({"fit": {"status": "FLAG"}, "duration": dur, "transitlike": tl})
    assert r and r["seed_t14_h"] == 4.7 and r["kind"]
    for bad in ({"status": "FAIL", "metrics": tl["metrics"]},                                # not transit-shaped
                {"status": "PASS", "metrics": {"t14_h": 4.7, "t14_ratio": 1.5}},             # on its upper bound
                {"status": "PASS", "metrics": {"t14_h": 2.0, "t14_ratio": 1.0}}):            # agrees with the fit
        assert driver.t14_retry_seed({"fit": {"status": "FLAG"}, "duration": dur, "transitlike": bad}) is None
    assert driver._fit_delta_logl({"fit": {"metrics": {"delta_logl_vs_no_transit": 5e11}}}) is None


def test_driver_reruns_pass_at_retry_duration(tmp_path, monkeypatch):
    from petcare import driver
    seen = []

    def fake(name, module, target, candidate, opts, uses_fit):
        seen.append((name, candidate.get("duration")))
        if name == "fit":
            return {"test": name, "status": "PASS" if candidate["duration"] > 2 else "INCONCLUSIVE"}
        if name == "duration":
            return {"test": name, "status": "PASS",
                    "metrics": {"duration_ratio_observed_over_central": candidate["duration"] / 5.0,
                                "duration_h": candidate["duration"]}}
        return {"test": name, "status": "PASS"}

    monkeypatch.setattr(driver, "_run_one", fake)
    monkeypatch.setattr(driver.vetting_metrics, "collect", lambda merged: {})
    tgt, cand = {"tic": 1}, {"period": 3.0, "t0": 1.0, "duration": 1.0}
    opts = driver.DriverOptions(out=str(tmp_path), only=("fit", "duration"), quiet=True)
    m = driver.run_candidate(tgt, cand, opts)
    assert [d for n, d in seen if n == "fit"] == [1.0, 4.0]          # 0.8 x central (5 h)
    assert m["tests"]["fit"]["status"] == "PASS" and abs(m["t14_retry"]["seed_t14_h"] - 4.0) < 1e-9
    # a later pass without the fit starts from the retry duration and keeps the note
    seen.clear()
    m2 = driver.run_candidate(tgt, cand, driver.DriverOptions(out=str(tmp_path), only=("depths",), quiet=True))
    assert seen == [("depths", 4.0)] and m2["t14_retry"]["seed_t14_h"] == m["t14_retry"]["seed_t14_h"]
    # switched off: one pass, the input duration
    seen.clear()
    driver.run_candidate(tgt, cand, driver.DriverOptions(out=str(tmp_path / "b"), only=("fit", "duration"),
                                                         quiet=True, t14_retry=False))
    assert [d for n, d in seen if n == "fit"] == [1.0]


# ---- credentials never reach a record ----

def test_redact_removes_credentials_from_error_text():
    from petcare.redact import redact, redact_text
    msg = ("ConnectionError: HTTPSConnectionPool(host='irsa.example.edu', port=443): Max retries exceeded with url: "
           "/account/signon/login.do?josso_cmd=login&josso_username=someone%40x.org&josso_password=hunter2 (Caused by X)")
    out = redact_text(msg)
    assert "hunter2" not in out and "someone" not in out and "irsa.example.edu" in out and "/account/signon/login.do" in out
    assert "s3cret" not in redact_text("GET https://u:s3cret@host/x failed") and "host/x" in redact_text("GET https://u:s3cret@host/x")
    assert "abc123" not in redact_text("password=abc123, retrying") and "abc123" not in redact_text('{"api_key": "abc123"}')
    assert redact_text("depth 1200 ppm, T14=3.2 h, P=4.5 d") == "depth 1200 ppm, T14=3.2 h, P=4.5 d"
    nested = redact({"reason": msg, "metrics": {"stderr_tail": [msg], "n": 3}, "status": "INCONCLUSIVE"})
    assert "hunter2" not in str(nested) and nested["metrics"]["n"] == 3 and nested["status"] == "INCONCLUSIVE"


def test_result_and_driver_redact(tmp_path):
    from petcare.result import Result, Target
    r = Result(test="crossmatch", version="0", target=Target(tic=1))
    r.inconclusive("failed on https://a.b/login?user=me&password=topsecret")
    r.metrics["stderr_tail"] = "url: /signon/login.do?josso_password=topsecret"
    assert "topsecret" not in str(r.to_dict())


# --------------------------------------------------------------------------
# star-level eclipsing-binary rule and gap proximity

def _rec(status, **metrics):
    return {"status": status, "reason": "r", "metrics": metrics}


def test_is_eclipsing_binary_needs_secondary_fail_and_a_primary():
    from petcare import verdict
    eb = {"fit": _rec("PASS"), "secondary": _rec("FAIL")}
    assert verdict.is_eclipsing_binary(eb)
    assert not verdict.is_eclipsing_binary({"fit": _rec("PASS"), "secondary": _rec("FLAG")})
    # a signal that another test also fails is not a credible binary
    assert not verdict.is_eclipsing_binary({"fit": _rec("PASS"), "secondary": _rec("FAIL"), "transitlike": _rec("FAIL")})
    # eb_host itself does not count, so two binaries on a star do not clear each other
    assert verdict.is_eclipsing_binary({"fit": _rec("PASS"), "secondary": _rec("FAIL"), "eb_host": _rec("FAIL")})
    # a "secondary" with no recovered primary condemns nothing
    assert not verdict.is_eclipsing_binary({"fit": _rec("FAIL"), "secondary": _rec("FAIL")})


def test_eb_host_record_fails_siblings_only_when_there_is_a_binary():
    from petcare import verdict
    r = verdict.eb_host_record([{"label": 1, "period": 2.5, "t0": 10.0, "reason": "deep secondary"}],
                               {"period": 5.0, "t0": 11.25})
    assert r["status"] == "FAIL" and "2.50000 d" in r["reason"]
    assert abs(r["metrics"]["period_ratio_to_binary"] - 2.0) < 1e-9
    assert abs(r["metrics"]["t0_phase_in_binary_cycle"] - 0.5) < 1e-9
    assert verdict.eb_host_record([])["status"] == "PASS"
    assert verdict.disposition({"fit": _rec("PASS"), "eb_host": r}) == verdict.REFUTED


def test_apply_eb_host_across_one_star(tmp_path):
    import json
    from petcare import driver
    def write(name, tic, idx, tests):
        p = tmp_path / name
        p.write_text(json.dumps({"target": {"tic": tic}, "candidate": {"index": idx, "period": 1.0 + idx},
                                 "tests": tests, "tests_run": list(tests)}))
        return str(p)
    planet = {"fit": _rec("PASS"), "secondary": _rec("PASS")}
    a = write("a.json", 1, 0, {"fit": _rec("PASS"), "secondary": _rec("FAIL")})   # the binary
    b = write("b.json", 1, 1, dict(planet))                                        # same star
    c = write("c.json", 2, 0, dict(planet))                                        # alone on its star
    d = write("d.json", 3, 0, dict(planet)); e = write("e.json", 3, 1, dict(planet))  # two, no binary
    changed = {m["path"] for m in driver.apply_eb_host([a, b, c, d, e])}
    assert changed == {b, d, e}
    get = lambda p: json.loads(open(p).read())
    assert get(b)["tests"]["eb_host"]["status"] == "FAIL" and get(b)["summary"]["disposition"] == "REFUTED"
    assert "eb_host" not in get(a)["tests"] and "eb_host" not in get(c)["tests"]
    assert get(d)["tests"]["eb_host"]["status"] == "PASS" and get(d)["summary"]["disposition"] == "SURVIVING"


def test_gap_distances_and_signal_share():
    import numpy as np
    from petcare.scripts import pc_instrument
    from petcare import metrics
    t = np.concatenate([np.arange(0, 10, 0.01), np.arange(12, 20, 0.01)])
    gaps = pc_instrument._find_gaps(t, 0.2)
    d = pc_instrument._gap_distances([5.0, 9.9, 11.0, 12.3, 19.95], gaps, t, 0.1)
    assert np.allclose(d, [49.9, 0.9, 0.0, 3.0, 0.4], atol=0.15)
    rec = {"tests": {"instrument": {"metrics": {"epochs": {"gap_distance_t14": {"0": 49.9, "1": 0.9, "2": 0.4}}}}}}
    out = metrics._gap_shares(rec, [0, 1, 2], np.array([1.0, 2.0, 1.0]), 4.0)
    assert abs(out["gap_signal_share"] - 0.75) < 1e-9
    assert metrics._gap_shares({"tests": {}}, [0], np.array([1.0]), 1.0) == {}


# --------------------------------------------------------------------------
# pc_secondary 0.4.0: the epochs must agree with each other

def _fake_prepared(dips, period=10.0, dur=0.2, phase=0.4, n_orbits=8, noise_ppm=300.0, seed=1):
    """A flat 10-minute light curve with a box dip of ``dips[i]`` ppm (or (ppm, shift in durations)) in orbit i."""
    from types import SimpleNamespace
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, n_orbits * period, 600.0 / 86400.0)
    f = 1.0 + rng.normal(0.0, noise_ppm * 1e-6, t.size)
    for i, dp in enumerate(dips):
        dp, shift = dp if isinstance(dp, tuple) else (dp, 0.0)
        tc = (i + phase) * period + shift * dur
        f[np.abs(t - tc) < 0.5 * dur] -= dp * 1e-6
    return SimpleNamespace(t=t, f=f, period=period, t0=0.0), phase, dur


def test_secondary_consistency_keeps_a_repeating_eclipse():
    from petcare.scripts import pc_secondary as S
    p, phase, dur = _fake_prepared([5000.0] * 8)
    c = S._epoch_consistency(p, phase, dur)
    assert c["n_epochs"] == 8 and c["n_good"] == 8 and c["n_bad"] == 0 and c["consistent"]


def test_secondary_consistency_rejects_dips_that_come_and_go():
    from petcare.scripts import pc_secondary as S
    # two deep dips and nothing in the other six orbits: the mean is large, the event does not repeat
    p, phase, dur = _fake_prepared([20000.0, 0, 0, 15000.0, 0, 0, 0, 0])
    c = S._epoch_consistency(p, phase, dur)
    assert not c["consistent"]
    # a real eclipse seen in only three orbits is not enough either
    p, phase, dur = _fake_prepared([5000.0] * 3, n_orbits=3)
    c = S._epoch_consistency(p, phase, dur)
    assert c["n_good"] == 3 and not c["consistent"]


def test_secondary_consistency_counts_displaced_dips_as_bad():
    from petcare.scripts import pc_secondary as S
    p, phase, dur = _fake_prepared([(5000.0, 0.0), (5000.0, 0.9), (5000.0, -0.9), (5000.0, 0.0),
                                    (5000.0, 0.9), (5000.0, 0.0), (5000.0, -0.9), (5000.0, 0.0)])
    c = S._epoch_consistency(p, phase, dur)
    assert c["n_bad"] >= 3 and not c["consistent"]


def test_injected_mode_never_runs_what_an_injection_cannot_reach():
    from petcare import driver
    from petcare.scripts import petcare as cli_main
    every = driver.DriverOptions(tiers=(0, 1, 2, 3), injected=True).selected()
    assert not set(every) & set(driver.INJECTED_SKIP)
    # the light-curve tests and the stellar parameters are untouched
    plain = driver.DriverOptions(tiers=(0, 1)).selected()
    assert every == [n for n in plain if n not in driver.INJECTED_SKIP]
    assert {"stellar", "fit", "jointgp", "interp", "transitlike", "epoch_audit"} <= set(every)
    # asking for one by name does not bring it back
    assert driver.DriverOptions(only=("centroid", "fit"), injected=True).selected() == ["fit"]
    # every skipped name is a real test, and none of them is a light-curve (tier 1) test
    assert all(driver.TEST_BY_NAME[n][1] != 1 for n in driver.INJECTED_SKIP)
    args = cli_main.build_parser().parse_args(["--tic", "1", "--injected_planet"])
    assert args.injected and not cli_main.build_parser().parse_args(["--tic", "1"]).injected
    assert driver.summary_row({"injected": {"skipped": []}})["injected"] is True
    assert driver.summary_row({})["injected"] is False


def test_egress_rise_is_scored_against_off_transit_phases():
    # 0.4.0: on a rotating star the white-noise "sigma" of the post-egress rise is large at any
    # ephemeris (DS Tuc A: > 5 at half of all random ones).  The check now scores it against the
    # same statistic at off-transit phases, and does not judge it when there are none.
    from petcare.scripts.pc_flares import _egress_rise
    rng = np.random.default_rng(4)
    t = np.arange(0.0, 54.0, 2.0 / 1440.0)
    star = 1.0 + 0.01 * np.sin(2 * np.pi * t / 2.85) + 2e-4 * rng.standard_normal(t.size)
    P, t0, w = 8.1, 2.3, 0.13
    ph = ((t - t0 + 0.5 * P) % P) - 0.5 * P
    quiet = star - 0.003 * (np.abs(ph) < 0.5 * w)                 # a transit on a rotating star
    er = _egress_rise(t, quiet, P, t0, w)
    assert er["null_n"] >= 10 and er["post_rise_z"] is not None and er["null_post_scale"] > 1
    assert abs(er["post_rise_z"]) < 3
    bump = quiet + 0.004 * ((ph > 0.5 * w) & (ph < 1.5 * w))      # every transit is followed by a rise
    er = _egress_rise(t, bump, P, t0, w)
    assert er["post_rise_z"] > 3 and er["rise_epoch_depth_frac_cal"] >= 0.4
    short = _egress_rise(t, quiet, 0.9, t0, w)                     # 4.75 T14 > P/2: no clean phases
    assert short["post_rise_sig"] is not None and short["post_rise_z"] is None and short["null_n"] == 0


def test_optimiser_reaches_the_minimum_to_round_off_from_any_scale():
    # pc_fit 0.4.0: parameters five orders of magnitude apart in range, an objective with a
    # large constant in it -- scipy's defaults stopped 1e-6..1e-3 of the range short.
    from petcare.fitting import _minimize
    truth = np.array([0.3, 2.0e-4, -1.7])
    scale = np.array([1.0, 1e-3, 5.0])
    fun = lambda x: 1e5 + float(np.sum(((np.asarray(x) - truth) / scale) ** 2)) \
        + 0.3 * float((x[0] - truth[0]) * (x[1] - truth[1]) / 1e-3)
    bounds = [(-1.0, 1.0), (-1e-3, 1e-3), (-5.0, 5.0)]
    res = _minimize(fun, [0.0, 0.0, 0.0], bounds)
    assert np.all(np.abs(res.x - truth) < 1e-7 * np.array([2.0, 2e-3, 10.0]))
    held = _minimize(fun, [0.0, 0.0, 0.0], [(-1.0, 1.0), (0.0, 0.0), (-5.0, 5.0)])
    assert held.x[1] == 0.0 and abs(held.x[2] - truth[2]) < 1e-5


def test_plateau_peak_does_not_jump_between_tied_cells():
    # a staircase SNR grid: argmax moved the length of the plateau when one cell changed in the
    # last digit; the centroid of the patch does not
    from petcare.fitting import _plateau_peak
    g = np.zeros((1, 41)); g[0, 10:31] = 10.0
    a, _ = _plateau_peak(g)
    g2 = g.copy(); g2[0, 30] += 1e-9
    b, _ = _plateau_peak(g2)
    assert abs(a[1] - 20.0) < 1e-9 and abs(b[1] - a[1]) < 1e-9
    two = np.zeros(61); two[5:8] = 10.0; two[28:33] = 9.9          # two patches within 2%
    c, top = _plateau_peak(two)
    assert abs(c[0] - 30.0) < 1e-9 and top[0] in range(28, 33)     # the one nearest the centre


def test_stability_draw_changes_the_flux_by_one_part_in_1e12(tmp_path, monkeypatch):
    from petcare import io as pcio
    t = np.arange(0.0, 20.0, 0.02)
    f = 1.0 + 1e-3 * np.sin(t)
    np.savez(tmp_path / "tic0000000042_s0001.npz", t=t, f=f, fcor=f, err_photon=np.full(t.size, 1e-3),
             cadence_s=np.full(t.size, 1728.0), sector=1, tic_id=42)
    monkeypatch.delenv(pcio.ENV_STABILITY_DRAW, raising=False)
    base = pcio.load_lightcurve(str(tmp_path / "*.npz"))
    monkeypatch.setenv(pcio.ENV_STABILITY_DRAW, "1")
    one = pcio.load_lightcurve(str(tmp_path / "*.npz"))
    again = pcio.load_lightcurve(str(tmp_path / "*.npz"))
    monkeypatch.setenv(pcio.ENV_STABILITY_DRAW, "2")
    two = pcio.load_lightcurve(str(tmp_path / "*.npz"))
    rel = np.abs(one.f / base.f - 1.0)
    assert 0 < rel.max() < 1e-10 and np.array_equal(one.f, again.f) and not np.array_equal(one.f, two.f)


# --------------------------------------------------------------------------
# Gaia DR4


def test_dr4_non_single_star_is_a_bit_mask():
    from petcare.catalogs import nss_labels
    assert nss_labels(0) == [] and nss_labels(None) == []
    assert nss_labels(1) == ["astrometric binary"]
    assert nss_labels(6) == ["spectroscopic binary", "eclipsing binary"]
    assert nss_labels(8) == ["resolved astrometric binary"]


def test_dr4_row_with_an_orbit_solution_gets_single_star_astrometry():
    # gaia_source leaves parallax, proper motion and RUWE empty when the astrometry comes from an
    # orbit solution; without the proper motion the star would not be propagated at all
    from petcare.catalogs import _fill_dr4
    row = {"source_id": 1, "ra": 10.0, "dec": 0.0, "pmra": None, "pmdec": None, "ruwe": None,
           "parallax": None, "a_pmra": -23.3, "a_pmdec": 5.0, "a_ruwe": 3.8, "a_parallax": 7.1,
           "a_parallax_error": 0.1, "a_astrometric_excess_noise": 0.4}
    _fill_dr4([row])
    assert row["pmra"] == -23.3 and row["ruwe"] == 3.8 and row["gaia_release"] == "dr4"
    assert "a_pmra" not in row and "ruwe" in row["astrometry_filled_from_all_source"]
    ok = {"source_id": 2, "pmra": 1.0, "a_pmra": 9.0, "ruwe": 1.0, "a_ruwe": 2.0}
    _fill_dr4([ok])
    assert ok["pmra"] == 1.0 and ok["ruwe"] == 1.0 and "astrometry_filled_from_all_source" not in ok


def test_gaia_rows_are_propagated_from_their_own_epoch():
    from petcare.catalogs import propagate_row, row_epoch, row_ids
    dr3 = {"ra": 10.0, "dec": 0.0, "pmra": 3600.0, "pmdec": 0.0}                 # 1 mdeg per year
    dr4 = dict(dr3, ref_epoch=2017.5, gaia_release="dr4", source_id=5, dr3_source_id=4)
    assert row_epoch(dr3) == 2016.0 and row_epoch(dr4) == 2017.5
    assert abs(propagate_row(dr3, to_epoch=2026.0)[0] - 10.010) < 1e-9
    assert abs(propagate_row(dr4, to_epoch=2026.0)[0] - 10.0085) < 1e-9
    assert row_ids(dr4) == {4, 5} and row_ids(dr3) == set()


def test_target_is_found_in_a_dr4_cone_by_its_dr3_id():
    from petcare.scripts.pc_neighbours import _find_target_row
    cone = [{"source_id": 900, "dr3_source_id": 100, "ra": 1.0, "dec": 1.0, "gaia_release": "dr4"},
            {"source_id": 901, "dr3_source_id": None, "ra": 1.001, "dec": 1.0, "gaia_release": "dr4"}]
    row, how = _find_target_row(cone, None, 100)
    assert row["source_id"] == 900 and "DR4" in how
    row, _ = _find_target_row(cone, 901, None)                                   # id unchanged since DR3
    assert row["source_id"] == 901
