"""Tests for efference_circuit.py. Run: pytest test_efference_circuit.py"""

import json
import re
import shutil
import subprocess
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

import efference_circuit as ec
from efference_circuit import Circuit, CircuitParams, simulate, viewer_params

VIEWER = Path(__file__).with_name("skeleton_em_viewer.py")
DT = 0.001  # s, sampling of the tests


def between(text, start, stop):
    i = text.index(start)
    return text[i:text.index(stop, i)]


@lru_cache(maxsize=None)
def pulse(targets, amp, gj_mode="bidirectional", **changes):
    """500 ms rest, then 800 ms constant current into the named cells."""
    i = np.zeros(1300)
    i[500:] = amp
    return simulate({t: i for t in targets}, DT, CircuitParams(gj_mode=gj_mode, **changes))


def shift(res, cell):
    return res.mean_v(cell, 700) - res.mean_v(cell, 0, 500)


def side_mean(res, kind, *window):
    return np.mean([res.mean_rate(f"{kind}_{s}", *window) for s in "LR"])


MNS = ec.MOTOR_NEURONS
HS = ("HSN_L", "HSE_L", "HSS_L", "HSN_R", "HSE_R", "HSS_R")


# ── Same model as the viewer ─────────────────────────────────────────────────

def test_connectome_matches_viewer():
    src = VIEWER.read_text(encoding="utf-8")

    def matrix(name, stop):
        rows = re.findall(r"^\s*\[([-\d,\s]+)\],", between(src, f"const {name} = [", stop), re.M)
        return np.array([[int(x) for x in r.split(",")] for r in rows])

    counts = matrix("RAW_COUNTS", "// ── SYN_ESYN")
    erev = matrix("SYN_ESYN", "// ── Tier 1")
    assert counts.shape == erev.shape == (22, 22)
    from_viewer = {(ec.CELL_NAMES[p], ec.CELL_NAMES[q]): (counts[p, q], erev[p, q])
                   for p, q in zip(*np.nonzero(counts))}
    assert from_viewer == ec.CHEMICAL_SYNAPSES


JS_CELLS = {
    "ui": "",
    "preset": "pMOT_VL=-62;pMOT_GNaP=.95;pMOT_GNa=145;pMOT_GK=58;pMOT_GL=.42;pMOT_Rin=260;pMOT_Ibias=3.6;"
              "pMOS_VL=-63;pMOS_GNaP=1.45;pMOS_GNa=170;pMOS_GK=46;pMOS_GL=.28;pMOS_Rin=360;pMOS_Ibias=4.2;",
    "readme": "pMOT_VL=-58.81;pMOT_GNaP=1.748;pMOT_GNa=145;pMOT_GK=52.68;pMOT_GL=.42;pMOT_Rin=260;pMOT_Ibias=2.84;"
              "pMOS_VL=-62.76;pMOS_GNaP=1.51;pMOS_GNa=170;pMOS_GK=45.6;pMOS_GL=.28;pMOS_Rin=360;pMOS_Ibias=2.1;",
}


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
@pytest.mark.parametrize("cells, synapse", [
    ("ui", "decaying"), ("preset", "decaying"), ("readme", "decaying"), ("preset", "viewer")])
def test_reproduces_viewer_javascript(cells, synapse, tmp_path):
    """Runs the viewer's own code and compares all 22 voltages, stimulus included.

    synapse="viewer" undoes the decay repair first, i.e. tests the original code.
    """
    src = VIEWER.read_text(encoding="utf-8")
    if synapse == "viewer":
        repaired = "s.g  += (s.dg - s.g / s.tau) * dt;"
        assert src.count(repaired) == 1
        src = src.replace(repaired, "s.g  += s.dg * dt;")
    js = (between(src, "const CELL_NAMES = [", "// ── Tier 1 Circuit Model")
          + between(src, "const dt = 0.01;", "// ── Build UI ──")
          + "simTime=300;noiseLevel=0;stimAmp=2;stimStart=100;stimEnd=200;stimTargets=['HSE_R','MOT_L'];"
          + JS_CELLS[cells]
          + "const r=buildAndRun().records,o={},at=[1000,49999,60000,65000,79999];"
          + "for(const k in r)o[k]=at.map(i=>r[k][i]);console.log(JSON.stringify(o));")
    script = tmp_path / "viewer_model.js"
    script.write_text(js, encoding="utf-8")
    ref = json.loads(subprocess.check_output(["node", str(script)]))

    c = Circuit(viewer_params(cells, alpha_synapse=synapse), settle_ms=0)
    drive = c._currents({"HSE_R": 2, "MOT_L": 2})
    # The viewer applies the stimulus during steps 60000..70000 inclusive.
    now, seen = 0, []
    for stop in (1000, 49999, 59999, 60000, 65000, 70000, 79999):
        c._run(stop - now, drive if 59999 <= now < 70000 else 0 * drive)
        now = stop
        if stop not in (59999, 70000):
            seen.append(c._state[:, 0].copy())
    expected = np.array([ref[n] for n in ec.CELL_NAMES]).T
    np.testing.assert_allclose(np.array(seen), expected, atol=1e-4)


# ── Units ────────────────────────────────────────────────────────────────────

def test_leak_time_constant_requires_microsiemens():
    """1 nF and 0.1 uS must relax with 10 ms; 0.1 nS would give 10 s."""
    passive = ec.LPTCParams(v_leak_mV=-60, g_k_uS=0, g_leak_uS=0.1, r_in_MOhm=1e12, g_t_uS=0)
    p = CircuitParams(hs=passive, g_gj_lptc_uS=0, gj_mode="off",
                      disabled=("BIPS_L", "BIPS_R"))
    c = Circuit(p, settle_ms=0)
    v = c.step({"HSE_R": 0.1}, 0.010)["v_mV"]["HSE_R"]
    assert v == pytest.approx(-60 + 1 * (1 - np.exp(-1)), abs=2e-3)     # I/g = 1 mV
    assert c.step({"HSE_R": 0.1}, 0.2)["v_mV"]["HSE_R"] == pytest.approx(-59, abs=1e-3)


def test_conductances_read_as_nanosiemens_cannot_spike():
    def nano(c):
        return replace(c, **{k: getattr(c, k) * 1e-3 for k in vars(c) if k.endswith("_uS")})
    p = CircuitParams()
    cells = {k: nano(getattr(p, k)) for k in ("mot", "mos", "bips", "h2", "hs", "vs1")}
    res = simulate(params=replace(nano(p), **cells), duration_s=0.5, dt_s=DT)
    assert all(res.mean_rate(m) == 0 for m in MNS)


def test_rescaling_changes_no_voltage():
    p = CircuitParams()
    a = simulate({"HSE_R": np.full(300, 1.0)}, DT, p)
    b = simulate({"HSE_R": np.full(300, 0.01)}, DT, ec.rescale(p, 0.01))  # 1 nF -> 10 pF
    for name in ec.CELL_NAMES:
        np.testing.assert_allclose(a.v_mV[name], b.v_mV[name], atol=1e-5)


# ── MN -> MN synapse: the reason MOT fell silent ─────────────────────────────

def mos_to_mot_conductance(c, ms):
    j = list(ec.CHEMICAL_SYNAPSES).index(("MOS_R", "MOT_R"))
    c.step({}, ms / 1000)
    return c._syn_g[j]


def test_viewer_synapse_accumulates_and_silences_mot():
    c = Circuit(viewer_params("readme"), settle_ms=0)
    g = [mos_to_mot_conductance(c, 200) for _ in range(4)]
    assert np.all(np.diff(g) > 2)                     # uS per 200 ms, no plateau
    res = simulate(params=viewer_params("readme"), duration_s=0.5, dt_s=DT)
    assert side_mean(res, "MOT") == 0
    assert res.mean_v("MOT_R") > -35                  # depolarisation block
    silenced = replace(viewer_params("readme"), g_spike_exc_uS=0)
    assert side_mean(simulate(params=silenced, duration_s=0.5, dt_s=DT), "MOT") > 90


def test_decaying_synapse_is_an_alpha_function():
    c = Circuit(settle_ms=0)
    j = list(ec.CHEMICAL_SYNAPSES).index(("MOS_R", "MOT_R"))
    c._bias[:] = 0
    c._enabled[:] = False                              # freeze cells, keep synapses
    c._syn_dg[j] = c._syn_gmax[j] / 5.0                # one presynaptic spike
    g = np.array([(c._run(10, np.zeros(22)), c._syn_g[j])[1] for _ in range(500)])
    t = np.arange(1, 501) * 0.1
    np.testing.assert_allclose(g, 0.12 / 5 * t * np.exp(-t / 5), atol=3e-4)


# ── Firing rates ─────────────────────────────────────────────────────────────

def test_resting_rates_hit_targets():
    res = simulate(params=CircuitParams(), duration_s=2, dt_s=DT)
    assert side_mean(res, "MOT") == pytest.approx(120, abs=2)
    assert side_mean(res, "MOS") == pytest.approx(100, abs=2)
    halves = [side_mean(res, "MOT", 0, 1000), side_mean(res, "MOT", 1000, 2000)]
    assert halves[0] == pytest.approx(halves[1], abs=2)   # sustained, not a transient


def test_readme_values_with_repaired_synapse_come_close():
    p = CircuitParams(mot=ec.README_MOT, mos=ec.README_MOS)
    res = simulate(params=p, duration_s=1, dt_s=DT)
    assert side_mean(res, "MOT") == pytest.approx(109, abs=2)
    assert side_mean(res, "MOS") == pytest.approx(102, abs=2)


def test_rates_do_not_depend_on_integration_step():
    fine = simulate(params=CircuitParams(dt_ms=0.0025), duration_s=1, dt_s=DT)
    assert side_mean(fine, "MOT") == pytest.approx(120, abs=2)
    assert side_mean(fine, "MOS") == pytest.approx(100, abs=2)


def test_h2_is_isolated_but_fires():
    """README calls H2 passive; in code it is an unconnected copy of MOT."""
    assert not any("H2" in a + b for a, b in ec.CHEMICAL_SYNAPSES)
    c = Circuit()
    v = [c.step({}, 0.0005)["v_mV"]["H2_R"] for _ in range(200)]
    assert max(v) > 0


# ── Efference copy ───────────────────────────────────────────────────────────

def test_motor_activity_reaches_hs_only_through_mn_to_lptc_junctions():
    on = pulse(MNS, 60.0)
    assert side_mean(on, "MOT", 700) - side_mean(on, "MOT", 0, 500) > 50
    for cell in HS:
        assert shift(on, cell) == pytest.approx(2.1, abs=0.3)
        assert shift(pulse(MNS, 60.0, "mn_to_lptc"), cell) > 1
        assert abs(shift(pulse(MNS, 60.0, "lptc_to_mn"), cell)) < 0.02
        assert abs(shift(pulse(MNS, 60.0, "off"), cell)) < 0.02


def test_efference_copy_is_signed():
    assert shift(pulse(MNS, -10.0), "HSE_R") < -0.3 < 0.3 < shift(pulse(MNS, 10.0), "HSE_R")


def test_removing_the_efference_copy_barely_changes_motor_output():
    a, b = pulse(MNS, 60.0), pulse(MNS, 60.0, "lptc_to_mn")
    for kind in ("MOT", "MOS"):
        for window in ((0, 500), (700,)):
            assert side_mean(a, kind, *window) == pytest.approx(side_mean(b, kind, *window), abs=6)


# ── Variant without chemical synapses ────────────────────────────────────────

def test_gap_junction_variant_rests_at_targets_and_is_symmetric():
    p = ec.gap_junction_params()
    assert len(Circuit(p)._syn_gmax) == 0
    res = simulate(params=p, duration_s=2, dt_s=DT)
    assert side_mean(res, "MOT") == pytest.approx(120, abs=2)
    assert side_mean(res, "MOS") == pytest.approx(100, abs=2)
    np.testing.assert_allclose(res.v_mV["MOT_L"], res.v_mV["MOT_R"])


@pytest.mark.parametrize("gj_mode, expected", [("bidirectional", 2.3), ("lptc_to_mn", 0.0)])
def test_gap_junction_variant_efference_copy(gj_mode, expected):
    i = np.zeros(1300)
    i[500:] = 60.0
    res = simulate({m: i for m in MNS}, DT, ec.gap_junction_params(gj_mode=gj_mode))
    for cell in HS:
        assert shift(res, cell) == pytest.approx(expected, abs=0.3)


# ── Coupling ratio from the preprint, and the control without efference copy ──

def test_preprint_variant():
    p = ec.preprint_params()
    # seven MOS partners together as strong as the three MOT partners
    assert 7 * p.g_gj_hs_mos_uS == pytest.approx(3 * p.g_gj_hs_mot_uS)
    assert p.g_gj_vs_mos_uS == p.g_gj_hs_mos_uS
    res = simulate(params=p, duration_s=2, dt_s=DT)
    assert side_mean(res, "MOT") == pytest.approx(120, abs=2)
    assert side_mean(res, "MOS") == pytest.approx(100, abs=2)


def test_motor_neurons_have_the_partners_of_fig_4h():
    partners = {m: {a.split("_")[0] for a, b, *_ in ec._gap_junctions(ec.preprint_params())
                    if b == m} for m in MNS}
    hs, vs = {"HSN", "HSE", "HSS"}, {"VS1", "VS2", "VS3", "VS4"}
    assert partners == {"MOT_L": hs, "MOT_R": hs, "MOS_L": hs | vs, "MOS_R": hs | vs}


def test_junction_strength_is_a_free_parameter():
    """Stronger junctions, same resting rates: both directions grow."""
    def run(p, cells, amp):
        i = np.zeros(1300)
        i[500:] = amp
        return simulate({c: i for c in cells}, DT, p)
    weak, strong = (ec.fit_rest_rates(ec.preprint_params(k)) for k in (0.5, 2.0))
    for p in (weak, strong):
        res = simulate(params=p, duration_s=2, dt_s=DT)
        assert side_mean(res, "MOT") == pytest.approx(120, abs=2)
        assert side_mean(res, "MOS") == pytest.approx(100, abs=2)
    a, b = run(weak, MNS, 10.0), run(strong, MNS, 10.0)
    assert shift(b, "HSE_R") > 1.5 * shift(a, "HSE_R") > 0
    a, b = run(weak, HS, 8.0), run(strong, HS, 8.0)
    gain = [side_mean(r, "MOT", 700) - side_mean(r, "MOT", 0, 500) for r in (a, b)]
    assert gain[1] > gain[0] + 2


def test_resting_mn_removes_the_efference_copy_but_not_the_load():
    def run(gj_mode, cells, amp):
        i = np.zeros(1300)
        i[500:] = amp
        return simulate({c: i for c in cells}, DT, ec.preprint_params(gj_mode=gj_mode))
    assert shift(run("bidirectional", MNS, 10.0), "HSE_R") > 0.5
    control = run("resting_mn", MNS, 10.0)
    assert abs(shift(control, "HSE_R")) < 0.01
    assert side_mean(control, "MOT", 700) > side_mean(control, "MOT", 0, 500) + 10
    both = run("bidirectional", HS, -2.5)
    ctrl = run("resting_mn", HS, -2.5)
    assert ctrl.mean_v("HSE_R", 0, 500) == pytest.approx(both.mean_v("HSE_R", 0, 500), abs=0.2)
    assert shift(ctrl, "HSE_R") == pytest.approx(shift(both, "HSE_R"), abs=0.5)
    assert shift(run("lptc_to_mn", HS, -2.5), "HSE_R") < 3 * shift(both, "HSE_R")


# ── Interface ────────────────────────────────────────────────────────────────

def test_step_keeps_time_and_reset_repeats():
    c = Circuit()
    first = [c.step({"HSE_R": 0.5}) for _ in range(120)]     # 120 x 1/120 s
    assert first[-1]["t_ms"] == pytest.approx(1000, abs=0.01)
    assert first[-1]["rate_hz"]["MOT_R"] == pytest.approx(122, abs=6)
    c.reset()
    again = [c.step({"HSE_R": 0.5}) for _ in range(120)]
    assert again[-1]["v_mV"] == first[-1]["v_mV"]


def test_lesion_and_bad_input():
    c = Circuit(CircuitParams(disabled=("MOT_R",)))
    assert c.step({})["v_mV"]["MOT_R"] == ec.FITTED_MOT.v_leak_mV
    with pytest.raises(ValueError, match="HSE"):
        c.step({"HSE": 1.0})
    with pytest.raises(ValueError):
        CircuitParams(gj_mode="none")
