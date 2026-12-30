"""
Efference-copy circuit model (22 cells, standalone)
===================================================

Python port of the "Tier 1" biophysical model that so far existed only as
JavaScript inside ``skeleton_em_viewer.py``. Hodgkin-Huxley motor neurons
(MOT, MOS) are coupled through bidirectional gap junctions to graded lobula
plate tangential cells (HS, VS); the MN -> LPTC direction of those junctions is
the efference copy.

Quick start
-----------
    from efference_circuit import Circuit, CircuitParams, simulate

    # stateful, for closed loops
    c = Circuit()
    out = c.step({"HSE_R": 0.5}, dt_s=1/120)     # nA in, mV and Hz out
    out["v_mV"]["HSE_R"], out["rate_hz"]["MOT_R"]

    # whole time courses
    res = simulate({"HSE_R": i_nA}, dt_s=1/120)  # i_nA: array (T,)
    res.spike_times_ms["MOT_R"], res.rate_hz["MOT_R"], res.v_mV["HSE_R"]

    # gap junctions only, relative strengths from the preprint; and its control
    c = Circuit(preprint_params())
    c = Circuit(preprint_params(gj_mode="resting_mn"))   # no efference copy

Units
-----
ms, mV, nF, uS, nA, MOhm. These are mutually consistent: uS * mV = nA,
nA / nF = mV / ms, nF / uS = ms. The viewer and README label the very same
conductance numbers "nS"; that label is wrong by a factor of 1000 (see
``docs/efference_circuit.md``). Numbers are unchanged here, only the label is
corrected.

The former viewer synapse
-------------------------
``alpha_synapse="decaying"`` (default) is the alpha function that the viewer's
comment specifies. Until this was repaired, the viewer code omitted the decay of
g, so each MN spike added a *permanent* conductance and MOT ended in
depolarisation block. ``alpha_synapse="viewer"`` reproduces that old behaviour.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from numba import njit

# ── Cells and connectome ─────────────────────────────────────────────────────

CELL_NAMES = (
    "MOT_L", "MOT_R", "MOS_L", "MOS_R",
    "VS1_L", "VS1_R", "VS2_L", "VS2_R", "VS3_L", "VS3_R", "VS4_L", "VS4_R",
    "HSN_L", "HSN_R", "HSE_L", "HSE_R", "HSS_L", "HSS_R",
    "BIPS_L", "BIPS_R", "H2_L", "H2_R",
)
INDEX = {name: i for i, name in enumerate(CELL_NAMES)}
N_CELLS = len(CELL_NAMES)
MOTOR_NEURONS = CELL_NAMES[:4]
LPTCS = CELL_NAMES[4:18]

E_EXC, E_INH = 0.0, -80.0

# (pre, post): (contacts, reversal potential in mV). FlyWire mat783, copied from
# RAW_COUNTS / SYN_ESYN in the viewer; a test keeps the two in step.
CHEMICAL_SYNAPSES = {
    ("MOT_L", "MOS_L"): (3, E_EXC), ("MOT_R", "MOS_R"): (3, E_EXC),
    ("MOS_L", "MOT_L"): (3, E_EXC), ("MOS_R", "MOT_R"): (6, E_EXC),
    ("VS1_L", "VS2_L"): (3, E_INH), ("VS1_R", "VS2_R"): (4, E_INH),
    ("VS1_R", "VS3_R"): (1, E_INH),
    ("VS2_L", "MOS_L"): (6, E_EXC), ("VS2_L", "VS1_L"): (1, E_EXC),
    ("VS2_L", "VS3_L"): (4, E_INH), ("VS2_R", "VS1_R"): (6, E_EXC),
    ("VS3_L", "MOS_L"): (6, E_EXC), ("VS3_L", "VS2_L"): (12, E_EXC),
    ("VS3_L", "VS4_L"): (2, E_INH), ("VS3_R", "MOS_R"): (5, E_EXC),
    ("VS3_R", "VS2_R"): (1, E_EXC),
    ("VS4_L", "VS2_L"): (1, E_EXC), ("VS4_R", "HSE_R"): (2, E_EXC),
    ("HSN_L", "MOT_L"): (2, E_EXC), ("HSN_L", "HSE_L"): (1, E_EXC),
    ("HSN_L", "BIPS_R"): (8, E_EXC),
    ("HSN_R", "MOT_R"): (9, E_EXC), ("HSN_R", "MOS_R"): (4, E_EXC),
    ("HSN_R", "VS1_R"): (1, E_EXC), ("HSN_R", "HSE_R"): (7, E_EXC),
    ("HSN_R", "HSS_R"): (3, E_EXC), ("HSN_R", "BIPS_L"): (29, E_EXC),
    ("HSN_R", "BIPS_R"): (4, E_EXC),
    ("HSE_L", "MOT_L"): (4, E_EXC), ("HSE_L", "MOS_L"): (1, E_EXC),
    ("HSE_L", "HSN_L"): (5, E_EXC), ("HSE_L", "BIPS_L"): (2, E_EXC),
    ("HSE_L", "BIPS_R"): (45, E_EXC),
    ("HSE_R", "MOT_R"): (6, E_EXC), ("HSE_R", "VS4_R"): (1, E_EXC),
    ("HSE_R", "HSN_R"): (2, E_EXC), ("HSE_R", "BIPS_L"): (63, E_EXC),
    ("HSE_R", "BIPS_R"): (12, E_EXC),
    ("HSS_L", "MOT_L"): (4, E_EXC), ("HSS_L", "HSN_L"): (2, E_EXC),
    ("HSS_L", "BIPS_R"): (41, E_EXC),
    ("HSS_R", "MOT_R"): (3, E_EXC), ("HSS_R", "MOS_R"): (2, E_EXC),
    ("HSS_R", "BIPS_L"): (37, E_EXC),
    ("BIPS_L", "HSN_L"): (23, E_INH), ("BIPS_L", "HSE_L"): (8, E_INH),
    ("BIPS_R", "HSN_R"): (4, E_INH), ("BIPS_R", "HSE_R"): (15, E_INH),
    ("BIPS_R", "HSS_L"): (1, E_INH), ("BIPS_R", "BIPS_L"): (1, E_INH),
}


# ── Parameters ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class MNParams:
    """Spiking cell. Defaults are the viewer's UI start values."""
    v_leak_mV: float = -65.0
    g_nap_uS: float = 0.5
    g_na_uS: float = 120.0
    g_k_uS: float = 36.0
    g_leak_uS: float = 0.3
    r_in_MOhm: float = 300.0     # enters only as an extra leak of 1/r_in
    i_bias_nA: float = 0.0
    g_t_uS: float = 0.0


@dataclass(frozen=True)
class LPTCParams:
    """Graded, non-spiking cell."""
    v_leak_mV: float = -45.0
    g_k_uS: float = 2.0
    g_leak_uS: float = 0.05
    r_in_MOhm: float = 150.0
    g_t_uS: float = 0.5


# Values from the README table ("MOT/MOS calibrated").
README_MOT = MNParams(-58.81, 1.748, 145.0, 52.68, 0.42, 260.0, 2.84)
README_MOS = MNParams(-62.76, 1.510, 170.0, 45.60, 0.28, 360.0, 2.10)
# Values behind the viewer button "Preset: MOT~120 / MOS~100".
PRESET_MOT = MNParams(-62.0, 0.95, 145.0, 58.0, 0.42, 260.0, 3.6)
PRESET_MOS = MNParams(-63.0, 1.45, 170.0, 46.0, 0.28, 360.0, 4.2)
# FITTED here: README values with only g_nap changed, so that the mean of the
# left and right cell rests at 120 Hz (MOT) and 100 Hz (MOS) in the full circuit.
FITTED_MOT = replace(README_MOT, g_nap_uS=2.7)
FITTED_MOS = replace(README_MOS, g_nap_uS=1.33)

GJ_MODES = ("bidirectional", "resting_mn", "lptc_to_mn", "mn_to_lptc", "off")


@dataclass(frozen=True)
class CircuitParams:
    mot: MNParams = FITTED_MOT
    mos: MNParams = FITTED_MOS
    # ASSUMPTION carried over from the viewer: no recordings behind these two.
    bips: MNParams = README_MOT
    h2: MNParams = README_MOT
    hs: LPTCParams = LPTCParams()
    vs1: LPTCParams = LPTCParams(v_leak_mV=-40.0)
    vs_step_mV: float = -5.0           # VS2..4 leak reversal, per index
    vs_step_MOhm: float = -10.0        # VS2..4 input resistance, per index

    cm_nF: float = 1.0
    e_na_mV: float = 50.0
    e_k_mV: float = -77.0
    e_ca_mV: float = 120.0

    g_gj_lptc_uS: float = 0.05         # VS1-2-3-4 and HSN-HSE-HSS chains
    c_gj_lptc_nF: float = 0.05         # filter: tau = c / g
    g_gj_vs_mos_uS: float = 0.1
    g_gj_hs_mos_uS: float = 0.1
    g_gj_hs_mot_uS: float = 0.1
    c_gj_mn_nF: float = 0.8
    # LPTC <-> MN junctions; LPTC chains are unaffected (g_gj_lptc_uS=0 for those).
    #   resting_mn   no efference copy: LPTCs see each MN held at its mean resting
    #                voltage, so the electrical load on them stays. Best control.
    #   lptc_to_mn   no current into LPTCs at all: also removes that load.
    #   mn_to_lptc   efference copy only.   off   neither direction.
    gj_mode: str = "bidirectional"

    chemical_synapses: bool = True     # False: gap junctions only, BIPS drops out
    g_graded_exc_uS: float = 0.005     # per contact
    g_graded_inh_uS: float = 0.004
    g_spike_exc_uS: float = 0.02
    g_spike_inh_uS: float = 0.016
    tau_syn_ms: float = 5.0
    v_release_mV: float = -40.0
    v_release_range_mV: float = 20.0
    alpha_synapse: str = "decaying"    # or "viewer" (g never decays)

    noise_nA: float = 0.0              # uniform +-noise, redrawn every step
    dt_ms: float = 0.01
    disabled: tuple = ()               # lesioned cells

    def __post_init__(self):
        if self.gj_mode not in GJ_MODES:
            raise ValueError(f"gj_mode must be one of {GJ_MODES}")
        if self.alpha_synapse not in ("decaying", "viewer"):
            raise ValueError("alpha_synapse must be 'decaying' or 'viewer'")
        for name in self.disabled:
            _cell_index(name)


def viewer_params(cells: str = "ui", **changes) -> CircuitParams:
    """The viewer's model before the synapse repair. cells: "ui", "preset" or "readme"."""
    mot, mos = {
        "ui": (MNParams(), MNParams()),
        "preset": (PRESET_MOT, PRESET_MOS),
        "readme": (README_MOT, README_MOS),
    }[cells]
    base = CircuitParams(mot=mot, mos=mos, bips=mot, h2=mot,
                         alpha_synapse="viewer")
    return replace(base, **changes)


def gap_junction_params(**changes) -> CircuitParams:
    """No chemical synapses; g_nap refitted to the same 120 / 100 Hz at rest."""
    base = CircuitParams(mot=replace(README_MOT, g_nap_uS=3.35),
                         mos=replace(README_MOS, g_nap_uS=1.65),
                         chemical_synapses=False)
    return replace(base, **changes)


def preprint_params(gj_scale: float = 1.0, **changes) -> CircuitParams:
    """Gap junctions only, HS->MOT : HS->MOS = 7 : 3 as in Falt et al. (2026).

    The preprint sets the summed coupling of the seven MOS partners equal to that
    of the three MOT partners. The absolute strength is a FREE PARAMETER, since no
    voltage or spike rate of MOT/MOS has been measured: gj_scale multiplies all
    LPTC-MN junctions (1.0 = 0.2 uS per HS cell). g_nap is fitted to 120 / 100 Hz
    at gj_scale=1; for other values pass the result through fit_rest_rates().
    """
    base = gap_junction_params(
        mot=replace(README_MOT, g_nap_uS=2.95), mos=replace(README_MOS, g_nap_uS=2.2),
        g_gj_hs_mot_uS=0.14 * gj_scale, g_gj_hs_mos_uS=0.06 * gj_scale,
        g_gj_vs_mos_uS=0.06 * gj_scale,
        c_gj_mn_nF=0.8 * gj_scale)              # keeps the filter times fixed
    return replace(base, **changes)


def rescale(p: CircuitParams, s: float) -> CircuitParams:
    """Multiply every capacitance, conductance and current by s.

    Voltages and spike times do not change (injected currents must be scaled by
    s too), so only a measured capacitance or input resistance fixes s.
    """
    def cell(c):
        new = {k: getattr(c, k) * s for k in vars(c)
               if k.endswith(("_uS", "_nA"))}
        return replace(c, r_in_MOhm=c.r_in_MOhm / s, **new)
    new = {k: v * s for k, v in vars(p).items()
           if k.endswith(("_uS", "_nF", "_nA"))}
    cells = {k: cell(getattr(p, k)) for k in ("mot", "mos", "bips", "h2", "hs", "vs1")}
    return replace(p, vs_step_MOhm=p.vs_step_MOhm / s, **cells, **new)


# ── Kinetics (Hodgkin & Huxley 1952, shifted to -65 mV rest) ─────────────────

@njit(cache=True)
def _rates(v):
    x = v + 40.0
    am = 1.0 if abs(x) < 1e-7 else 0.1 * x / (1.0 - math.exp(-x / 10.0))
    bm = 4.0 * math.exp(-(v + 65.0) / 18.0)
    ah = 0.07 * math.exp(-(v + 65.0) / 20.0)
    bh = 1.0 / (1.0 + math.exp(-(v + 35.0) / 10.0))
    x = v + 55.0
    an = 0.1 if abs(x) < 1e-7 else 0.01 * x / (1.0 - math.exp(-x / 10.0))
    bn = 0.125 * math.exp(-(v + 65.0) / 80.0)
    return am, bm, ah, bh, an, bn


@njit(cache=True)
def _h_inf_ca(v):
    return 1.0 / (1.0 + math.exp((v + 85.5) / 8.6))


@njit(cache=True)
def _advance(n_steps, dt, cm, e_na, e_k, e_ca, state, cell, spiking, enabled,
             i_const, noise, gj_ab, gj_g, gj_tau, gj_on, gj_vf, gj_ref, gj_vref,
             syn_pq, syn_alpha, syn_gmax, syn_erev, syn_g, syn_dg, syn_prev,
             tau_syn, v_rel, v_range, decay, spike_thr, spike_steps, n_spikes):
    """Forward Euler, same operation order as the viewer. Mutates its arrays."""
    nc = state.shape[0]
    itot = np.empty(nc)
    for step in range(n_steps):
        for k in range(nc):
            itot[k] = i_const[k]
            if noise > 0.0:
                itot[k] += noise * (2.0 * np.random.random() - 1.0)

        for j in range(gj_ab.shape[0]):
            a, b = gj_ab[j, 0], gj_ab[j, 1]
            raw = state[b, 0] - state[a, 0]
            if gj_tau[j] > 1e-9:
                gj_vf[j] += (raw - gj_vf[j]) / gj_tau[j] * dt
            else:
                gj_vf[j] = raw
            i = gj_g[j] * gj_vf[j]
            if np.isnan(gj_ref[j]):
                itot[a] += i * gj_on[j, 0]
            else:
                raw = gj_ref[j] - state[a, 0]
                gj_vref[j] = gj_vref[j] + (raw - gj_vref[j]) / gj_tau[j] * dt if gj_tau[j] > 1e-9 else raw
                itot[a] += gj_g[j] * gj_vref[j]
            itot[b] -= i * gj_on[j, 1]

        for j in range(syn_pq.shape[0]):
            p, q = syn_pq[j, 0], syn_pq[j, 1]
            vp, vq = state[p, 0], state[q, 0]
            if syn_alpha[j]:
                if vp > 0.0 and syn_prev[j] <= 0.0:
                    syn_dg[j] += syn_gmax[j] / tau_syn
                syn_prev[j] = vp
                if decay:
                    syn_g[j] += (syn_dg[j] - syn_g[j] / tau_syn) * dt
                else:
                    syn_g[j] += syn_dg[j] * dt
                syn_dg[j] -= syn_dg[j] / tau_syn * dt
                syn_g[j] = max(0.0, syn_g[j])
                itot[q] -= syn_g[j] * (vq - syn_erev[j])
            else:
                rel = max(0.0, min(1.0, (vp - v_rel) / v_range))
                itot[q] -= syn_gmax[j] * rel * (vq - syn_erev[j])

        for k in range(nc):
            v = state[k, 0]
            vl, gnap, gna, gk, gl, gt = cell[k]
            if not enabled[k]:
                state[k, 0] = vl
                continue
            am, bm, ah, bh, an, bn = _rates(v)
            tau_h = 40.0 + 30.0 / (1.0 + math.exp((v + 84.0) / 7.3)) * math.exp((v + 160.0) / 30.0)
            state[k, 4] += (_h_inf_ca(v) - state[k, 4]) / tau_h * dt
            state[k, 3] += (an * (1.0 - state[k, 3]) - bn * state[k, 3]) * dt
            m_ca = 1.0 / (1.0 + math.exp((-61.0 - v) / 4.2))
            i_ion = (gt * m_ca ** 3 * state[k, 4] * (v - e_ca)
                     + gk * state[k, 3] ** 4 * (v - e_k) + gl * (v - vl))
            if spiking[k]:
                state[k, 1] += (am * (1.0 - state[k, 1]) - bm * state[k, 1]) * dt
                state[k, 2] += (ah * (1.0 - state[k, 2]) - bh * state[k, 2]) * dt
                m_nap = 1.0 / (1.0 + math.exp(-(v + 52.0) / 5.0))
                i_ion += (gna * state[k, 1] ** 3 * state[k, 2] + gnap * m_nap) * (v - e_na)
            new = v + (itot[k] - i_ion) / cm * dt
            if spiking[k] and v < spike_thr <= new:
                spike_steps[k, n_spikes[k]] = step
                n_spikes[k] += 1
            state[k, 0] = new


@njit(cache=True)
def _seed(seed):
    np.random.seed(seed)


# ── Circuit ──────────────────────────────────────────────────────────────────

def _cell_index(name):
    try:
        return INDEX[name]
    except KeyError:
        raise ValueError(f"unknown cell {name!r}; use names such as 'HSE_R'") from None


def _gap_junctions(p):
    """(cell a, cell b, conductance, filter capacitance, is LPTC-MN)."""
    out = []
    for s in "LR":
        vs = [f"VS{k}_{s}" for k in range(1, 5)]
        hs = [f"{h}_{s}" for h in ("HSN", "HSE", "HSS")]
        for chain in (vs, hs):
            out += [(a, b, p.g_gj_lptc_uS, p.c_gj_lptc_nF, False)
                    for a, b in zip(chain, chain[1:])]
        out += [(a, f"MOS_{s}", p.g_gj_vs_mos_uS, p.c_gj_mn_nF, True) for a in vs]
        out += [(a, f"MOS_{s}", p.g_gj_hs_mos_uS, p.c_gj_mn_nF, True) for a in hs]
        out += [(a, f"MOT_{s}", p.g_gj_hs_mot_uS, p.c_gj_mn_nF, True) for a in hs]
    return [g for g in out if g[2] > 0]


def _mean_rest_voltage(p):
    c = Circuit(p)
    total = np.zeros(N_CELLS)
    n = int(round(1.0 / p.dt_ms / 10)) or 1     # sample every 0.1 ms for 1 s
    for _ in range(10000):
        c._run(n, np.zeros(N_CELLS))
        total += c._state[:, 0]
    return total / 10000


class Circuit:
    """Stateful simulation. Starts settled: ``settle_ms`` runs on every reset."""

    SPIKE_THRESHOLD_MV = -15.0  # as in the viewer's rate estimate

    def __init__(self, params: CircuitParams | None = None, *,
                 settle_ms: float = 500.0, seed: int = 0):
        self.params = p = params or CircuitParams()
        self.settle_ms, self.seed = settle_ms, seed

        cell, spiking, bias = [], [], []
        for name in CELL_NAMES:
            kind = name.split("_")[0]
            if kind.startswith(("VS", "HS")):
                c = p.hs
                if kind.startswith("VS"):
                    k = int(kind[2]) - 1
                    c = replace(p.vs1, v_leak_mV=p.vs1.v_leak_mV + k * p.vs_step_mV,
                                r_in_MOhm=p.vs1.r_in_MOhm + k * p.vs_step_MOhm)
                gnap = gna = ib = 0.0
            else:
                c = getattr(p, kind.lower())
                gnap, gna, ib = c.g_nap_uS, c.g_na_uS, c.i_bias_nA
            spiking.append(isinstance(c, MNParams))
            bias.append(ib)
            cell.append((c.v_leak_mV, gnap, gna, c.g_k_uS,
                         c.g_leak_uS + 1.0 / c.r_in_MOhm, c.g_t_uS))
        self._cell = np.array(cell)
        self._spiking = np.array(spiking)
        self._bias = np.array(bias)
        self._enabled = np.array([n not in p.disabled for n in CELL_NAMES])

        gj = [g for g in _gap_junctions(p)
              if g[0] not in p.disabled and g[1] not in p.disabled]
        to_lptc = p.gj_mode in ("bidirectional", "mn_to_lptc")
        to_mn = p.gj_mode in ("bidirectional", "resting_mn", "lptc_to_mn")
        self._gj_ab = np.array([(INDEX[a], INDEX[b]) for a, b, *_ in gj], dtype=np.int64).reshape(-1, 2)
        self._gj_g = np.array([g[2] for g in gj], dtype=float)
        self._gj_tau = np.array([g[3] / g[2] for g in gj], dtype=float)
        self._gj_on = np.array([(to_lptc, to_mn) if g[4] else (1, 1) for g in gj],
                               dtype=float).reshape(-1, 2)
        self._gj_ref = np.full(len(gj), np.nan)
        if p.gj_mode == "resting_mn":
            v_rest = _mean_rest_voltage(replace(p, gj_mode="bidirectional", noise_nA=0.0))
            for j, g in enumerate(gj):
                if g[4]:
                    self._gj_ref[j] = v_rest[INDEX[g[1]]]

        syn = []
        for (a, b), (n, erev) in CHEMICAL_SYNAPSES.items():
            if not p.chemical_synapses or a in p.disabled or b in p.disabled:
                continue
            # As in the viewer, only MOT/MOS release per spike. BIPS spikes but
            # is treated as a graded releaser.
            alpha = a in MOTOR_NEURONS
            g = {(True, True): p.g_spike_inh_uS, (True, False): p.g_spike_exc_uS,
                 (False, True): p.g_graded_inh_uS, (False, False): p.g_graded_exc_uS,
                 }[alpha, erev < -10]
            syn.append((INDEX[a], INDEX[b], alpha, n * g, erev))
        self._syn_pq = np.array([s[:2] for s in syn], dtype=np.int64).reshape(-1, 2)
        self._syn_alpha = np.array([s[2] for s in syn], dtype=np.bool_)
        self._syn_gmax = np.array([s[3] for s in syn], dtype=float)
        self._syn_erev = np.array([s[4] for s in syn], dtype=float)
        self.reset()

    # -- control ------------------------------------------------------------

    def reset(self):
        """Back to the settled resting state at t = 0."""
        v0 = self._cell[:, 0]
        self._state = np.zeros((N_CELLS, 5))  # V, m, h, n, h_Ca
        for k, v in enumerate(v0):
            am, bm, ah, bh, an, bn = _rates(v)
            self._state[k] = (v, am / (am + bm), ah / (ah + bh), an / (an + bn), _h_inf_ca(v))
        self._gj_vf = np.zeros(len(self._gj_g))
        self._gj_vref = np.zeros(len(self._gj_g))
        self._syn_g = np.zeros(len(self._syn_gmax))
        self._syn_dg = np.zeros(len(self._syn_gmax))
        self._syn_prev = np.full(len(self._syn_gmax), -65.0)
        self._steps_done = 0        # integration steps since construction/reset
        self._time_owed = 0.0       # part of dt_s not yet integrated
        self._recent = [[] for _ in range(N_CELLS)]  # last two spike times
        if self.params.noise_nA > 0:
            _seed(self.seed)
        n = int(round(self.settle_ms / self.params.dt_ms))
        self._offset = n
        if n:
            self._run(n, np.zeros(N_CELLS))
        return self

    @property
    def t_ms(self) -> float:
        """Time since the end of settling."""
        return (self._steps_done - self._offset) * self.params.dt_ms

    def _currents(self, i_ext):
        out = np.zeros(N_CELLS)
        for name, value in (i_ext or {}).items():
            out[_cell_index(name)] = value
        return out

    def _run(self, n_steps, i_ext):
        p = self.params
        cap = int(n_steps * p.dt_ms) + 2      # > 1 spike/ms cannot happen
        spike_steps = np.zeros((N_CELLS, cap), dtype=np.int64)
        n_spikes = np.zeros(N_CELLS, dtype=np.int64)
        _advance(n_steps, p.dt_ms, p.cm_nF, p.e_na_mV, p.e_k_mV, p.e_ca_mV,
                 self._state, self._cell, self._spiking, self._enabled,
                 self._bias + i_ext, p.noise_nA,
                 self._gj_ab, self._gj_g, self._gj_tau, self._gj_on, self._gj_vf,
                 self._gj_ref, self._gj_vref,
                 self._syn_pq, self._syn_alpha, self._syn_gmax, self._syn_erev,
                 self._syn_g, self._syn_dg, self._syn_prev,
                 p.tau_syn_ms, p.v_release_mV, p.v_release_range_mV,
                 p.alpha_synapse == "decaying", self.SPIKE_THRESHOLD_MV,
                 spike_steps, n_spikes)
        if not np.isfinite(self._state).all():
            raise FloatingPointError("integration diverged; reduce dt_ms")
        start = self._steps_done - self._offset + 1
        self._steps_done += n_steps
        spikes = [(spike_steps[k, :n_spikes[k]] + start) * p.dt_ms for k in range(N_CELLS)]
        for k, s in enumerate(spikes):
            self._recent[k] = (self._recent[k] + list(s))[-2:]
        return spikes

    def _rate(self, k):
        """Instantaneous rate from the last interval; falls off when spikes stop."""
        if len(self._recent[k]) < 2:
            return 0.0
        a, b = self._recent[k]
        gap = max(b - a, self.t_ms - b)
        return 1000.0 / gap if gap < 200.0 else 0.0

    def step(self, i_ext=None, dt_s: float = 1 / 120) -> dict:
        """Advance by dt_s with constant currents (nA, by cell name).

        Returns ``v_mV`` (all cells, at the end of the step), ``rate_hz`` and
        ``spike_times_ms`` (MOT/MOS). One 1/120 s step holds about one spike, so
        ``rate_hz`` comes from the last interspike interval, not from a count.
        """
        self._time_owed += dt_s * 1000.0
        n = int(round(self._time_owed / self.params.dt_ms))
        if n < 1:
            raise ValueError("dt_s is shorter than the integration step")
        self._time_owed -= n * self.params.dt_ms
        spikes = self._run(n, self._currents(i_ext))
        return {
            "t_ms": self.t_ms,
            "v_mV": {name: float(self._state[k, 0]) for name, k in INDEX.items()},
            "rate_hz": {name: self._rate(INDEX[name]) for name in MOTOR_NEURONS},
            "spike_times_ms": {name: spikes[INDEX[name]] for name in MOTOR_NEURONS},
        }


@dataclass
class Result:
    t_ms: np.ndarray                    # end of each input sample
    v_mV: dict = field(repr=False)      # every cell, sampled at t_ms
    rate_hz: dict = field(repr=False)   # MOT/MOS, instantaneous
    spike_times_ms: dict = field(repr=False)

    def mean_rate(self, cell, start_ms=0.0, stop_ms=None):
        stop_ms = self.t_ms[-1] if stop_ms is None else stop_ms
        s = self.spike_times_ms[cell]
        return 1000.0 * np.count_nonzero((s > start_ms) & (s <= stop_ms)) / (stop_ms - start_ms)

    def mean_v(self, cell, start_ms=0.0, stop_ms=np.inf):
        keep = (self.t_ms > start_ms) & (self.t_ms <= stop_ms)
        return float(self.v_mV[cell][keep].mean())


def simulate(i_ext=None, dt_s: float = 1 / 120, params: CircuitParams | None = None,
             *, duration_s: float | None = None, settle_ms: float = 500.0,
             seed: int = 0) -> Result:
    """Run whole current time courses: i_ext maps cell name -> array (T,) in nA.

    Without input, give duration_s. Cell names carry a side ("HSE_R").
    """
    i_ext = {k: np.asarray(v, dtype=float) for k, v in (i_ext or {}).items()}
    lengths = {v.shape for v in i_ext.values()}
    if len(lengths) > 1 or any(len(s) != 1 for s in lengths):
        raise ValueError("all input currents must be 1-D and equally long")
    if i_ext:
        n = lengths.pop()[0]
    elif duration_s is not None:
        n = int(round(duration_s / dt_s))
    else:
        raise ValueError("give i_ext or duration_s")

    c = Circuit(params, settle_ms=settle_ms, seed=seed)
    outs = [c.step({k: v[i] for k, v in i_ext.items()}, dt_s) for i in range(n)]
    return Result(
        t_ms=np.array([o["t_ms"] for o in outs]),
        v_mV={k: np.array([o["v_mV"][k] for o in outs]) for k in CELL_NAMES},
        rate_hz={k: np.array([o["rate_hz"][k] for o in outs]) for k in MOTOR_NEURONS},
        spike_times_ms={k: np.concatenate([o["spike_times_ms"][k] for o in outs])
                        if outs else np.empty(0) for k in MOTOR_NEURONS},
    )


def fit_rest_rates(p: CircuitParams, mot_hz: float = 120.0, mos_hz: float = 100.0,
                   tol_hz: float = 1.0) -> CircuitParams:
    """Refit g_nap of MOT and MOS so that both rest at the given rates."""
    q = replace(p, gj_mode="bidirectional", noise_nA=0.0)
    g = np.array([p.mot.g_nap_uS, p.mos.g_nap_uS])
    for _ in range(25):
        q = replace(q, mot=replace(q.mot, g_nap_uS=g[0]), mos=replace(q.mos, g_nap_uS=g[1]))
        res = simulate(params=q, duration_s=2, dt_s=0.01)
        rate = np.array([(res.mean_rate(k + "_L") + res.mean_rate(k + "_R")) / 2
                         for k in ("MOT", "MOS")])
        err = rate - (mot_hz, mos_hz)
        if np.all(np.abs(err) <= tol_hz):
            return replace(p, mot=q.mot, mos=q.mos)
        # About 12 Hz per uS. Small steps, since too much g_nap ends in
        # depolarisation block instead of a higher rate.
        g = np.maximum(0.0, g - np.clip(err / 12.0, -0.5, 0.5))
    raise ValueError(f"no fit: MOT {rate[0]:.0f} Hz, MOS {rate[1]:.0f} Hz")
