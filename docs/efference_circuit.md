# Efference-copy circuit model: what was checked, what was changed

`efference_circuit.py` is the 22-cell Tier 1 model of the viewer as a standalone
Python module. With `viewer_params(...)` it reproduces the viewer's JavaScript to
better than 1e-4 mV in all 22 cells (tested by running that JavaScript in Node).
In the viewer, only the missing synapse decay was repaired (one line per tier). "Viewer
synapse" below means the code before that repair.

Unless a side is named, rates are means of the left and right cell, without noise,
after settling.

## Findings in the viewer model

| Reported | Checked | Result |
|---|---|---|
| MOT falls silent with preset and README values | confirmed, cause found | last spike 90-160 ms after the start, then 0 Hz. The MN→MN synapse never decays (below). |
| Conductances labelled nS act as µS | confirmed | Cm is in nF and dV/dt in mV/ms, so g must be µS. Read literally as nS the model cannot spike. |
| BIPS uses MOT values | confirmed | It spikes, but is treated as a graded releaser. No recordings behind it. |
| H2 has no connections | confirmed | It is also not passive, as the README says, but an isolated copy of MOT that fires. |
| Efference copy shifts HS by about 0.1 mV | confirmed only for one case | 0.10 mV in HSE_L with UI start values and +10 nA into MOT. The right side gives 0.8 mV, because MOT_R is blocked. Not meaningful while the synapse is broken. |

### Why MOT falls silent

The comment in the viewer specifies an alpha function,
g(t) = (gMax/τ)·t·exp(−t/τ). The code integrates only

    dg/dt = kick,   dkick/dt = -kick/τ

and omits `- g/τ`. Every spike therefore adds gMax permanently. With the README
values MOS_R→MOT_R reaches 17 µS after 1 s, against a MOT leak of 0.42 µS, and
holds MOT near -32 mV in depolarisation block. MOT_R fails before MOT_L because it
receives 6 contacts instead of 3. The gap junctions are not the cause: MOT is
also silent without them. The viewer's auto-calibration measures only the first
500 ms, which contain the transient.

| Cell values | MOT / MOS, viewer synapse | MOT / MOS, decaying synapse |
|---|---|---|
| UI start values | 71 / 131 Hz (MOT_L 142, MOT_R 0) | 75 / 81 Hz |
| Preset "120 / 100" | 0 / 154 Hz | 92 / 104 Hz |
| README "calibrated" | 0 / 155 Hz | 109 / 102 Hz |
| **Module default** (README, g_NaP 2.70 / 1.33) | | **120 / 100 Hz** |

The repaired viewer, run in a browser with its default noise, gives 76 / 81 Hz with
the start values and 92 / 104 Hz with the preset, so the button label
"MOT~120 / MOS~100" is still off for MOT. A viewer built earlier from this repository
keeps the error until it is rebuilt. The pre-built viewer under Releases (v1.0.0) is
not affected: it contains no circuit model. The Tier 2 code had the same omission and
is repaired too, without changing any result: it applies the synapse only from MOT/MOS
to LPTCs, and the connectome table has no such contacts.

Only g_NaP was refitted, the README's "primary lever" (MOT 1.748 → 2.70, MOS
1.510 → 1.33). The rates are unchanged at a four times smaller step.

## Efference copy in the repaired model

Constant current into MOT and MOS on both sides; shift of mean HSE_R voltage:

| Drive | MOT_R | MOS_R | bidirectional | `lptc_to_mn` | `off` |
|---|---|---|---|---|---|
| +10 nA | 122 → 140 Hz | 102 → 116 Hz | +0.69 mV | 0.00 | 0.00 |
| +60 nA | 122 → 196 Hz | 102 → 165 Hz | +2.17 mV | 0.00 | 0.00 |

- The sign follows the motor neuron: inhibiting MOT hyperpolarises HS.
- `lptc_to_mn` removes only the efference copy. With current into the motor
  neurons, motor rates then differ by at most about 4 Hz. **It is not a clean
  control when HS is inhibited**: the junctions also load HS electrically, and
  without that load -2 nA into HSN, HSE and HSS hyperpolarises HSE by 24 mV
  instead of 4.6 mV and lowers MOT to 105 Hz instead of 119 Hz. `off` also removes
  the visual drive through the junctions and lowers MOS to 92 Hz.
- Raising all LPTC-MN junctions from 0.1 to 0.5 µS lifts the +60 nA shift only to
  3.4 mV, and moves the resting rates to 134 / 124 Hz.
- **The visual direction is weak.** Depolarising HSN, HSE and HSS together by
  6 mV raises MOT by about 3 Hz. Graded chemical release starts at -40 mV, but HS
  rests at -55 mV, so only the gap junctions carry signal. This matters for any
  closed loop.

## Variant without chemical synapses

`gap_junction_params()` drops all chemical synapses (`chemical_synapses=False`).
BIPS then has no effect on the circuit. Without refitting, MOT / MOS rest at
114 / 96 Hz; g_NaP 3.35 / 1.65 restores 120 / 100 Hz. The MOT value lies above the
viewer's input limit of 3.

| Right side | with chemical synapses | gap junctions only |
|---|---|---|
| MOT / MOS at rest | 122 / 101 Hz | 120 / 100 Hz |
| Left-right difference at rest, MOT | about 3 Hz (3 vs 6 contacts) | none |
| +10 nA into all MNs: MOT, MOS | +18, +15 Hz | +18, +17 Hz |
| ... shift of HSE | +0.70 mV | +0.73 mV |
| +60 nA into all MNs: MOT, MOS | +75, +64 Hz | +75, +72 Hz |
| ... shift of HSE | +2.17 mV | +2.28 mV |
| +5 nA into HSN, HSE, HSS (about +6 mV): MOT, MOS | +3, +2 Hz | +3, +3 Hz |
| +20 nA into HSN, HSE, HSS (about +16 mV): MOT, MOS | +9, +8 Hz | +9, +8 Hz |

Once the synapse decays, the chemical synapses change little: rates, efference
copy and visual drive are nearly the same. The variant is simpler and
left-right symmetric, but does not strengthen the weak visual direction.

## Comparison with the preprint

Falt et al. 2026, doi:10.64898/2026.08.11.744090. Values marked ≈ were read off the
figures by eye. `preprint_params()` is the gap-junction-only circuit with the
preprint's relative strengths: seven MOS partners together equal three MOT
partners, so HS-MOT : HS-MOS = 7 : 3 (the viewer uses 1 : 1).

| | Measured | Model (`preprint_params`) |
|---|---|---|
| HS during a fast backward saccade | ≈ -1.1 mV, mean of one example recording (Fig. 5f) | -1.0 mV when MOT drops by 18 Hz and MOS by 22 Hz for 50 ms |
| HS while both MNs are inhibited (GtACR1) | ≈ -1.5 mV against control flies at the end of the light (Fig. 5e) | -1.6 mV with MNs held at -57 mV, -5.9 mV at -65 mV |
| Sign: backward movement, less MN activity | HS hyperpolarises | same |
| VS1-4 efference copy | not recorded, only predicted | about 0.55 times the HS value at +10 nA into all MNs |
| HS response to a moving grating | ≈ +8 / -5 mV (Fig. 4i) | input; +8 mV in HS raises MOT by only 6 Hz |

- **The size of the efference copy is plausible, but does not fix the junction
  strength.** The preprint reports no firing rate and no membrane voltage of MOT
  or MOS (calcium only). A quarter of the strength with MNs at -65 mV gives
  -1.7 mV, as good a match as the present strength at -57 mV.
- **Needed to fix it:** MOT/MOS voltage or spike rate during saccades or GtACR1,
  or a paired recording.
- **Chemical synapses:** in shakB2 flies, HS/VS activation and inhibition no
  longer move the retina in opposite directions, and the OKR is strongly reduced.
  This supports leaving the chemical synapses out.
- **Weak visual direction:** the preprint shows a clear OKR and calcium responses
  in MOT and MOS. Whether +6 Hz would suffice is open.

### Junction strength as a free parameter

There are no recordings of MOT/MOS voltage or spike rate (confirmed by ÉT), so the
absolute strength stays free: `fit_rest_rates(preprint_params(gj_scale))`. Resting
rates are refitted to 120 / 100 Hz at every strength; filter time constants
do not change with the strength. A gj_scale of 1 means 0.2 µS per HS cell.

| gj_scale | HSE when MOT fires 20 Hz slower / faster | MOT, MOS when HS is +8 mV | MOT, MOS when HS is -5 mV | MN voltage that gives -1.5 mV in HSE |
|---|---|---|---|---|
| 0.25 | -0.5 / +0.3 mV | +1, 0 Hz | -1, 0 Hz | -63 mV |
| 0.5 | -0.8 / +0.5 mV | +2, +1 Hz | -2, -1 Hz | -59 mV |
| 1 | -1.3 / +0.8 mV | +6, +3 Hz | -4, -2 Hz | -57 mV |
| 2 | -1.9 / +1.2 mV | +9, +4 Hz | -6, -5 Hz | -56 mV |
| 4 | -2.1 / +1.8 mV | +11, +7 Hz | -9, -6 Hz | -56 mV |
| 8 | no resting state at 120 / 100 Hz found by varying g_NaP alone | | | |

Same current into all four MNs in the first column, so MOS changes too (by 20 to
35 Hz). Rates are resolved to about 1 Hz.

- **Depends on the strength:** size of the efference copy, size of the visual
  drive, and how strongly the MNs must be inhibited to explain Fig. 5e.
- **Does not depend on it:** which cells are coupled (MOT with HS only, MOS with
  HS and VS1-4), the signs, larger HS shifts for slower than for faster MN
  firing, and a visual drive of about 11 Hz at most in this range.
- Every strength from 0.25 to 4 reaches the -1.5 mV of Fig. 5e at some plausible
  MN voltage (last column), so the preprint excludes none of them.

### Control without efference copy: `gj_mode="resting_mn"`

LPTCs see each MN held at its mean resting voltage. The efference copy is gone
(0.00 mV), while HS rest (-54.8 mV), its response to current and the motor rates
stay as in the full circuit. Prefer it to `lptc_to_mn`, which also removes the load.

## Absolute scale is undetermined

Multiplying all capacitances, conductances and currents by one factor changes no
voltage and no spike time (`rescale`, tested). The present numbers imply 1 nF and
an HS input resistance of about 2.4 MΩ without LPTC-MN junctions, while the nominal
`R_in` is 150 MΩ: it enters only as a small extra leak. Matching the nominal R_in
values would need a factor of roughly 1/60 (HS) to 1/110 (MOT), hence about
9-16 pF and LPTC-MN junctions of about 0.9-1.6 nS. Rates and the efference copy
in mV stay the same.

## Assumptions and open decisions

| Item | In the module | Status |
|---|---|---|
| Decaying MN→MN synapse | follows the viewer's comment | repair of a coding error |
| Peak of that synapse | gMax/e per spike, as in the formula | assumption; "gMax = peak" would be e times stronger |
| Rate targets 120 / 100 Hz | from README | recordings not in this repository |
| g_NaP as the fitted parameter | README | assumption; VL, gK or bias would also work |
| BIPS and H2 = README MOT values | kept from viewer | assumption, no data |
| Gap junction strengths 0.05 / 0.1 | kept from viewer; 7 : 3 in `preprint_params` | ratio from preprint, absolute strength is an assumption |
| Absolute scale | 1 nF kept | open; needs measured Cm or R_in |
| Size of the efference copy | result, not fitted | plausible against the preprint, see above |
