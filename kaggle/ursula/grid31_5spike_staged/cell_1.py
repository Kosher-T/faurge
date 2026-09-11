# ══════════════════════════════════════════════════════════════════════════════
# LTAS 512 — GRID31-5SPIKE-STAGED: 5 bells, stacking-capped, staged
# ══════════════════════════════════════════════════════════════════════════════
# The count that killed tuples (gain 1.178 FAIL) and floored the first grid
# attempt (1.085 FAIL), retried with both lessons applied: (1) STACKING CAP —
# same-sign pileups past ±20 dB per band are resampled (the +25.3 dB observed
# in the failed run broke the ±24 label map; no real mic is 25 dB off
# anywhere); (2) STAGED curriculum S1 wide → S2 adjacent → S3 overlap, same
# floors as the 2-bell walk-up. HOT_W=3 locked (v2 verdict: 6 buys hot bin
# with body+loop losses). Init from the v2 best (same ruler, same 31D head).
# Bars: gain 0.5 val-only, loop 60 — but the 67.5 ceiling was measured on
# 2-bell data; cell_8 T1 re-measures it here, and if the 5-bell ceiling lands
# below 60 the BAR moves, not the model.

import torch
import numpy as np
from pathlib import Path

# ── What are we doing? ───────────────────────────────────────────────────────
N_CLIPS = 10
CLIPS_PER_GENDER = 5
N_BELLS = 5
# Curriculum stages: (name, min-sep floor in GRID STEPS, new samples TOTAL).
# Floors derive from the grid so the doc can't drift from the code: step =
# log2(12000/100)/30 ≈ 0.2302 oct. S1 wide ≈1.38 oct, S2 adjacent ≈0.23 oct
# (neighbors may touch), S3 floor 0.0 (full overlap + cancellation allowed).
# S1 floor feasibility: 4 gaps × 1.38 = 5.5 ≤ 6.9 oct range — tight but open.
# 5 bells × ±12 dB COULD stack to ±60 — the stacking cap (below) exists
# because the failed run proved they do (+25.3 dB observed).
STAGE_STEPS = [6, 1, 0]
STAGE_NEW_TOTAL = [3000, 9000, 20000]  # cumulative training sets: 3K → 12K → 32K
STAGE_NAMES = ["wide", "adjacent", "overlap"]
# Stacking cap (THE 5-bell data fix): resample any bell set whose grid label
# peaks past ±STACK_CAP_DB on any band. 20 keeps 4 dB of margin inside the
# ±24 label map and stays honest to the product (no mic needs >20 dB anywhere).
# Best-effort with audit: the sampler keeps the least-stacked of CAP_TRIES
# draws, cell_5 reports the overflow rate per stage. Fingerprinted (cell_5).
STACK_CAP_DB = 20.0
CAP_TRIES = 200
# Gender oversample folded into every stage at the old ratio (400/2400 = 1/6):
# that fraction of each stage's samples draws bell 1 from the gender range.
GENDER_FRAC = 1 / 6

# ── Fixed output grid: 31 band centers, log-spaced over vocal range ──────────
# 6.9 oct / 30 intervals = 0.23 oct spacing → worst peak-pick err 0.115 oct
# ≈ 3.5% log, inside the 5% bar. Closed-loop never peak-picks anyway.
GRID_N = 31
GRID_FMIN_HZ = 100.0
GRID_FMAX_HZ = 12000.0
# Labels are dB sums normalized by the PLUGIN's own gain limits (fixed map,
# no data-dependent label normalizer to carry): norm = (db + 24) / 48.
GRID_DB_RANGE = (-24.0, 24.0)

PLUGIN_DIR = Path('/kaggle/usr/lib/notebooks/itorousa')

# ── EQ degradation (vocal-range) ─────────────────────────────────────────────
EQ_FIXED_Q = 1.0
EQ_GAIN_RANGE_DB = (-12.0, 12.0)
# Bells weaker than this are unanswerable: autopsy 2026-09-03 showed |gain|<1dB
# → 35% freq err (8.2% of data), while |gain|≥2dB counterfactual → 2.76% PASS.
# Principle 2 corollary: "visible" means |gain| >= 2 dB for Q=1 bells.
EQ_GAIN_MIN_ABS_DB = 2.0
EQ_FREQ_MIN_HZ = 100.0
EQ_FREQ_MAX_HZ = 12000.0
MALE_FREQ_RANGE = (70.0, 350.0)
FEMALE_FREQ_RANGE = (5000.0, 10000.0)

# ── Audio ─────────────────────────────────────────────────────────────────────
SR = 48000
CLIP_SEC = 5.0
CLIP_SAMPLES = int(SR * CLIP_SEC)

# ── Metrics — 529D nuclear ───────────────────────────────────────────────────
METRIC_DIM = 529
LTAS_DIM = 512
LTAS_LOG_SPACED = True
BARK_LOW_HZ = 20.0
BARK_HIGH_HZ = 20000.0
FFT_SIZE = 4096
HOP_SIZE = 1024
HZ_FEATURE_INDICES = [67 + 448, 68 + 448, 71 + 448]  # [515, 516, 519]

# ── Data resume/skip (Principle 10) ───────────────────────────────────────────
PARTIAL_DATASET_PATH = None  # e.g. Path('/kaggle/input/ltas512-grid31-5spike-staged-partial/data.npz')
COMPLETE_DATASET_PATH = None  # fresh 32K gen expected (~1h CPU); wire shard dir / finished file on resume

# ── Label normalization ───────────────────────────────────────────────────────
# normalize_grid_db / denormalize_grid_db live in cell_4 (fixed plugin-range map).
PARAM_DIM = GRID_N  # 31, one gain per fixed band; Q arrives later (see header)
FREQ_LOG_MIN = float(np.log10(EQ_FREQ_MIN_HZ))
FREQ_LOG_MAX = float(np.log10(EQ_FREQ_MAX_HZ))

def normalize_freq(f):
    return (np.log10(np.clip(f, 1e-6, None)) - FREQ_LOG_MIN) / (FREQ_LOG_MAX - FREQ_LOG_MIN)

def denormalize_freq(fn):
    return 10 ** (fn * (FREQ_LOG_MAX - FREQ_LOG_MIN) + FREQ_LOG_MIN)

def normalize_gain_db(g):
    return (g - EQ_GAIN_RANGE_DB[0]) / (EQ_GAIN_RANGE_DB[1] - EQ_GAIN_RANGE_DB[0])

def denormalize_gain_db(gn):
    return gn * (EQ_GAIN_RANGE_DB[1] - EQ_GAIN_RANGE_DB[0]) + EQ_GAIN_RANGE_DB[0]

# ── Training ──────────────────────────────────────────────────────────────────
BATCH_SIZE = 64
LR = 3e-4
EPOCHS = 400
PATIENCE = 30
TRAIN_SPLIT = 0.8
# 512-wide fresh (hot-band underfit at 256: |label|>=8 dB sat at 1.29 err
# with zero train/val gap — capacity, not data). Shapes change so no trunk
# transfer; Principle 4 blesses fresh training here.
HIDDEN_DIM = 512
# Worst-prediction focus (hard-example mining): fraction of batch values the
# loss averages, keeping the largest errors. 1.0 = plain mean.
# TRIED 2026-09-08 at 0.5: neutral-to-negative (val 0.265→0.289, loop
# 68.40→67.59, median worse too). The hard cutoff discards half the gradient
# for no gain — stays OFF. Revert point if ever revisited: same data, cell_6.
TOPK_FRAC = 1.0
# Hot-band loss weight: per-value weight
#   w = 1 + HOT_W * |true_dB| / 24
# so ±24 dB bands get (1+HOT_W)× gradient. V2 verdict (3 vs 6 on 2 bells):
# 3 is the lock — 6 bought the hot bin (0.749→0.65) with body (0.256→0.277)
# and loop (63.90→62.72) losses. Weighting by TRUE labels (not by error,
# unlike TOPK) tells the net hot bands matter without discarding gradient.
# HOT_W=0 recovers plain mean (ablation switch). Validation stays unweighted
# L1: the bar is MAE, and the weight must not move the goalposts.
HOT_W = 3.0
# Render lab (cell_8 T5): taps × edge-mode grid searched on TRUE labels.
# Edge 'clamp' = current method (flat shelf outside 100 Hz–12 kHz);
# 'extrapolate' = pure PCHIP slope continued, safety-capped at ±30 dB (steep
# end slopes can run wild — the cap keeps firwin2 honest). T5 picks the
# winner; the locked gate render changes only if extrapolate wins cleanly.
FIR_LAB_TAPS = [2047, 4095, 8191]
FIR_LAB_EDGES = ['clamp', 'extrapolate']
FIR_LAB_N_PER_STAGE = 16  # 48 true-label samples total — keeps T5 ≈6 min

# ── Reproducibility ───────────────────────────────────────────────────────────
# Without this, train/val split + init + shuffle differ every run and a
# borderline model flips pass/fail on noise (seen: 4.40% vs 5.16% same config).
RNG_SEED = 42

# ── Pass criteria ─────────────────────────────────────────────────────────────
# No freq bar anymore — there are no freq outputs. Per-band gain MAE (pooled,
# val-only) plus the product truth: closed-loop % closer on re-synthesized
# held-out samples, SINGLE pass (pass 2 tried and rejected — see cell_6).
# Bar 60, re-based 2026-09-10 against the MEASURED true-label ceiling 67.5%
# (cell_8): the old 70 sat above what perfect predictions score, so no model
# could pass it in principle. 60 holds ~7 pts of margin under the ceiling.
PASS_GAIN_MAE_DB = 0.5
PASS_CLOSELOOP_PCT = 60.0
CLOSELOOP_N = 200

# ── Repair decode (peak-pick the predicted shape into inverse bells) ─────────
# Searched locally against the real plugin (20 random 5-bell degradations):
# Q=1.4 wins everywhere (narrower bells re-pile less — the skirts again);
# threshold is in the noise (0.3–1.0 all ≈equal); sub-band interpolation
# does nothing; ridge dense-solve loses. Biquad loop kept as diagnostic.
DECODE_THRESH_DB = 0.5
DECODE_Q = 1.4

# ── FIR render (the mountain sketch as an algorithm) ─────────────────────────
# PCHIP spline through the 31 predicted gains (exactly the graphic-EQ-display
# paradigm — no bells, no Q anywhere) realized with firwin2. Measured locally:
# 99.9% closer with true labels (peak-pick: 68.8%), 88% with net-like noise
# (peak-pick: ~63%). This is the PRIMARY gate — it measures what the net
# controls (shape right?), while the biquad loop measures rendering limits.
CLOSELOOP_FIR_TAPS = 4095

# ── Pretrained — v2 best model (same ruler AND same 31D head) ──────────────
# One dataset to upload: 'ur-grid31-2spike-v2' containing best_model.pt
# (val 0.256 dB, FIR 63.9%). Fresh data here (5 bells ≠ 2 bells), so this is
# a curriculum step, not an ablation: the v2 weights already read 2-bell
# shapes, S1 teaches the 5-bell kind. Normalizer refits on S1 and freezes
# (honest curriculum — never sees future stats).
PRETRAINED_DIR = Path('/kaggle/input/notebooks/itorousa/ur-grid31-2spike-v2')
PRETRAINED_MODEL_PATH = PRETRAINED_DIR / 'best_model.pt'
PRETRAINED_NORMALIZER_PATH = None  # unused here — normalizer fits on S1 (see cell_5)

# ── Paths ─────────────────────────────────────────────────────────────────────
INPUT = Path('/kaggle/input')
PRISTINE = INPUT / 'notebooks/itorousa/daps-pristine'
OUTPUT = Path('/kaggle/working')
STEP_DIR = OUTPUT / 'ltas512_grid31_5spike_staged'
CHECKPOINT_DIR = STEP_DIR / 'checkpoints'
DATA_DIR = STEP_DIR / 'data'
MODEL_PATH = CHECKPOINT_DIR / 'best_model.pt'
STEP_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    print("No GPU — using CPU")
print(f"Device: {device}")

# Stage floors in octaves, derived from the grid (see STAGE_STEPS above).
_GRID_STEP_OCT = float(np.log2(GRID_FMAX_HZ / GRID_FMIN_HZ) / (GRID_N - 1))
STAGE_MIN_SEP_OCT = [s * _GRID_STEP_OCT for s in STAGE_STEPS]
STAGE_PER_CLIP = [n // N_CLIPS for n in STAGE_NEW_TOTAL]
assert sum(STAGE_NEW_TOTAL) == sum(n * N_CLIPS for n in STAGE_PER_CLIP), "stage totals must split evenly over clips"
# Per-stage gain bars (lenient early, real bar at the end); the loop gates
# only the final stage. A missed stage gate STOPS the chain — no point
# teaching overlap to a model that failed adjacency.
# Stage gates, lenient early (5 bells is the hard count; S1 wide at 5 bells is
# still harder than S1 wide at 2). A miss stops the chain (cell_6).
STAGE_PASS_GAIN_DB = [0.4, 0.5, PASS_GAIN_MAE_DB]

total = sum(STAGE_NEW_TOTAL)
print(f"\nLTAS 512 — GRID31-5SPIKE-STAGED: 529D → {GRID_N} fixed-band gains ({N_BELLS} bells, 3 stages, HOT_W={HOT_W}, cap ±{STACK_CAP_DB:.0f}dB)")
print(f"Input:  529D degraded (512 log-spaced + 17), same-clip")
print(f"Output: {GRID_N} dims, band gain dB via plugin-range map (no freq outputs)")
print(f"Degradation: EQ (freq {EQ_FREQ_MIN_HZ:.0f}-{EQ_FREQ_MAX_HZ:.0f} Hz, gain {EQ_GAIN_RANGE_DB}, Q={EQ_FIXED_Q})")
print(f"Clips: {N_CLIPS} ({CLIPS_PER_GENDER}m + {CLIPS_PER_GENDER}f)")
for k, (name, floor, n_new) in enumerate(zip(STAGE_NAMES, STAGE_MIN_SEP_OCT, STAGE_NEW_TOTAL)):
    cum = sum(STAGE_NEW_TOTAL[:k + 1])
    print(f"  S{k+1} {name}: floor {floor:.4f} oct, +{n_new:,} new → trains on {cum:,} (bar {STAGE_PASS_GAIN_DB[k]} dB)")
print(f"Total samples: {total:,}")
print(f"Pretrained: {PRETRAINED_MODEL_PATH}")
print(f"Data resume: PARTIAL={PARTIAL_DATASET_PATH}  COMPLETE={COMPLETE_DATASET_PATH}")
