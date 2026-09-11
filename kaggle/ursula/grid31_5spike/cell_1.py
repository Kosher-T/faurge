# ══════════════════════════════════════════════════════════════════════════════
# LTAS 512 — GRID31-5SPIKE: 529D → 31 fixed-band gains, FIVE bells
# ══════════════════════════════════════════════════════════════════════════════
# Walk-up from the passed 2-bell grid (0.240 dB / FIRp2 72.56%): five bells,
# NATURAL spacing, no separation floor. Floors were a tuple-crutch (keep
# regressands apart for sorting); grid labels are sums either way, so the
# floor buys nothing here. Trunk AND head transfer whole from grid31_2spike
# (same 31D output — second full transfer in the lineage). This is the count
# that killed the tuple formulation (gain 1.178 dB FAIL); same data scale as
# 5spike so the formulation, not the data, takes the credit or the blame.

import torch
import numpy as np
from pathlib import Path

# ── What are we doing? ───────────────────────────────────────────────────────
N_CLIPS = 10
CLIPS_PER_GENDER = 5
N_BELLS = 5
MIN_SEP_OCT = 0.0  # no floor: grid labels sum at any spacing (tuple-crutch retired)
DEGRADATIONS_PER_CLIP = 3000
OVERSAMPLE_PER_GENDER = 1000  # +1000 → 4000/clip = 40K total (5spike scale, plus headroom for overlap)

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
PARTIAL_DATASET_PATH = None  # e.g. Path('/kaggle/input/ltas512-grid31-5spike-partial/data.npz')
COMPLETE_DATASET_PATH = None  # e.g. Path('/kaggle/input/ltas512-grid31-5spike-complete/data.npz')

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

# ── Reproducibility ───────────────────────────────────────────────────────────
# Without this, train/val split + init + shuffle differ every run and a
# borderline model flips pass/fail on noise (seen: 4.40% vs 5.16% same config).
RNG_SEED = 42

# ── Pass criteria ─────────────────────────────────────────────────────────────
# No freq bar anymore — there are no freq outputs. Per-band gain MAE (pooled,
# val-only) plus the product truth: closed-loop % closer on re-synthesized
# held-out samples (same ≥70% bar as the validation step).
PASS_GAIN_MAE_DB = 0.5
PASS_CLOSELOOP_PCT = 70.0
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

# ── Pretrained — grid31_2spike WHOLE model (same ruler AND same 31D head) ───
# Fix the slug if your dataset is named differently — needs best_model.pt +
# normalizer.json from the PASSED grid31_2spike run (val 0.240 dB, FIRp2 loop
# 72.56%). Every weight transfers including the head; training is fine-tune.
PRETRAINED_DIR = Path('/kaggle/input/notebooks/itorousa/ur-grid31-2spike')
PRETRAINED_MODEL_PATH = PRETRAINED_DIR / 'ltas512_grid31_2spike/checkpoints/best_model.pt'
PRETRAINED_NORMALIZER_PATH = PRETRAINED_DIR / 'ltas512_grid31_2spike/data/normalizer.json'

# ── Paths ─────────────────────────────────────────────────────────────────────
INPUT = Path('/kaggle/input')
PRISTINE = INPUT / 'notebooks/itorousa/daps-pristine'
OUTPUT = Path('/kaggle/working')
STEP_DIR = OUTPUT / 'ltas512_grid31_5spike'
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

total = N_CLIPS * (DEGRADATIONS_PER_CLIP + OVERSAMPLE_PER_GENDER)
print(f"\nLTAS 512 — GRID31-5SPIKE: 529D → {GRID_N} fixed-band gains ({N_BELLS} bells, natural spacing)")
print(f"Input:  529D degraded (512 log-spaced + 17), same-clip")
print(f"Output: {GRID_N} dims, band gain dB via plugin-range map (no freq outputs)")
print(f"Degradation: EQ (freq {EQ_FREQ_MIN_HZ:.0f}-{EQ_FREQ_MAX_HZ:.0f} Hz, gain {EQ_GAIN_RANGE_DB}, Q={EQ_FIXED_Q})")
print(f"Clips: {N_CLIPS} ({CLIPS_PER_GENDER}m + {CLIPS_PER_GENDER}f)")
print(f"Total samples: {total:,}")
print(f"Pretrained: {PRETRAINED_MODEL_PATH}")
print(f"Data resume: PARTIAL={PARTIAL_DATASET_PATH}  COMPLETE={COMPLETE_DATASET_PATH}")
