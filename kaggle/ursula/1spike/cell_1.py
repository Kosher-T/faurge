# ══════════════════════════════════════════════════════════════════════════════
# LTAS 512 — 1-SPIKE: 529D → (freq, gain)
# ══════════════════════════════════════════════════════════════════════════════
# First spike school: degraded 529D → single bell (freq, gain).
# Trunk warm-started from LTAS 512 literacy (529D → 529D clean) on the same ruler.

import torch
import numpy as np
from pathlib import Path

# ── What are we doing? ───────────────────────────────────────────────────────
N_CLIPS = 10
CLIPS_PER_GENDER = 5
DEGRADATIONS_PER_CLIP = 1000
OVERSAMPLE_PER_GENDER = 400  # +400 → 1400/clip = 14K total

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
PARTIAL_DATASET_PATH = None  # e.g. Path('/kaggle/input/ltas512-1spike-partial/data.npz')
COMPLETE_DATASET_PATH = None  # e.g. Path('/kaggle/input/ltas512-1spike-complete/data.npz')

# ── Label normalization ───────────────────────────────────────────────────────
PARAM_DIM = 2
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
HIDDEN_DIM = 256

# ── Reproducibility ───────────────────────────────────────────────────────────
# Without this, train/val split + init + shuffle differ every run and a
# borderline model flips pass/fail on noise (seen: 4.40% vs 5.16% same config).
RNG_SEED = 42

# ── Pass criteria (as in Step 3a) ─────────────────────────────────────────────
PASS_FREQ_LOG_PCT = 5.0
PASS_GAIN_MAE_DB = 0.5

# ── Pretrained — LTAS 512 literacy trunk ─────────────────────────────────────
PRETRAINED_DIR = Path('/kaggle/input/notebooks/itorousa/ur-ltas512')
PRETRAINED_MODEL_PATH = PRETRAINED_DIR / 'ltas512/checkpoints/best_model.pt'
PRETRAINED_NORMALIZER_PATH = PRETRAINED_DIR / 'ltas512/data/normalizer.json'

# ── Paths ─────────────────────────────────────────────────────────────────────
INPUT = Path('/kaggle/input')
PRISTINE = INPUT / 'notebooks/itorousa/daps-pristine'
OUTPUT = Path('/kaggle/working')
STEP_DIR = OUTPUT / 'ltas512_1spike'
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
print(f"\nLTAS 512 — 1-SPIKE: 529D → (freq, gain)")
print(f"Input:  529D degraded (512 log-spaced + 17)")
print(f"Output: 2 dims (freq log-norm, gain min-max)")
print(f"Degradation: EQ (freq {EQ_FREQ_MIN_HZ:.0f}-{EQ_FREQ_MAX_HZ:.0f} Hz, gain {EQ_GAIN_RANGE_DB}, Q={EQ_FIXED_Q})")
print(f"Clips: {N_CLIPS} ({CLIPS_PER_GENDER}m + {CLIPS_PER_GENDER}f)")
print(f"Total samples: {total:,}")
print(f"Pretrained: {PRETRAINED_MODEL_PATH}")
print(f"Data resume: PARTIAL={PARTIAL_DATASET_PATH}  COMPLETE={COMPLETE_DATASET_PATH}")
