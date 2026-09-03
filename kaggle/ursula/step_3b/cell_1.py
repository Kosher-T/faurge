# ══════════════════════════════════════════════════════════════════════════════
# Step 3b — Fixed 2 Bells EQ Parameter Inversion: Setup
# ══════════════════════════════════════════════════════════════════════════════
# Series prediction, fixed count: degraded 81D → 2×(freq, gain) sorted low→high.
# No sparsity / count head — every sample has exactly 2 bells, min 0.5 octave
# apart (log spacing matches Q=1 bell width scaling; 300 Hz linear merged high
# bells). Vocal-range bands + gender oversampling carried from Step 3a v2.
#
# Trunk warm-started from Step 3a (single-bell param inversion).

import torch
import numpy as np
from pathlib import Path

# ── What are we doing? ───────────────────────────────────────────────────────
N_CLIPS = 10
CLIPS_PER_GENDER = 5
DEGRADATIONS_PER_CLIP = 3000
OVERSAMPLE_PER_GENDER = 400  # +400 gender-specific → 3400/clip = 34K total

# Plugin paths (Kaggle cloud)
PLUGIN_DIR = Path('/kaggle/usr/lib/notebooks/itorousa')

# ── EQ degradation ───────────────────────────────────────────────────────────
EQ_FIXED_Q = 1.0
EQ_GAIN_RANGE_DB = (-12.0, 12.0)
EQ_FREQ_MIN_HZ = 100.0
EQ_FREQ_MAX_HZ = 12000.0
MALE_FREQ_RANGE = (70.0, 350.0)
FEMALE_FREQ_RANGE = (5000.0, 10000.0)
MIN_SEP_OCT = 3.0           # easy-mode ablation: prove 2-bell decomposition at
                            # guaranteed-resolvable separation, then walk down
MIN_SEP_RATIO = 2 ** MIN_SEP_OCT  # = 8.0
MAX_BELLS = 2                # fixed

# ── Audio ─────────────────────────────────────────────────────────────────────
SR = 48000
CLIP_SEC = 5.0
CLIP_SAMPLES = int(SR * CLIP_SEC)

# ── Metrics (input space) ─────────────────────────────────────────────────────
METRIC_DIM = 81
LTAS_DIM = 64
BARK_LOW_HZ = 20.0
BARK_HIGH_HZ = 20000.0
FFT_SIZE = 4096
HOP_SIZE = 1024

# ── Label normalization ───────────────────────────────────────────────────────
# Output: 2 slots × (freq_norm, gain_norm) = 4 dims, slots sorted low→high.
PARAM_DIM = 4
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
HIDDEN_DIM = 128

# ── Pass criteria ─────────────────────────────────────────────────────────────
PASS_FREQ_LOG_PCT = 5.0
PASS_GAIN_MAE_DB = 0.5

# ── Pretrained artifacts ─────────────────────────────────────────────────────
PRETRAINED_DIR = Path('/kaggle/input/notebooks/itorousa/ur-step-3a')
PRETRAINED_MODEL_PATH = PRETRAINED_DIR / 'step_3a/checkpoints/best_model.pt'
PRETRAINED_NORMALIZER_PATH = Path('/kaggle/input/datasets/itorousa/ur-step-2c-data/normalizer.json')

# ── Paths ─────────────────────────────────────────────────────────────────────
INPUT = Path('/kaggle/input')
PRISTINE = INPUT / 'notebooks/itorousa/daps-pristine'
OUTPUT = Path('/kaggle/working')
STEP_DIR = OUTPUT / 'step_3b'
CHECKPOINT_DIR = STEP_DIR / 'checkpoints'
DATA_DIR = STEP_DIR / 'data'
MODEL_PATH = CHECKPOINT_DIR / 'best_model.pt'
STEP_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# ── Device ────────────────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    print("No GPU — using CPU")
print(f"Device: {device}")

# ── Summary ───────────────────────────────────────────────────────────────────
total = N_CLIPS * (DEGRADATIONS_PER_CLIP + OVERSAMPLE_PER_GENDER)
print(f"\nStep 3b: Fixed 2 Bells EQ Parameter Inversion")
print(f"Input:  81D degraded metrics (normalized with step_2c normalizer)")
print(f"Output: {MAX_BELLS} slots × (freq, gain) = {PARAM_DIM} dims, sorted low→high")
print(f"Degradation: {MAX_BELLS} bells fixed, freq {EQ_FREQ_MIN_HZ:.0f}-{EQ_FREQ_MAX_HZ:.0f} Hz, "
      f"gain {EQ_GAIN_RANGE_DB}, Q={EQ_FIXED_Q}, min sep {MIN_SEP_OCT} oct (×{MIN_SEP_RATIO:.3f})")
print(f"Male oversample: {MALE_FREQ_RANGE[0]:.0f}-{MALE_FREQ_RANGE[1]:.0f} Hz  "
      f"| Female: {FEMALE_FREQ_RANGE[0]:.0f}-{FEMALE_FREQ_RANGE[1]:.0f} Hz")
print(f"Clips: {N_CLIPS} ({CLIPS_PER_GENDER}m + {CLIPS_PER_GENDER}f)")
print(f"Samples/clip: {DEGRADATIONS_PER_CLIP} base + {OVERSAMPLE_PER_GENDER} gender-specific = "
      f"{DEGRADATIONS_PER_CLIP + OVERSAMPLE_PER_GENDER}")
print(f"Total samples: {total:,}")
print(f"Pretrained model: {PRETRAINED_MODEL_PATH}")
print(f"Pretrained normalizer: {PRETRAINED_NORMALIZER_PATH}")
print(f"Pass: freq log-err <= {PASS_FREQ_LOG_PCT}%  AND  gain MAE <= {PASS_GAIN_MAE_DB} dB")
