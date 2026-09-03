# ══════════════════════════════════════════════════════════════════════════════
# Step 3a — Single-Bell EQ Parameter Inversion: Setup
# ══════════════════════════════════════════════════════════════════════════════
# Ursula's core job: given DEGRADED metrics only (81D), name the plugin settings
# that were applied — (freq_hz, gain_db) of one bell. The bell leaves a visible
# peak/notch in the degraded LTAS, so the parameters are recoverable without
# knowing the clean reference.
#
# Trunk is warm-started from Step 2c (metric literacy); output head is fresh.

import torch
import numpy as np
from pathlib import Path

# ── What are we doing? ───────────────────────────────────────────────────────
N_CLIPS = 10
CLIPS_PER_GENDER = 5
DEGRADATIONS_PER_CLIP = 1000

# Plugin paths (Kaggle cloud)
PLUGIN_DIR = Path('/kaggle/usr/lib/notebooks/itorousa')

# ── EQ degradation (MUST match step_2c so normalizer stays valid) ────────────
EQ_FIXED_Q = 1.0
EQ_GAIN_RANGE_DB = (-12.0, 12.0)
EQ_FREQ_MIN_HZ = 100.0      # narrowed from 20 Hz — below ~100 Hz the 64-band LTAS
EQ_FREQ_MAX_HZ = 12000.0    # is ~300 Hz/band and can't resolve position

# ── Vocal-range oversampling ───────────────────────────────────────────────────
# Male voices: fundamental + first harmonic live in 70–350 Hz — the signature of
# mic-matching for male speakers. Female voices: sibilance lives 5–10 kHz.
# Concentrate training signal there; base range applies to everyone equally.
MALE_FREQ_RANGE = (70.0, 350.0)
FEMALE_FREQ_RANGE = (5000.0, 10000.0)
OVERSAMPLE_PER_GENDER = 400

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
PARAM_DIM = 2  # (freq_norm, gain_norm)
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
EPOCHS = 200
PATIENCE = 30
TRAIN_SPLIT = 0.8
HIDDEN_DIM = 128

# ── Pass criteria ─────────────────────────────────────────────────────────────
# Freq: mean |log10(pred/true)| x100 <= 5  (~x1.12 ratio, ~1/6 octave)
PASS_FREQ_LOG_PCT = 5.0
# Gain: MAE <= 0.5 dB
PASS_GAIN_MAE_DB = 0.5

# ── Pretrained artifacts from Step 2c (model + normalizer are a matched pair) ─
PRETRAINED_DIR = Path('/kaggle/input/notebooks/itorousa/ur-step-2c')
PRETRAINED_MODEL_PATH = PRETRAINED_DIR / 'step_2c/checkpoints/best_model.pt'
PRETRAINED_NORMALIZER_PATH = PRETRAINED_DIR / 'step_2c/data/normalizer.json'

# ── Paths ─────────────────────────────────────────────────────────────────────
INPUT = Path('/kaggle/input')
PRISTINE = INPUT / 'notebooks/itorousa/daps-pristine'
OUTPUT = Path('/kaggle/working')
STEP_DIR = OUTPUT / 'step_3a'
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
print(f"\nStep 3a: Single-Bell EQ Parameter Inversion (vocal-range optimized)")
print(f"Input:  81D degraded metrics (normalized with step_2c normalizer)")
print(f"Output: 2 params (freq log-norm, gain min-max)")
print(f"Degradation: EQ (freq {EQ_FREQ_MIN_HZ}-{EQ_FREQ_MAX_HZ} Hz, gain {EQ_GAIN_RANGE_DB}, Q={EQ_FIXED_Q})")
print(f"Male clips oversample: {MALE_FREQ_RANGE[0]:.0f}-{MALE_FREQ_RANGE[1]:.0f} Hz  "
      f"| Female clips oversample: {FEMALE_FREQ_RANGE[0]:.0f}-{FEMALE_FREQ_RANGE[1]:.0f} Hz")
print(f"Clips: {N_CLIPS} ({CLIPS_PER_GENDER}m + {CLIPS_PER_GENDER}f)")
print(f"Samples/clip: {DEGRADATIONS_PER_CLIP} base + {OVERSAMPLE_PER_GENDER} gender-specific = {DEGRADATIONS_PER_CLIP + OVERSAMPLE_PER_GENDER}")
print(f"Total samples: {total:,}")
print(f"Pretrained model: {PRETRAINED_MODEL_PATH}")
print(f"Pretrained normalizer: {PRETRAINED_NORMALIZER_PATH}")
print(f"Pass: freq log-err <= {PASS_FREQ_LOG_PCT}%  AND  gain MAE <= {PASS_GAIN_MAE_DB} dB")
