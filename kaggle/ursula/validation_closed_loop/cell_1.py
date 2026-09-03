# ══════════════════════════════════════════════════════════════════════════════
# Validation — Closed-Loop Repair (Step 3b fixed 2 bells)
# ══════════════════════════════════════════════════════════════════════════════
# Does the inversion actually fix audio? For each held-out degraded clip:
#   degraded --3b predicts (f1,g1,f2,g2)--> apply inverse EQ (-g1,-g2) --> repaired
# Then re-extract 81D and compare: repaired-vs-clean should be much closer than
# degraded-vs-clean. No new training.

import torch
import numpy as np
from pathlib import Path

# ── Degradation bands (must match Step 3b) ────────────────────────────────────
EQ_FIXED_Q = 1.0
EQ_GAIN_RANGE_DB = (-12.0, 12.0)
EQ_FREQ_MIN_HZ = 100.0
EQ_FREQ_MAX_HZ = 12000.0
MALE_FREQ_RANGE = (70.0, 350.0)
FEMALE_FREQ_RANGE = (5000.0, 10000.0)
MIN_SEP_OCT = 3.0
MIN_SEP_RATIO = 2 ** MIN_SEP_OCT
MAX_BELLS = 2

# ── Audio ─────────────────────────────────────────────────────────────────────
SR = 48000
CLIP_SEC = 5.0
CLIP_SAMPLES = int(SR * CLIP_SEC)

# ── Metrics ───────────────────────────────────────────────────────────────────
METRIC_DIM = 81
LTAS_DIM = 64
BARK_LOW_HZ = 20.0
BARK_HIGH_HZ = 20000.0
FFT_SIZE = 4096
HOP_SIZE = 1024
HIDDEN_DIM = 128

# ── Label normalization (must match Step 3b) ──────────────────────────────────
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

# ── Paths ─────────────────────────────────────────────────────────────────────
PLUGIN_DIR = Path('/kaggle/usr/lib/notebooks/itorousa')
PRETRAINED_DIR = Path('/kaggle/input/notebooks/itorousa/ur-step-3b')
PRETRAINED_MODEL_PATH = PRETRAINED_DIR / 'step_3b/checkpoints/best_model.pt'
PRETRAINED_NORMALIZER_PATH = PRETRAINED_DIR / 'step_3b/data/normalizer.json'
INPUT = Path('/kaggle/input')
PRISTINE = INPUT / 'notebooks/itorousa/daps-pristine'
OUTPUT = Path('/kaggle/working')
STEP_DIR = OUTPUT / 'validation_closed_loop'
STEP_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    print("No GPU — using CPU")
print(f"Device: {device}")
print(f"\nValidation: closed-loop repair for fixed 2 bells (3.0 oct)")
print(f"Model: {PRETRAINED_MODEL_PATH}")
print(f"Normalizer: {PRETRAINED_NORMALIZER_PATH}")
