# ══════════════════════════════════════════════════════════════════════════════
# LTAS 512 — Nuclear Eyes: 529D Metric Literacy (vocal-range)
# ══════════════════════════════════════════════════════════════════════════════
# Jump once to 512 log-spaced LTAS (~5 Hz at 100 Hz / ~200 Hz at 10 kHz)
# instead of walking 64→128→256→512. One literacy at this width proves the
# ruler, then 1→2→5→10→20 bells on the same metric.
#
# STRICT CURRICULUM: same-clip pairs only (mic only, no speaker variation).

import torch
import numpy as np
from pathlib import Path

# ── What are we doing? ───────────────────────────────────────────────────────
N_CLIPS = 10
CLIPS_PER_GENDER = 5
DEGRADATIONS_PER_CLIP = 1000
OVERSAMPLE_PER_GENDER = 400  # +400 gender-specific → 1400/clip = 14K total

# Plugin paths (Kaggle cloud)
PLUGIN_DIR = Path('/kaggle/usr/lib/notebooks/itorousa')

# ── EQ degradation (vocal-range, as in Step 3a v2) ───────────────────────────
EQ_FIXED_Q = 1.0
EQ_GAIN_RANGE_DB = (-12.0, 12.0)
EQ_FREQ_MIN_HZ = 100.0
EQ_FREQ_MAX_HZ = 12000.0
MALE_FREQ_RANGE = (70.0, 350.0)
FEMALE_FREQ_RANGE = (5000.0, 10000.0)

# ── Audio ─────────────────────────────────────────────────────────────────────
SR = 48000
CLIP_SEC = 5.0
CLIP_SAMPLES = int(SR * CLIP_SEC)

# ── Metrics — 529D nuclear ───────────────────────────────────────────────────
# LTAS 512 log-spaced replaces LTAS 64 linear. Other blocks unchanged.
# Total: 512 + 3 (LUFS/Crest/ZCR) + 8 (Tier1 spectral) + 5 (band ratios) + 1 (RMS) = 529D
METRIC_DIM = 529
LTAS_DIM = 512
LTAS_LOG_SPACED = True
BARK_LOW_HZ = 20.0
BARK_HIGH_HZ = 20000.0
FFT_SIZE = 4096
HOP_SIZE = 1024

# Hz-scale features get log1p before min-max (same indices shifted by +448)
# Old 81D: Centroid 67, Bandwidth 68, Rolloff 71
# New 529D: LTAS occupies 0:512, so those shift by 512-64 = 448
HZ_FEATURE_INDICES = [67 + 448, 68 + 448, 71 + 448]  # [515, 516, 519]

# ── Data resume/skip (Principle 10) ───────────────────────────────────────────
# You wire these via /kaggle/input when you have a partial or complete dataset.
# Leave at None for normal generation with per-clip checkpointing.
PARTIAL_DATASET_PATH = None  # e.g. Path('/kaggle/input/ursula-ltas512-partial/data.npz')
COMPLETE_DATASET_PATH = None  # e.g. Path('/kaggle/input/ursula-ltas512-complete/data.npz')

# ── Training ──────────────────────────────────────────────────────────────────
BATCH_SIZE = 64
LR = 3e-4
EPOCHS = 400
PATIENCE = 30
TRAIN_SPLIT = 0.8
HIDDEN_DIM = 256  # wider to handle 529D input (was 128 for 81D)

# ── Pretrained — NONE for this branch ────────────────────────────────────────
# 81D trunk can't transfer to 529D (input LayerNorm mismatch). Fresh training.
# The next steps (1→20 bells) will warm-start from THIS checkpoint.
PRETRAINED_PATH = None

# ── Paths ─────────────────────────────────────────────────────────────────────
INPUT = Path('/kaggle/input')
PRISTINE = INPUT / 'notebooks/itorousa/daps-pristine'
OUTPUT = Path('/kaggle/working')
STEP_DIR = OUTPUT / 'ltas512'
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
print(f"\nLTAS 512 — 529D Metric Literacy (vocal-range, same-clip)")
print(f"Input:  529D degraded metrics (512 LTAS log-spaced + 17 other)")
print(f"Output: 529D clean metrics")
print(f"Degradation: EQ (freq {EQ_FREQ_MIN_HZ:.0f}-{EQ_FREQ_MAX_HZ:.0f} Hz, gain {EQ_GAIN_RANGE_DB}, Q={EQ_FIXED_Q})")
print(f"Male oversample: {MALE_FREQ_RANGE[0]:.0f}-{MALE_FREQ_RANGE[1]:.0f} Hz  "
      f"| Female: {FEMALE_FREQ_RANGE[0]:.0f}-{FEMALE_FREQ_RANGE[1]:.0f} Hz")
print(f"Clips: {N_CLIPS} ({CLIPS_PER_GENDER}m + {CLIPS_PER_GENDER}f)")
print(f"Total samples: {total:,}")
print(f"Hidden: {HIDDEN_DIM}, EPOCHS: {EPOCHS}")
print(f"Data resume: PARTIAL={PARTIAL_DATASET_PATH}  COMPLETE={COMPLETE_DATASET_PATH}")
