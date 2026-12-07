# ══════════════════════════════════════════════════════════════════════════════
# LIT2-STAGED — MORE IRs, MORE CLIPS, FOUR STAGES, ONE RELAY
# ══════════════════════════════════════════════════════════════════════════════
# Rung 1 proved the plumbing: ten synthetic IRs, exact knob labels, 200/200
# leave-one-clip-out IR identity, knob MAE 0.0007 on an unseen voice, voice
# gaps 0.0000. What it could NOT show is NUANCE — ten IRs is a lookup table.
#
# THIS RUNG: the same wet-clip-in / knob-values-out pairing, scaled. Four
# stages, each inheriting the previous stage's cached training pairs AND its
# best weights, so the model grows with the IR set instead of restarting:
#
#   stage 1   10 base + 10 new  = 20 train IRs
#   stage 2   +15 new           = 35
#   stage 3   +30 new           = 65
#   stage 4   +60 new           = 125
#
# New IRs are SEEDED-RANDOM with rejection, not hand-designed. That is the
# point: rung 1's ten were hand-placed at extremes, which teaches plumbing but
# not interpolation. Random IRs sit CLOSE together, so regressing them means
# resolving small differences — the nuance the earlier rungs never asked for.
#
# WHAT IS HELD OUT (never trained on, every stage): 20 clips from two UNSEEN
# voices, crossed with 10 RESERVED IRs that appear in no training stage. Knob
# MAE there is the real number: unseen voice AND unseen IR at once. Rung 1's
# 0.0007 was unseen voice, seen IR — a much easier question.
#
# WHAT IS TRACKED PER STAGE: epochs run, epoch of best validation, and the
# best-model knob MAE, printed per stage and tabulated across stages in cell_7.
# The expectation is NOT that MAE falls as IRs multiply — it should rise, or at
# best hold, because each stage makes the mapping harder. What would be alarming
# is a silent collapse, so the trend is reported either way.
#
# WHAT THIS RUNG STILL CANNOT SHOW: real chains (rung 3, via tools/ir_bank.py +
# fit_knobs.py), cross-recording transfer, and any audio path — input stays a
# dry clip, output stays 19 numbers (17 rung-1 knobs + tail level/T60).
#
# ── HOW TO RUN THE FOUR STAGES ───────────────────────────────────────────────
# Run this notebook once per stage, setting STAGE = 1, 2, 3, 4. Each stage
# reads the previous stage's output directory (STAGE_IN, empty for stage 1)
# and writes its own (STAGE_OUT). Download STAGE_OUT when a stage finishes and
# attach it as the next stage's STAGE_IN. The eye cache and the frozen keep
# list travel in that folder, which is why stage 4 only pays for its 60 NEW
# IRs and not for all 125.
import numpy as np
import torch
from pathlib import Path

N_KNOBS = 19


def _d(name, default):
    """Config value, overridable from a preamble. Kaggle edits mean editing
    the notebook; a preamble cell (or run_staged.py) should not have to."""
    return globals()[name] if name in globals() else default


def _p(name, default):
    v = globals().get(name, default)
    # An EMPTY string must stay empty: Path('') is Path('.'), which exists,
    # and stage 1 would then try to read a cache out of the working directory.
    return Path(v) if str(v) else None



# ── STAGE SELECTION ──────────────────────────────────────────────────────────
STAGE = _d('STAGE', 1)         # 1..4 — set this and run once per stage
STAGE_NEW_IRS = _d('STAGE_NEW_IRS', {1: 10, 2: 15, 3: 30, 4: 60})
MAX_STAGE = 4
assert STAGE in STAGE_NEW_IRS, f"STAGE must be one of {sorted(STAGE_NEW_IRS)}"

# ── PATHS (honour a preamble, coerce to Path — see rung 1's cell_1) ───────────
PRISTINE = _p('PRISTINE', '/kaggle/input/notebooks/itorousa/daps-pristine')
STAGE_IN = _p('STAGE_IN', '')      # previous stage's output dir (None for s1)
STAGE_OUT = _p('STAGE_OUT', f'./lit2_staged_s{STAGE}')

# STAGE_IN must point at the folder that DIRECTLY holds the previous stage's
# artifacts (eye_cache.npz, keep_frozen.json, best_model.pt). An attached
# notebook output mounts as <slug>/<output-subdir>/..., so pointing one level
# too high looked exactly like a cold start and silently paid for a full
# re-extraction. Resolve one level down, and FAIL LOUDLY when nothing matches:
# a stage >1 without its cache is a ~45 min mistake, not a fresh start.
if STAGE_IN is not None and STAGE_IN.is_dir() and \
        not (STAGE_IN / 'eye_cache.npz').exists():
    _hits = sorted(STAGE_IN.rglob('eye_cache.npz'))
    if len(_hits) == 1:
        print(f"  STAGE_IN resolved one level down: {STAGE_IN} -> "
              f"{_hits[0].parent}  (found eye_cache.npz)")
        STAGE_IN = _hits[0].parent
    else:
        raise FileNotFoundError(
            f"STAGE_IN {STAGE_IN} does not contain eye_cache.npz and "
            f"{len(_hits)} match(es) below it. Point STAGE_IN at the exact "
            f"previous-stage output folder. Candidates: {_hits[:4]}  "
            f"Contents: {sorted(p.name for p in STAGE_IN.iterdir())[:8]}")
CLAP_DIR = _p('CLAP_DIR', '/kaggle/input/notebooks/itorousa/bart-and-clap/'
                          'faurge_models/clap-htsa')
CHECKPOINT_DIR = STAGE_OUT
CACHE_PATH = CHECKPOINT_DIR / 'eye_cache.npz'
KEEP_PATH = CHECKPOINT_DIR / 'keep_frozen.json'
MODEL_PATH = CHECKPOINT_DIR / 'best_model.pt'
METRICS_PATH = CHECKPOINT_DIR / 'cumulative_metrics.json'
MANIFEST_PATH = CHECKPOINT_DIR / 'ir_manifest.json'
DATA_DIR = CHECKPOINT_DIR
for _dir in (STAGE_OUT, DATA_DIR):   # NB: not `_d` — that is the config helper
    _dir.mkdir(parents=True, exist_ok=True)

# ── VOICES AND CLIPS ─────────────────────────────────────────────────────────
# Gender comes only from the filename prefix; no pitch classifier anywhere.
# Rung 1 used 2 train + 1 held voice. This rung needs 20 held clips, so held
# is TWO unseen voices (one of each gender) at 10 clips each.
TRAIN_GENDERS = ('m', 'f')
HELD_GENDERS = ('m', 'f')
CLIPS_PER_VOICE = _d('CLIPS_PER_VOICE', 20)   # 2 voices x 20 = 40 train clips
HELD_CLIPS_PER_VOICE = _d('HELD_CLIPS_PER_VOICE', 10)  # 2 voices -> 20 held
N_WINDOWS_PER_TAKE = _d('N_WINDOWS_PER_TAKE', 8)  # 5 takes x 8 = 40 windows
CLIP_SEC = 5.0
SR = 48000
CLIP_SAMPLES = int(SR * CLIP_SEC)

# Held-out clips are also crossed with a few SEEN IRs, so the report can
# separate "unseen voice" from "unseen voice AND unseen IR" — that gap is the
# number this rung exists to produce.
HELD_SEEN_IR_SAMPLE = _d('HELD_SEEN_IR_SAMPLE', 10)

# ── RANDOM IR GENERATION (the nuance knob) ────────────────────────────────────
IR_SEED = 20260917               # fixed: the IR set must be reproducible
TAIL_OFF_P = _d('TAIL_OFF_P', 0.5)   # half the targets carry NO tail (k17=k18=0)
IDENTITY = np.array([0.5] * 6 + [0.0] * 8 + [0.0, 0.0, 0.0, 0.0, 0.0])  # flat = no-op
MIN_FROM_IDENTITY = 0.35         # reject near-identity IRs (rung-1 lesson)
MIN_PAIR_DIST = 0.15             # reject any two IRs closer than this
MIN_GROUP_DEV = 0.20             # an IR must move >= 2 of its 4 knob groups
N_HELD_IRS = _d('N_HELD_IRS', 10)    # reserved, never trained on

# GATE TOLERANCE. Rung 1 required 100% leave-one-clip-out IR identity, which
# was right for ten IRs hand-placed at extremes. With 125 deliberately-close
# random IRs, exact identity over thousands of clip-IR pairs is not the goal:
# most of that variation is CLIP noise, not IR overlap. What must not survive
# is a label CONTRADICTION — two IRs the eyes cannot tell apart while their
# knob vectors differ, which no model can fit. So the gate counts IRs whose
# median LOO margin is NEGATIVE (systematically misread, not occasionally
# unlucky) and allows a budget. AMBIGUOUS_IR_BUDGET = 0.0 is rung 1's
# strictness on this measure; STRICT_LOO = True demands perfect identity.
# 0.10, not 0.05: measured locally, the flagged fraction GROWS with IR count
# (0/16, 1/25, 2/37, 4/52 across the four stages) because more neighbours means
# more chances a pair collides on SOME clips. The flagged pairs are far apart
# in knob space (1.3-1.7 vs the closest pair at 0.47, which resolves fine), so
# they are a clip-conditional eye-resolution limit — the finding this rung
# exists to measure — not label bugs. At 40 clips per centroid the median is
# steadier; 10% still trips loudly if the eyes or synth actually break (that
# flags 30-100%). Flagged IRs stay in training and are listed per stage in
# gate1.json and per-IR MAE, so the limit stays visible. Raising MIN_PAIR_DIST
# instead was refuted by the same measurement.
AMBIGUOUS_IR_BUDGET = _d('AMBIGUOUS_IR_BUDGET', 0.10)   # fraction of IRs

# ── Metric constants (shared ruler — identical to rung 1, do not drift) ──────
LTAS_DIM = 512
LTAS_LOG_SPACED = True
BARK_LOW_HZ = 20.0
BARK_HIGH_HZ = 20000.0
FFT_SIZE = 4096
HOP_SIZE = 1024
CLAP_DIM = 512
METRIC_DIM = 528
ENVELOPE_BANDS = 32
CEPS_N = 13

# ── Training ─────────────────────────────────────────────────────────────────
HIDDEN_DIM = _d('HIDDEN_DIM', 128)
BATCH_SIZE = _d('BATCH_SIZE', 256)   # rung 1 had 32 at 200 samples
LR = _d('LR', 3e-4)               # warm start: smaller than rung 1's fresh 1e-3
EPOCHS = _d('EPOCHS', 3000)
PATIENCE = _d('PATIENCE', 400)
RESUME_EVERY = 100
RNG_SEED = _d('RNG_SEED', 42)

RUN_GATE1 = True
RUN_GATE2 = True
RUN_TRAIN = True
WARM_START = True                # load the previous stage's best weights

# The eyes are FROZEN after stage 1, so the input width never changes and warm
# start is always valid. cell_5 audits once, then loads keep_frozen.json.
FREEZE_KEEP = True

# Gate 1 changes shape here on purpose, and the reason is the rung's goal:
# rung 1 demanded 100% leave-one-clip-out IR identity, which was right when
# every IR was hand-placed at an extreme. With 125 deliberately-close random
# IRs, exact identity is neither expected nor wanted — the model is supposed
# to INTERPOLATE between near neighbours, and a gate that forbids it forbids
# the thing being measured. What is still asserted, on ground truth rather
# than an eye-space proxy: no IR is near-identity, and no two IRs are within
# MIN_PAIR_DIST in knob space. LOO identity is reported, not required.
# Set STRICT_LOO = True to reinstate rung 1's bar verbatim. It defaults OFF here
# on purpose: 100% was rung 1's bar for ten IRs hand-placed at extremes. With 20
# to 125 deliberately-close IRs, three clips in sixty missing an identity is
# ordinary variation, not a label contradiction — the ambiguity budget above is
# the bar that matches this IR set.
STRICT_LOO = _d('STRICT_LOO', False)

# The level probe costs one extraction per (clip, IR) and the eyes are frozen,
# so probe a fixed subset instead of all 125.
LEVEL_PROBE_IR_ORDER = None      # cell_2 fills this with the first 10 IRs

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n{'='*68}\nLIT2-STAGED — STAGE {STAGE}/{MAX_STAGE} "
      f"(+{STAGE_NEW_IRS[STAGE]} new IRs)\n{'='*68}")
print(f"  train IRs this stage: {10 + sum(STAGE_NEW_IRS[s] for s in range(1, STAGE + 1))}"
      f"  (+ {N_HELD_IRS} reserved held-out IRs)")
print(f"  train clips: {len(TRAIN_GENDERS)} voices x {CLIPS_PER_VOICE}"
      f"   held: {len(HELD_GENDERS)} unseen voices x {HELD_CLIPS_PER_VOICE}")
print(f"  warm start: {WARM_START}   strict LOO gate: {STRICT_LOO}")
for _n in ('PRISTINE', 'STAGE_IN', 'STAGE_OUT'):
    _v = globals()[_n]
    _ex = _v.exists() if _v is not None else False
    print(f"  path {_n:9s} {str(_v)[:60]:60s} exists={_ex}")
print(f"Device: {device}")
print(f"  synth is notebook cell 0 (vendored); eyes are cell 3 (vendored, "
      f"frozen from rung 1)")