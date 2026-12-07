# ══════════════════════════════════════════════════════════════════════════════
# LIT3-5 — CELL 1 — CONFIG + IR ROSTER + FROZEN KEEP LIST
# ══════════════════════════════════════════════════════════════════════════════
# STAGE (this rung, current): different-sourced audios. Input window and
# reference window come from DIFFERENT recordings (never the same source).
# The reference is convolved with ONE IR drawn from the FULL roster, or with
# NOTHING at all (a no-IR pair). The IR touches the REFERENCE ONLY.
#
# NEXT STAGE (not this cell): IRs on BOTH reference and input audio. Recorded
# here so it is not forgotten; no code for it below.
#
# FROZEN vs lit2-s4: synth contract (00_paste, vendored verbatim), the eye
# pipeline (cell_3, vendored verbatim, same blocks + offsets), the kept-block
# list (s4's 12, embedded below; overridable), network shape (596→128→128→19 +
# sigmoid), knob-MSE loss. NOT frozen this rung: pair composition (see above).
import json
import zlib
from pathlib import Path

import numpy as np

N_KNOBS = 19
N_KNOBS_TONE = 6

# ── what flat/no-op means in knob space (same definition as lit2_staged) ──────
IDENTITY = np.array([0.5] * 6 + [0.0] * 8 + [0.0, 0.0, 0.0, 0.0, 0.0])
NEUTRAL = np.array([0.5] * 6 + [0.0] * 13, dtype=np.float64)   # no-IR target

def _d(name, default):
    return globals()[name] if name in globals() else default

def _p(name, default):
    v = globals().get(name, default)
    return Path(v) if str(v) else None

# ── paths ─────────────────────────────────────────────────────────────────────
PRISTINE = _p('PRISTINE', '/kaggle/input/notebooks/itorousa/daps-pristine')
DAPS_ROOT = _p('DAPS_ROOT', str(PRISTINE))
VCTK_ROOT = _p('VCTK_ROOT',
               '/kaggle/input/notebooks/itorousa/vctk-pristine/pristine/wav48')
HELD_ROOT = _p('HELD_ROOT',
               '/kaggle/input/notebooks/itorousa/ljspeech-pristine/pristine/wavs')
TRAIN_ROOTS = [Path(r) for r in _d('TRAIN_ROOTS', [DAPS_ROOT, VCTK_ROOT])]
STAGE_IN = _p('STAGE_IN', '')
STAGE_OUT = _p('STAGE_OUT', './lit3-5_s1')
STAGE = _d('STAGE', 1)
_missing = [str(r) for r in TRAIN_ROOTS if not r.is_dir()]
if _missing:
    raise FileNotFoundError(f"training root(s) not a directory: {_missing} — "
                            f"attach DAPS + VCTK; DAPS_ROOT/VCTK_ROOT/TRAIN_ROOTS.")
if not HELD_ROOT.is_dir():
    raise FileNotFoundError(f"HELD_ROOT {HELD_ROOT} not a directory — attach "
                            f"LJSpeech (.../pristine/wavs).")

# ── warm start (OPTIONAL; default OFF — pair distribution changed) ────────────
WARM_START = _d('WARM_START', False)
WARM_FROM = _p('WARM_FROM', str(STAGE_IN / 'best_model.pt') if STAGE_IN else '')
if WARM_START and not WARM_FROM.exists():
    raise FileNotFoundError(
        f"WARM_START=True but {WARM_FROM} does not exist — attach the s4 "
        f"stage output, or set WARM_FROM, or WARM_START=False.")

# ── frozen keep list (s4's 12 blocks, embedded; override by name list) ────────
KEEP_S4 = ["bands_d", "bw_d", "cent_d", "ceps_d", "env_d", "flat_d", "ltas_d",
           "mfcc_d", "qcep_d", "roll_d", "slope_d", "zcr_d"]
if STAGE_IN and (STAGE_IN / 'keep_frozen.json').exists():
    KEEP = json.loads((STAGE_IN / 'keep_frozen.json').read_text())['keep']
else:
    KEEP = list(_d('KEEP', KEEP_S4))
KEEP = list(KEEP)

# ── audio / model constants (identical to lit2; do not drift) ─────────────────
SR = 48000
CLIP_SEC = 5.0
CLIP_SAMPLES = int(SR * CLIP_SEC)
# metric constants for the vendored eye pipeline (cell_3); shared ruler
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
# vendored cell_3 ships lit2's level/identity probes; we run our own checks in
# cell_4 and don't need its gate pass. Both off.
RUN_GATE1 = False
RUN_GATE2 = False
LEVEL_PROBE_IR_ORDER = []
STRICT_LOO = False
HIDDEN_DIM = _d('HIDDEN_DIM', 128)
BATCH_SIZE = _d('BATCH_SIZE', 256)
LR = _d('LR', 1.5e-4)                    # fine-tune-sized; cold runs re-scale
LR_COLD = _d('LR_COLD', 3e-4)            # used when not warm-starting
EPOCHS = _d('EPOCHS', 600)
PATIENCE = _d('PATIENCE', 100 if _d('STRICT_LOSS', True) else 150)
RNG_SEED = _d('RNG_SEED', 42)

# ── training-set shape ────────────────────────────────────────────────────────
# EVERY pair is different-sourced. Source = one distinct 5 s window from one
# recording. A != B, and B is never drawn from A's own recording.
# We make full use of every DAPS clip under PRISTINE.
WINDOWS_PER_TAKE = _d('WINDOWS_PER_TAKE', 4)     # 5 s windows spread per file
LEAD_IN_SEC = _d('LEAD_IN_SEC', 3.0)             # skip a spoken head-in
PAIRS_PER_IR = _d('PAIRS_PER_IR', 40)            # target coverage per IR
NO_IR_FRACTION = _d('NO_IR_FRACTION', 0.10)      # 10%: reference NOT convolved
assert 0.0 <= NO_IR_FRACTION < 1.0
HELD_EVAL_N = _d('HELD_EVAL_N', 400)             # held eval pairs (LJSpeech)
NO_IR_NAME = 'noir'
MAX_TRAIN_SOURCES = _d('MAX_TRAIN_SOURCES', None)  # None=all; raise per stage
# builds on lit3; lit3 itself is NOT changed. dataset size grows per stage:
# raise PAIRS_PER_IR / MAX_TRAIN_SOURCES / N_TRAIN_IRS; held pool untouched.

# ── slightly stricter losses (objective stays KNOB-MSE; not spectrum/IR) ─────
STRICT_LOSS = _d('STRICT_LOSS', True)
NOIR_LOSS_WEIGHT = _d('NOIR_LOSS_WEIGHT', 1.5 if STRICT_LOSS else 1.0)
_TAIL_T60_WEIGHT = _d('TAIL_T60_WEIGHT', 1.25 if STRICT_LOSS else 1.0)
KNOB_WEIGHTS = np.array([1.0]*18 + [_TAIL_T60_WEIGHT], dtype=np.float64)

# ── synthetic IR roster: EVERY IR used; built with lit2's rules, own seed ─────
IR_SEED = _d('IR_SEED', 20261203)
N_TRAIN_IRS = _d('N_TRAIN_IRS', 250)   # up to 200-250; more IRs
N_HELD_IRS = _d('N_HELD_IRS', 10)
TAIL_OFF_P = _d('TAIL_OFF_P', 0.5)
MIN_FROM_IDENTITY = _d('MIN_FROM_IDENTITY', 0.35)
MIN_PAIR_DIST = _d('MIN_PAIR_DIST', 0.18)   # slightly stricter
MIN_GROUP_DEV = _d('MIN_GROUP_DEV', 0.20)

def _knob(d):
    return np.array([float(v) for v in d['tone']] + [float(v) for v in d['echo']] +
                    [float(d['predelay']), float(d['drive']), float(d['mix']),
                     float(d.get('tail_level', 0.0)), float(d.get('t60', 0.0))],
                    dtype=np.float64)

def _name_vec(k):
    return dict(tone=[float(x) for x in k[:6]],
                echo=[float(x) for x in k[6:14]],
                predelay=float(k[14]), drive=float(k[15]), mix=float(k[16]),
                tail_level=float(k[17]), t60=float(k[18]))

def _groups(k):
    return dict(tone=float(np.max(np.abs(k[:6] - 0.5))),
                echo=float(np.max(k[6:14])), delay=float(k[14]),
                drive=float(min(k[15], k[16])))

def build_roster(n_train, n_held, seed):
    rng = np.random.RandomState(seed)
    accepted = {}

    def draw(n_draw=4000):
        for _ in range(n_draw):
            k = rng.uniform(0.02, 0.98, size=N_KNOBS)
            if rng.rand() < TAIL_OFF_P:
                k[17] = k[18] = 0.0
            if np.max(np.abs(k - IDENTITY)) < MIN_FROM_IDENTITY:
                continue
            g = _groups(k)
            if sum(1 for v in g.values() if v >= MIN_GROUP_DEV) < 2:
                continue
            if any(np.max(np.abs(k - v)) < MIN_PAIR_DIST for v in accepted.values()):
                continue
            return k
        return None

    held = {}
    for i in range(n_held):
        k = draw(); assert k is not None
        n = f"held_{i:02d}"; held[n] = _name_vec(k); accepted[n] = k
    train = {}
    for i in range(n_train):
        k = draw(); assert k is not None
        n = f"x_{i:03d}"; train[n] = _name_vec(k); accepted[n] = k
    return train, held, list(train), list(held)

# Prefer s4's real manifest if attached; else build our own self-contained one.
if STAGE_IN and (STAGE_IN / 'ir_manifest.json').exists():
    _m = json.loads((STAGE_IN / 'ir_manifest.json').read_text())
    IRS = dict(_m['train']); HELD_IRS = dict(_m['held'])
    IR_ORDER = list(_m['order']); HELD_IR_ORDER = list(_m['held_order'])
    ROSTER_SOURCE = f"s4 manifest ({STAGE_IN / 'ir_manifest.json'})"
else:
    IRS, HELD_IRS, IR_ORDER, HELD_IR_ORDER = build_roster(
        N_TRAIN_IRS, N_HELD_IRS, IR_SEED)
    ROSTER_SOURCE = "self-contained (lit3 seed); attach s4 output to use its 125"

IR_KNOBS = {n: _knob(e) for n, e in {**IRS, **HELD_IRS}.items()}
ALL_IR_NAMES = list(IR_ORDER) + list(HELD_IR_ORDER)   # every IR in the roster

# cache-key contract (mirrors lit2 packing; no-IR rows use NO_IR_NAME):
#   'voiceA|take|lat|X|voiceB|take|lat|ir_name'
CROSS_KEY_SEP = 'X'
CACHE_PATH = Path(STAGE_OUT) / 'eye_cache.npz'
KEEP_PATH = Path(STAGE_OUT) / 'keep_frozen.json'
MODEL_PATH = Path(STAGE_OUT) / 'best_model.pt'
METRICS_PATH = Path(STAGE_OUT) / 'cumulative_metrics.json'
MANIFEST_PATH = Path(STAGE_OUT) / 'ir_manifest.json'
SCALER_PATH = Path(STAGE_OUT) / 'scaler.npz'
VERDICT_PATH = Path(STAGE_OUT) / 'verdict_xref.json'
Path(STAGE_OUT).mkdir(parents=True, exist_ok=True)

print(f"\n{'='*68}\nLIT3-5 — different-sourced + IR-on-reference, STAGE {STAGE}\n{'='*68}")
print(f"  corpus {PRISTINE} (ALL clips)   out {STAGE_OUT}")
print(f"  IR roster {len(IR_ORDER)} train + {len(HELD_IR_ORDER)} held + no-IR; "
      f"source: {ROSTER_SOURCE}")
print(f"  no-IR fraction {NO_IR_FRACTION:.2f};  pairs ~{PAIRS_PER_IR}/IR + no-IR; "
      f"kept blocks {len(KEEP)}; warm_start={WARM_START}")
print(f"  training sources: {' + '.join(str(r) for r in TRAIN_ROOTS)} (ALL .wav); "
      f"held-out (never trained, LJSpeech only): {HELD_ROOT}")
print(f"  held clips strictly disjoint from training; padding short clips with zeros")
print(f"  builds on lit3_xref (lit3 not changed); dataset size grows per stage; "
      f"STRICT_LOSS={STRICT_LOSS}; N_TRAIN_IRS={N_TRAIN_IRS}")
print(f"  NEXT STAGE (note): IRs on BOTH reference AND input audio.")
