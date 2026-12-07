# ══════════════════════════════════════════════════════════════════════════════
# LIT2-CROSS — CAN THE SAME EYES READ A CHAIN ACROSS CLIP MISMATCH?
# ══════════════════════════════════════════════════════════════════════════════
# Parent: lit2_staged (docs/lit2_staged.md). Design + gates: docs/lit2_cross.md.
#
# lit2 trains the inversion on (clip, its OWN processed twin) pairs — clean
# deltas, clean door. Prod serves (input clip, reference clip) from DIFFERENT
# recordings; on the shipped model those pairs went WORSE (−6…−17% LSD on
# three local probes, 2026-10-23). The delta blocks report voice mismatch;
# the surviving chain evidence is absolute and aim-side: t2_rt60/edt/c50/
# drr/tail/phlin (6 dims) + lag_ms. This rung mixes cross pairs into the
# training set (anchors kept) and measures whether the mapping generalizes.
#
# WHAT IS FROZEN (zero deviation): the 19-knob synth (00_paste vendored), the
# eye pipeline (cell_3 vendored), s4's keep_frozen.json (loaded + audited in
# cell_5, never re-frozen), net shapes, knob-MSE loss.
#
# WHAT CHANGES: only WHICH pairs enter the cache. Same-clip pairs come
# REUSED from the s4 stage folder (keys unchanged); cross pairs are fresh
# (clip_a, convolve_clip(clip_b, ir)) — different takes, same or different
# voices — under a budgeted seeded sampler, so stage 2 pays ~720 new
# extractions, not the 39-fold product.
#
# IR SET: no seeded-random generator. IR labels ARE the s4 stage's
# ir_manifest.json; waves are re-rendered from labels through the vendored
# synth (deterministic). The roster cannot drift from the checkpoints we
# warm-start from, because it IS the roster those checkpoints were trained on.
#
# ── HOW TO RUN ───────────────────────────────────────────────────────────────
# STAGE 1: anchors only — in s4's cache, trains nothing new, exists to prove
#          warm start lands inside s4's measured losses before the mix begins.
# STAGE 2: anchors + cross pairs, patience on held CROSS MAE.
# STAGE_IN must be the downloaded lit2_staged_s4 output folder (the one with
# eye_cache.npz + keep_frozen.json + best_model.pt + ir_manifest.json).
import numpy as np
import json
import torch
from pathlib import Path

N_KNOBS = 19


def _d(name, default):
    return globals()[name] if name in globals() else default


def _p(name, default):
    v = globals().get(name, default)
    return Path(v) if str(v) else None


# ── STAGE SELECTION ──────────────────────────────────────────────────────────
STAGE = _d('STAGE', 2)          # 1 = anchors only, 2 = anchors + cross
STAGES = {1: 'anchors only', 2: 'anchors + cross pairs'}
assert STAGE in STAGES, f"STAGE must be one of {sorted(STAGES)}"

# ── PATHS ─────────────────────────────────────────────────────────────────────
PRISTINE = _p('PRISTINE', '/kaggle/input/notebooks/itorousa/daps-pristine')
STAGE_IN = _p('STAGE_IN', './lit2_staged_s4')   # s4's downloaded output folder
STAGE_OUT = _p('STAGE_OUT', f'./lit2_cross_s{STAGE}')

# STAGE_IN is mandatory and must hold s4's artifacts. Fail at cell 1, not
# 40 minutes into extraction — the same loud-start rule lit2_staged ran on.
# On Kaggle an attached notebook output mounts read-only below /kaggle/input
# (…/notebooks/<user>/<slug>), so the relative default never resolves there.
# Look anywhere under the mount; exactly one hit is unambiguous and several
# are an error, because picking one would train from the wrong cache.
if not (STAGE_IN / 'eye_cache.npz').exists() and Path('/kaggle/input').is_dir():
    _hits = sorted(Path('/kaggle/input').rglob('eye_cache.npz'))
    assert len(_hits) == 1, (
        f"STAGE_IN {STAGE_IN} holds no eye_cache.npz and /kaggle/input has "
        f"{len(_hits)} candidate(s): {[str(h.parent) for h in _hits][:4]} — "
        f"attach exactly one lit2_staged_s4 output, or set STAGE_IN yourself")
    STAGE_IN = _hits[0].parent
    print(f"  STAGE_IN resolved from the input mount: {STAGE_IN}")
if not STAGE_IN.is_dir():
    raise FileNotFoundError(
        f"STAGE_IN {STAGE_IN} is not a directory — point it at the downloaded "
        f"lit2_staged_s4 folder (it must directly contain eye_cache.npz, "
        f"keep_frozen.json, best_model.pt, ir_manifest.json).")
for _need in ('eye_cache.npz', 'keep_frozen.json', 'best_model.pt',
              'ir_manifest.json', 'cumulative_metrics.json'):
    if not (STAGE_IN / _need).exists():
        raise FileNotFoundError(f"STAGE_IN {STAGE_IN} misses {_need} — "
                                f"contents: {sorted(p.name for p in STAGE_IN.iterdir())[:8]}")
CHECKPOINT_DIR = STAGE_OUT
CACHE_PATH = CHECKPOINT_DIR / 'eye_cache.npz'
KEEP_PATH = CHECKPOINT_DIR / 'keep_frozen.json'
MODEL_PATH = CHECKPOINT_DIR / 'best_model.pt'
METRICS_PATH = CHECKPOINT_DIR / 'cumulative_metrics.json'
MANIFEST_PATH = CHECKPOINT_DIR / 'ir_manifest.json'
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# ── S4 ARTIFACTS (roster, labels, keep list come from the stage, not from us) ─
_S4_MANIFEST = json.load(open(STAGE_IN / 'ir_manifest.json'))
assert isinstance(_S4_MANIFEST['train'], dict) and \
    isinstance(_S4_MANIFEST['held'], dict), \
    f"unexpected manifest shape: {sorted(_S4_MANIFEST)} — this notebook reads " \
    "the lit2_staged_s4 manifest, not another rung's"


def _entry_knobs(e):
    """Manifest entry → the 19-knob contract vector, synthetic twin order."""
    return np.array([float(v) for v in e['tone']] +
                    [float(v) for v in e['echo']] +
                    [float(e['predelay']), float(e['drive']), float(e['mix']),
                     float(e.get('tail_level', 0.0)),
                     float(e.get('t60', 0.0))], dtype=np.float32)


IR_KNOBS = {n: _entry_knobs(e)
            for n, e in {**_S4_MANIFEST['train'],
                         **_S4_MANIFEST['held']}.items()}
# Order matters twice: (a) HELD_SEEN_IRS must be the same first-10 the s4 run
# cached, (b) the warm-start checkpoints were trained against this roster in
# this order. sorted() happens to be set-identical but reorders the first 10
# (bass..s1_05 vs slap..thin) and would miss the cache. Read the list.
IR_ORDER = list(_S4_MANIFEST['order'])
HELD_IR_ORDER = list(_S4_MANIFEST['held_order'])
assert set(IR_ORDER) == set(_S4_MANIFEST['train']), \
    "manifest 'order' and 'train' disagree — not an s4 manifest?"
assert set(HELD_IR_ORDER) == set(_S4_MANIFEST['held']), \
    "manifest 'held_order' and 'held' disagree — not an s4 manifest?"
# A held IR that also appears in the train roster is a leaked answer key.
_leak = sorted(set(IR_ORDER) & set(HELD_IR_ORDER))
assert not _leak, f"IRs appear in BOTH the train and held rosters: {_leak}"
assert all(k.shape == (19,) for k in IR_KNOBS.values()), \
    "a manifest entry did not normalize to 19 knobs — roster/contract drift"

KEEP_S4 = json.load(open(STAGE_IN / 'keep_frozen.json'))['keep']

# ── VOICES AND CLIPS (same pick as lit2_staged — the cache depends on it) ─────
TRAIN_GENDERS = ('m', 'f')
HELD_GENDERS = ('m', 'f')
CLIPS_PER_VOICE = _d('CLIPS_PER_VOICE', 20)      # 2 voices x 20 = 40 train clips
HELD_CLIPS_PER_VOICE = _d('HELD_CLIPS_PER_VOICE', 10)
N_WINDOWS_PER_TAKE = _d('N_WINDOWS_PER_TAKE', 8)
CLIP_SEC = 5.0
SR = 48000
CLIP_SAMPLES = int(SR * CLIP_SEC)
HELD_SEEN_IR_SAMPLE = _d('HELD_SEEN_IR_SAMPLE', 10)

# ── CROSS-PAIR BUDGETS (the rung's new spend) ────────────────────────────────
# Per dry clip: 1 same-voice take-disjoint aim (relive the prod same-voice
# case) + 2 cross-voice aims. Each (dry, aim) is crossed with a seeded
# rotating subset of the IR roster — 40 dry clips x 3 aims x 6 IRs ≈ 720
# extractions in stage 2 (~0.5 s/pair, ~6 min), not the 39-fold product.
CROSS_AIMS_PER_DRY = _d('CROSS_AIMS_PER_DRY', 3)
CROSS_VOICE_AIMS = _d('CROSS_VOICE_AIMS', 2)     # of the 3 aims, 2 are cross-voice
assert CROSS_AIMS_PER_DRY == 1 + CROSS_VOICE_AIMS, (
    "budget mismatch: 1 same-voice aim + CROSS_VOICE_AIMS must equal "
    "CROSS_AIMS_PER_DRY")
CROSS_IRS_PER_PAIR = _d('CROSS_IRS_PER_PAIR', 6)
CROSS_HELD_IRS_PER_PAIR = _d('CROSS_HELD_IRS_PER_PAIR', 4)
CROSS_MAX_IRS = _d('CROSS_MAX_IRS', len(IR_ORDER))
CROSS_SPLIT_SEED = _d('CROSS_SPLIT_SEED', 20261023)
# Same-take pairs are BANNED (shared session flatters deltas; Ursula's rule)

# ── GATE REFERENCE CONSTANTS (re-asserted on the READ roster in cell_4) ──────
IDENTITY = np.array([0.5] * 6 + [0.0] * 8 + [0.0, 0.0, 0.0, 0.0, 0.0])
MIN_FROM_IDENTITY = 0.35
MIN_PAIR_DIST = 0.15
MIN_GROUP_DEV = 0.20

# Shape gate (docs/lit2_cross.md gate 2) costs 2 convs + 4 LTAS extracts per
# audited pair — sample it instead of auditing all held cross pairs.
SHAPE_EVAL_N = _d('SHAPE_EVAL_N', 60)

# ── Metric constants (shared ruler — identical, do not drift) ────────────────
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
BATCH_SIZE = _d('BATCH_SIZE', 256)
LR = _d('LR', 1.5e-4)            # fine-tune: half of lit2_staged's 3e-4
EPOCHS = _d('EPOCHS', 2000)
PATIENCE = _d('PATIENCE', 300)
RNG_SEED = _d('RNG_SEED', 42)

RUN_GATE1 = True                 # label-truth assertions + cross-pair coverage
RUN_GATE2 = True                 # vendored cell_3 level probe (eyes, not IRs)
RUN_TRAIN = True
WARM_START = True                # load s4's best_model.pt (strict)

# CACHE KEY CONTRACT (pack script compatibility — scripts/pack_genesis_scaler
# parses keys with split('|')[0] == dry voice and split('|')[-1] == IR name):
#   same-clip pair: 'voice|take|lattice|ir'                 (s4's format, reused)
#   cross pair:     'voiceA|take|lat|X|voiceB|take|lat|ir'  (vocab: X = cross)
# Field 0 and field -1 hold the required meaning under both formats; everything
# between is free. held/train split logic in the pack script keys off these two
# fields only, so cross keys ship through the same packing path untouched.
CROSS_KEY_SEP = 'X'              # marker field separating dry|aim halves

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n{'='*68}\nLIT2-CROSS — STAGE {STAGE}/{2} [{STAGES[STAGE]}]\n{'='*68}")
print(f"  IR roster: {len(IR_ORDER)} train + {len(HELD_IR_ORDER)} held "
      f"(labels read from {STAGE_IN.name}/ir_manifest.json)")
print(f"  kept blocks (from s4, asserted in cell_5): {len(KEEP_S4)}")
print(f"  cross budget: {CROSS_AIMS_PER_DRY} aims per dry clip "
      f"({CROSS_VOICE_AIMS} cross-voice) x {CROSS_IRS_PER_PAIR} IRs")
print(f"  warm start: {WARM_START} from {STAGE_IN / 'best_model.pt'}")
print(f"Device: {device}")
