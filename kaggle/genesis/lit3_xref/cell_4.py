# ══════════════════════════════════════════════════════════════════════════════
# LIT3-XREF — CELL 4 — PAIR BUILDER + CACHE + SCALER + DATASETS
# ══════════════════════════════════════════════════════════════════════════════
# Every training pair is DIFFERENT-SOURCED:
#   A = a 5 s window from one recording, B = a 5 s window from ANOTHER recording
#   (never the same source; never A==B; same voice only if it is another
#   recording). We make full use of every DAPS clip in SOURCES.
#   Reference is convolved with ONE IR from the FULL roster (ALL_IR_NAMES),
#   or with NOTHING at all (no-IR pair, NO_IR_FRACTION of the total).
#   The IR touches the REFERENCE ONLY. (Next stage: IR on input too.)
# Target knob vector = the IR's 19 knobs; no-IR target = NEUTRAL (no change).
#
# Cache key (8 fields, mirrors lit2 packing):
#   'voiceA|take|lat|X|voiceB|take|lat|ir_name'   no-IR rows end with NO_IR_NAME
import json
import numpy as np

CACHE = {}            # key -> flat candidate vector (all blocks, float32)
KNOB_Y = {}           # key -> 19-knob target
TRAIN_KEYS, HELD_KEYS = [], []

# ── scipy-safe override of vendored cell_3.tail_slope ────────────────────────
# Newer scipy CLAMPS nperseg to a short input instead of padding it, which
# breaks the vendored tail_slope (freqs nperseg/2+1 vs rfftfreq(4096)/2+1) on
# a truncated final segment. We pad ourselves and use a plain rfft. Same
# definition, robust on any scipy. Vendored cell_3 itself is left untouched
# (fingerprint intact); this just shadows the one global it reads.
def _tail_mag(seg, n_fft=4096):
    x = np.zeros(n_fft, dtype=np.float64)
    seg = np.asarray(seg, dtype=np.float64)
    x[:min(len(seg), n_fft)] = seg[:n_fft]
    return np.abs(np.fft.rfft(x))

def tail_slope(audio, sr=SR):              # noqa: F811  (shadow vendored name)
    audio = np.asarray(audio, dtype=np.float64)
    n_fft = 4096
    on = _onsets(audio, sr)
    slopes = []
    for n0 in on:
        seg = audio[n0 + int(0.050 * sr):n0 + int(0.150 * sr)]
        if len(seg) < 1024:
            continue
        mag = _tail_mag(seg, n_fft)
        f = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        m = (f >= 200) & (f <= 16000)
        x = np.log2(f[m])
        y = 20 * np.log10(mag[m] + 1e-10)
        if np.all(np.isfinite(y)):
            slopes.append(float(np.polyfit(x, y, 1)[0]))
    return float(np.median(slopes)) if slopes else 0.0

def _flat(eyes):
    return np.concatenate([np.atleast_1d(eyes[b]).ravel() for b in GB]).astype(np.float32)

def _pair_key(a, b, ir):
    return (f"{a['voice']}|{a['take']}|{a['win']}|{CROSS_KEY_SEP}|"
            f"{b['voice']}|{b['take']}|{b['win']}|{ir}")

def _convolve_b(b_audio, ir_name):
    if ir_name == NO_IR_NAME:
        return b_audio
    return convolve_clip(b_audio, synthesize(IR_KNOBS[ir_name]))

def _add_pair(a, b, ir_name, target_knobs, sink):
    key = _pair_key(a, b, ir_name)
    if key in CACHE:
        return key
    eyes = eye_blocks(a['audio'], _convolve_b(b['audio'], ir_name))
    flat = _flat(eyes)
    assert np.all(np.isfinite(flat)), f"non-finite eyes for {key}"
    CACHE[key] = flat
    KNOB_Y[key] = np.asarray(target_knobs, dtype=np.float64)
    sink.append(key)
    return key

def _pick_pair(rng, sources, used_sources=None):
    """two DIFFERENT recordings; never the same source; never A==B."""
    while True:
        i = rng.randint(len(sources)); j = rng.randint(len(sources))
        if i == j:
            continue
        a, b = sources[i], sources[j]
        if a['source'] == b['source']:
            continue                       # different SOURCED
        if used_sources is not None and (a['source'] in used_sources or
                                         b['source'] in used_sources):
            continue
        if np.array_equal(a['audio'], b['audio']):
            continue
        return a, b

# ── build a candidate-layout sample ONCE (same rules the eye pipeline uses) ───
_rng0 = np.random.RandomState(RNG_SEED)
_probe = SOURCES[0]['audio']
_neutral_ir = synthesize(NEUTRAL.astype(np.float32))
_sample_eyes = eye_blocks(_probe, convolve_clip(_probe, _neutral_ir))
GB = sorted(_sample_eyes.keys())
_offsets, _w = {}, 0
for _b in GB:
    _n = np.atleast_1d(_sample_eyes[_b]).size
    _offsets[_b] = (_w, _w + _n); _w += _n
CAND_DIM = _w
_missing_keep = [b for b in KEEP if b not in GB]
assert not _missing_keep, (
    f"kept blocks {_missing_keep} are not candidate blocks — eye pipeline "
    f"changed; cannot keep the 596-dim model. Stop.")
KEEP_ORDER = list(KEEP)
KEPT_DIM = int(sum(_offsets[b][1] - _offsets[b][0] for b in KEEP_ORDER))
assert KEPT_DIM == 596, f"kept dim {KEPT_DIM} != 596 — keep list/eyes drifted"

def kept_vector(flat_vec):
    return np.concatenate([flat_vec[_offsets[b][0]:_offsets[b][1]]
                           for b in KEEP_ORDER]).astype(np.float64)

# ── IR waves + no-IR handling ─────────────────────────────────────────────────
NOIR_KNOBS = NEUTRAL.copy()

def _ir_names_pool():
    names = list(ALL_IR_NAMES)          # every IR in the roster, train + held
    assert names, "empty IR roster"
    return names

# ── TRAIN pairs: full-roster coverage + no-IR slice, all different-sourced ────
IRS_POOL = _ir_names_pool()
_rng = np.random.RandomState(RNG_SEED)
n_ir_pairs = len(IRS_POOL) * PAIRS_PER_IR

# shuffled IR list so each IR is used; round-robin then a shuffled remainder
_ir_stream = (IRS_POOL * (PAIRS_PER_IR + 1))[:n_ir_pairs]
_rng.shuffle(_ir_stream)
n_noir = max(1, int(round(len(_ir_stream) * NO_IR_FRACTION / (1.0 - NO_IR_FRACTION))))

print(f"building train pairs: {len(_ir_stream)} IR pairs "
      f"(every IR, ~{PAIRS_PER_IR}x) + {n_noir} no-IR pairs, all different-sourced")

_used_ir = set()
for _k, _ir in enumerate(_ir_stream):
    _a, _b = _pick_pair(_rng, SOURCES)
    _add_pair(_a, _b, _ir, IR_KNOBS[_ir], TRAIN_KEYS)
    _used_ir.add(_ir)
# no-IR pairs
for _ in range(n_noir):
    _a, _b = _pick_pair(_rng, SOURCES)
    _add_pair(_a, _b, NO_IR_NAME, NOIR_KNOBS, TRAIN_KEYS)

# coverage: every IR actually appears
_missing_ir = [n for n in IRS_POOL if n not in _used_ir]
assert not _missing_ir, f"IRs missing from training: {_missing_ir[:8]}..."

# ── HELD eval pairs (in-stage; NOT counted as train; note clips are not ─────
# voice-held-out since we train on ALL DAPS clips). Fixed seed; no-IR slice. ──
HELD_TRIPLES_NOTE = ("held eval uses same roster + no-IR; no unseen-voice "
                     "guarantee because ALL DAPS clips train; no unseen-IR "
                     "guarantee because ALL IRs train")
_rngh = np.random.RandomState(RNG_SEED + 999)
n_held_noir = max(1, round(NO_IR_FRACTION * HELD_EVAL_N))
print(f"building held eval: {HELD_EVAL_N} pairs (+{n_held_noir} no-IR)")
print(f"  NOTE: {HELD_TRIPLES_NOTE}")
_held_ir_stream = [IRS_POOL[i % len(IRS_POOL)] for i in range(HELD_EVAL_N - n_held_noir)]
_rngh.shuffle(_held_ir_stream)
for _ir in _held_ir_stream:
    _a, _b = _pick_pair(_rngh, SOURCES)
    _add_pair(_a, _b, _ir, IR_KNOBS[_ir], HELD_KEYS)
for _ in range(n_held_noir):
    _a, _b = _pick_pair(_rngh, SOURCES)
    _add_pair(_a, _b, NO_IR_NAME, NOIR_KNOBS, HELD_KEYS)

# ── arrays + per-run scaler (min/max over TRAIN only; held never touches it) ──
def _build(keys):
    X = np.stack([kept_vector(CACHE[k]) for k in keys]).astype(np.float64)
    Y = np.stack([KNOB_Y[k] for k in keys]).astype(np.float64)
    return X, Y

Xtr, Ytr = _build(TRAIN_KEYS)
Xhe, Yhe = _build(HELD_KEYS)
x_min = Xtr.min(axis=0); x_rng = Xtr.max(axis=0) - x_min; x_rng[x_rng < 1e-9] = 1.0
Xn = ((Xtr - x_min) / x_rng).astype(np.float32)
Hn = ((Xhe - x_min) / x_rng).astype(np.float32)
Ytr = Ytr.astype(np.float32); Yhe = Yhe.astype(np.float32)
assert np.all(np.isfinite(Xn)) and np.all(np.isfinite(Hn))

print(f"train {Xtr.shape}  held {Xhe.shape}  (in={KEPT_DIM}, out={N_KNOBS})")
print(f"  train IRs used {len(_used_ir)}/{len(IRS_POOL)}; no-IR train {n_noir}; "
      f"cached total {len(CACHE)}")

# ── persist cache + roster + keep list ────────────────────────────────────────
np.savez(str(CACHE_PATH),
         keys=np.array(list(CACHE.keys())),
         matrix=np.stack([CACHE[k] for k in CACHE]).astype(np.float32),
         blocks=np.array(GB))
KEEP_PATH.write_text(json.dumps({"keep": KEEP_ORDER}, indent=1))
MANIFEST_PATH.write_text(json.dumps(
    {"stage": STAGE, "seed": IR_SEED, "train": IRS, "held": HELD_IRS,
     "order": IR_ORDER, "held_order": HELD_IR_ORDER,
     "no_ir_name": NO_IR_NAME, "no_ir_fraction": NO_IR_FRACTION,
     "all_clips_trained": True, "ir_on": "reference_only",
     "next_stage": "IR on both reference and input audio"}, indent=1))
np.savez(str(SCALER_PATH), x_min=x_min.astype(np.float64), x_rng=x_rng.astype(np.float64))
print(f"cache → {CACHE_PATH}\nroster → {MANIFEST_PATH}\nscaler → {SCALER_PATH}")
