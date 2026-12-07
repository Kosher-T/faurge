# ══════════════════════════════════════════════════════════════════════════════
# LIT3-5 — CELL 4 — PAIR BUILDER + CACHE + SCALER + DATASETS
# ══════════════════════════════════════════════════════════════════════════════
# Every training pair DIFFERENT-SOURCED; no same-speaker restriction; padding;
# reference convolved with one full-roster IR or nothing (no-IR); IR on
# reference only. Held pairs ONLY from HELD_SOURCES (LJSpeech), disjoint;
# held clips can never appear in training under any pairing (asserted).
# Target = 19 knobs; no-IR target = NEUTRAL. (Next stage: IR on input too.)
import json
import numpy as np

CACHE = {}; KNOB_Y = {}; NOIR = {}; TRAIN_KEYS, HELD_KEYS = [], []

# scipy-safe override of vendored cell_3.tail_slope (newer scipy clamps
# nperseg on short segments; vendored version then mismatches freqs). Pad + rfft.
def _tail_mag(seg, n_fft=4096):
    x = np.zeros(n_fft, dtype=np.float64); seg = np.asarray(seg, dtype=np.float64)
    x[:min(len(seg), n_fft)] = seg[:n_fft]; return np.abs(np.fft.rfft(x))

def tail_slope(audio, sr=SR):              # noqa: F811
    audio = np.asarray(audio, dtype=np.float64); n_fft = 4096; on = _onsets(audio, sr); slopes = []
    for n0 in on:
        seg = audio[n0 + int(0.050 * sr):n0 + int(0.150 * sr)]
        if len(seg) < 1024: continue
        mag = _tail_mag(seg, n_fft); f = np.fft.rfftfreq(n_fft, d=1.0 / sr); m = (f >= 200) & (f <= 16000)
        x = np.log2(f[m]); y = 20 * np.log10(mag[m] + 1e-10)
        if np.all(np.isfinite(y)): slopes.append(float(np.polyfit(x, y, 1)[0]))
    return float(np.median(slopes)) if slopes else 0.0

def _flat(eyes):
    return np.concatenate([np.atleast_1d(eyes[b]).ravel() for b in GB]).astype(np.float32)

def _pair_key(a, b, ir): return f"{a['source']}|X|{b['source']}|{ir}"

def _convolve_b(b_audio, ir_name):
    return b_audio if ir_name == NO_IR_NAME else convolve_clip(b_audio, synthesize(IR_KNOBS[ir_name]))

def _add_pair(a, b, ir_name, target_knobs, sink, noir):
    key = _pair_key(a, b, ir_name)
    if key in CACHE: return key
    _a = audio_for(a); _b = audio_for(b)          # one transient window each
    eyes = eye_blocks(_a, _convolve_b(_b, ir_name)); flat = _flat(eyes)
    assert np.all(np.isfinite(flat)), f"non-finite eyes for {key}"
    CACHE[key] = flat; KNOB_Y[key] = np.asarray(target_knobs, dtype=np.float64); NOIR[key] = bool(noir); sink.append(key); return key

def _pick_pair(rng, pool):
    if len(pool) < 2: raise ValueError("need >=2 distinct sources")
    while True:
        i = rng.randint(len(pool)); j = rng.randint(len(pool))
        if i == j: continue
        a, b = pool[i], pool[j]
        if a['recording'] == b['recording'] or a['source'] == b['source']: continue
        return a, b

_rng0 = np.random.RandomState(RNG_SEED)
_probe = audio_for(TRAIN_SOURCES[0]); _neutral_ir = synthesize(NEUTRAL.astype(np.float32))
_sample_eyes = eye_blocks(_probe, convolve_clip(_probe, _neutral_ir))
GB = sorted(_sample_eyes.keys()); _offsets, _w = {}, 0
for _b in GB:
    _n = np.atleast_1d(_sample_eyes[_b]).size; _offsets[_b] = (_w, _w + _n); _w += _n
CAND_DIM = _w
assert not [b for b in KEEP if b not in GB], "kept blocks not in pipeline; cannot keep 596-dim model"
KEEP_ORDER = list(KEEP); KEPT_DIM = int(sum(_offsets[b][1] - _offsets[b][0] for b in KEEP_ORDER))
assert KEPT_DIM == 596, f"kept dim {KEPT_DIM} != 596"

def kept_vector(flat_vec):
    return np.concatenate([flat_vec[_offsets[b][0]:_offsets[b][1]] for b in KEEP_ORDER]).astype(np.float64)

NOIR_KNOBS = NEUTRAL.copy(); IRS_POOL = list(ALL_IR_NAMES); assert IRS_POOL

_rng = np.random.RandomState(RNG_SEED)
n_ir_pairs = len(IRS_POOL) * PAIRS_PER_IR
_ir_stream = (IRS_POOL * (PAIRS_PER_IR + 1))[:n_ir_pairs]; _rng.shuffle(_ir_stream)
n_noir = max(1, int(round(len(_ir_stream) * NO_IR_FRACTION / (1.0 - NO_IR_FRACTION))))

print(f"building train pairs: {len(_ir_stream)} IR pairs + {n_noir} no-IR, different-sourced")
_used_ir = set(); _used_train_sources = set()
for _ir in _ir_stream:
    _a, _b = _pick_pair(_rng, TRAIN_SOURCES); _add_pair(_a, _b, _ir, IR_KNOBS[_ir], TRAIN_KEYS, noir=False)
    _used_ir.add(_ir); _used_train_sources |= {_a['recording'], _b['recording']}
for _ in range(n_noir):
    _a, _b = _pick_pair(_rng, TRAIN_SOURCES); _add_pair(_a, _b, NO_IR_NAME, NOIR_KNOBS, TRAIN_KEYS, noir=True)
    _used_train_sources |= {_a['recording'], _b['recording']}
assert not [n for n in IRS_POOL if n not in _used_ir], "IRs missing from training"

HELD_NOTE = ("held eval LJSpeech only; strictly disjoint; never reused under any "
             "pairing; no-IR slice; NO unseen-IR guarantee (ALL IRs train)")
print(f"building held eval: {HELD_EVAL_N} pairs from LJSpeech; NOTE: {HELD_NOTE}")
_rngh = np.random.RandomState(RNG_SEED + 999); n_held_noir = max(1, round(NO_IR_FRACTION * HELD_EVAL_N))
_held_ir_stream = [IRS_POOL[i % len(IRS_POOL)] for i in range(HELD_EVAL_N - n_held_noir)]; _rngh.shuffle(_held_ir_stream)
_used_held_sources = set()
for _ir in _held_ir_stream:
    _a, _b = _pick_pair(_rngh, HELD_SOURCES); _add_pair(_a, _b, _ir, IR_KNOBS[_ir], HELD_KEYS, noir=False)
    _used_held_sources |= {_a['recording'], _b['recording']}
for _ in range(n_held_noir):
    _a, _b = _pick_pair(_rngh, HELD_SOURCES); _add_pair(_a, _b, NO_IR_NAME, NOIR_KNOBS, HELD_KEYS, noir=True)
    _used_held_sources |= {_a['recording'], _b['recording']}

_held_recs = {s['recording'] for s in HELD_SOURCES}; _train_recs = {s['recording'] for s in TRAIN_SOURCES}
assert not (_used_train_sources & _held_recs) and not (_used_held_sources & _train_recs)
assert not (_used_train_sources & _used_held_sources), "clip crossed pools!"

def _build(keys):
    X = np.stack([kept_vector(CACHE[k]) for k in keys]).astype(np.float64)
    Y = np.stack([KNOB_Y[k] for k in keys]).astype(np.float64); return X, Y

Xtr, Ytr = _build(TRAIN_KEYS); Xhe, Yhe = _build(HELD_KEYS)
x_min = Xtr.min(axis=0); x_rng = Xtr.max(axis=0) - x_min; x_rng[x_rng < 1e-9] = 1.0
Xn = ((Xtr - x_min) / x_rng).astype(np.float32); Hn = ((Xhe - x_min) / x_rng).astype(np.float32)
Ytr = Ytr.astype(np.float32); Yhe = Yhe.astype(np.float32)
assert np.all(np.isfinite(Xn)) and np.all(np.isfinite(Hn))
NOIR_TR = np.array([NOIR[k] for k in TRAIN_KEYS], dtype=np.float32); NOIR_HE = np.array([NOIR[k] for k in HELD_KEYS], dtype=np.float32)

print(f"train {Xtr.shape} held {Xhe.shape}; train IRs {len(_used_ir)}/{len(IRS_POOL)}; "
      f"no-IR tr {int(NOIR_TR.sum())}/{len(TRAIN_KEYS)} he {int(NOIR_HE.sum())}/{len(HELD_KEYS)}; cached {len(CACHE)}")

np.savez(str(CACHE_PATH), keys=np.array(list(CACHE.keys())),
         matrix=np.stack([CACHE[k] for k in CACHE]).astype(np.float32), blocks=np.array(GB))
KEEP_PATH.write_text(json.dumps({"keep": KEEP_ORDER}, indent=1))
MANIFEST_PATH.write_text(json.dumps(
    {"stage": STAGE, "seed": IR_SEED, "train": IRS, "held": HELD_IRS, "order": IR_ORDER, "held_order": HELD_IR_ORDER,
     "no_ir_name": NO_IR_NAME, "no_ir_fraction": NO_IR_FRACTION, "held_clips": "LJSpeech only; disjoint; never trained; padded",
     "train_roots": [str(r) for r in TRAIN_ROOTS], "held_root": str(HELD_ROOT), "ir_on": "reference_only",
     "strict_loss": bool(STRICT_LOSS), "next_stage": "IR on both reference and input audio"}, indent=1))
np.savez(str(SCALER_PATH), x_min=x_min.astype(np.float64), x_rng=x_rng.astype(np.float64))
print(f"cache → {CACHE_PATH}\nroster → {MANIFEST_PATH}\nscaler → {SCALER_PATH}")
