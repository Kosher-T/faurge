# ══════════════════════════════════════════════════════════════════════════════
# CELL 4 — PAIRS + CACHE (same-clip vectors REUSED, cross pairs fresh) + GATE 1
# ══════════════════════════════════════════════════════════════════════════════
# Pair tuples are (i_dry, i_aim, ir_name) into CLIPS; i_dry == i_aim is a
# same-clip pair (the s4 semantics), anything else is a cross pair. All
# sampler state is INDICES — clip tuples contain numpy arrays, and tuple
# equality on those is ambiguous, so nothing indexes by clip value here.
#
# KEYS (the pack script parses key.split('|')[0] = dry voice and [-1] = IR
# name — both formats keep those two positions)
#   same-clip:  voice|take|lattice|ir              (s4's format)
#   cross:      voiceA|take|lat|X|voiceB|take|lat|ir
#
# The cache starts from s4's eye_cache.npz: every same-clip vector the cross
# rung needs is already in it (125-IR roster x 40 train clips + 400 held
# pairs). Only cross pairs cost extraction. Merge, never overwrite.
import json
import time
import zlib
import numpy as np

ALL_WAVES = {**IR_WAVES, **HELD_IR_WAVES}

EXCLUDED_BLOCKS = ('f0', 'formants', 'snrhnr', 'mfcc_abs')


def candidate_blocks(sample_blocks):
    return [b for b in sample_blocks
            if b not in EXCLUDED_BLOCKS
            and (LEVEL_SAFE is None or b in LEVEL_SAFE)]


_sb = eye_blocks(TRAIN_CLIPS[0][1], TRAIN_CLIPS[0][1])
GB = candidate_blocks(sorted(_sb.keys()))
_offsets, _w = {}, 0
for _b in GB:
    _n = int(np.atleast_1d(_sb[_b]).ravel().size)
    _offsets[_b] = (_w, _w + _n)
    _w += _n
CAND_DIM = _w
print(f"{len(_sb)} candidate blocks, {len(GB)} in the gate vector "
      f"({CAND_DIM} dims)")


def flat_candidate(d):
    return np.concatenate([np.atleast_1d(d[b]).ravel() for b in GB]).astype(np.float32)


def clip_key(c, n):
    return f"{c[0]}|{c[2]}|{c[3]}|{n}"


def pair_key(i_dry, i_aim, n):
    a, b = CLIPS[i_dry], CLIPS[i_aim]
    if i_dry == i_aim:
        return clip_key(a, n)
    return f"{a[0]}|{a[2]}|{a[3]}|{CROSS_KEY_SEP}|{b[0]}|{b[2]}|{b[3]}|{n}"


# ── cache load (merge; block layout identical) ───────────────────────────────
CACHE = {}
_loaded = []
for _cand in ([Path(STAGE_IN)] + [Path(STAGE_OUT)]):
    if not (_cand / 'eye_cache.npz').exists():
        continue
    _z = np.load(str(_cand / 'eye_cache.npz'), allow_pickle=False)
    _keys = list(_z['keys'])
    _mat = _z['matrix']
    assert list(_z['blocks']) == GB, (
        "cached cache has a different block layout — the eyes changed. The "
        "cross rung inherits s4's keep list and cannot trade blocks.")
    CACHE.update({k: _mat[i] for i, k in enumerate(_keys)})
    _loaded.append(f"{_cand} ({len(_keys)})")
if _loaded:
    print(f"cache: loaded {len(CACHE)} pairs from " + " + ".join(_loaded))
else:
    print("cache: cold start — no eye_cache.npz in "
          + ", ".join(str(p) for p in (Path(STAGE_IN), Path(STAGE_OUT))))

# voice coverage: the corpus picks must be the voices whose vectors s4 holds.
# If the corpus re-arranged since the s4 run, this fires BEFORE extraction
# pays for a cache that would silently rebuild on wrong keys.
_CACHE_VOICES = {str(k).split('|')[0] for k in CACHE}
_missing = [v for v in TRAIN_VOICES + HELD_VOICES if v not in _CACHE_VOICES]
assert not _missing, (
    f"voices {_missing} not present in the loaded cache — the s4 run's corpus "
    "differs from this one. Point STAGE_IN at the matching s4 folder.")

# ══════════════════════════════════════════════════════════════════════════════
# CROSS-PAIR SAMPLER — deterministic, budgeted, take-disjoint, side-scoped
# ══════════════════════════════════════════════════════════════════════════════
# For each dry clip: 1 same-voice aim (different TAKE) + CROSS_VOICE_AIMS
# cross-voice aims — all aims drawn from the SAME side (train aims from train
# clips, held aims from held clips): a train pair may never touch held audio.
# Each (dry, aim) is crossed with a seeded rotating subset of its side's IR
# universe. Aim choice is one RandomState in clip order (byte-reproducible);
# IR choice seeds off the pair key (crc32) so a crash re-run re-draws the SAME
# IRs for the same pair.
CLIPS = TRAIN_CLIPS + HELD_CLIPS
CLIP_SIDE = np.array([0] * len(TRAIN_CLIPS) + [1] * len(HELD_CLIPS))
_rng = np.random.RandomState(CROSS_SPLIT_SEED)


def _pick_aims(i_dry, side):
    """Indices of aim clips for a dry clip: 1 same-voice take-disjoint + the
    budgeted cross-voice count, all from the dry clip's own side."""
    dry = CLIPS[i_dry]
    same = [k for k in range(len(CLIPS))
            if CLIP_SIDE[k] == side and CLIPS[k][0] == dry[0]
            and (CLIPS[k][2], CLIPS[k][3]) != (dry[2], dry[3])]
    other = [k for k in range(len(CLIPS))
             if CLIP_SIDE[k] == side and CLIPS[k][0] != dry[0]]
    assert same, (f"no take-disjoint same-voice aim for {dry[0]} take {dry[2]} "
                  f"— the 2-take guard in cell_2 should have caught this")
    assert len(other) >= CROSS_VOICE_AIMS, (
        f"only {len(other)} cross-voice aim(s) for {dry[0]} on side {side}, "
        f"need {CROSS_VOICE_AIMS}")
    first = same[int(_rng.randint(len(same)))]
    # DISTINCT cross aims: drawing with replacement would duplicate both the
    # (dry, aim) pair and its cache keys, so the budget would buy fewer pairs
    # than the count suggests.
    picks = _rng.choice(len(other), size=CROSS_VOICE_AIMS, replace=False)
    return [first] + [other[int(k)] for k in picks]


def _irs_for_pair(i_dry, i_aim, universe, k):
    """k distinct IRs for one (dry, aim) pair — seeded by the pair's key."""
    a, b = CLIPS[i_dry], CLIPS[i_aim]
    ks = f"{a[0]}|{a[2]}|{a[3]}|{CROSS_KEY_SEP}|{b[0]}|{b[2]}|{b[3]}"
    rr = np.random.RandomState(zlib.crc32(ks.encode()) & 0xffffffff)
    return [universe[i] for i in
            sorted(rr.choice(len(universe), size=min(k, len(universe)),
                             replace=False))]


CROSS_TRAIN_TRIPLES, CROSS_HELD_TRIPLES = [], []
if STAGE >= 2:
    for _i in range(len(TRAIN_CLIPS)):
        for _j in _pick_aims(_i, side=0):
            for _n in _irs_for_pair(_i, _j, IR_ORDER[:CROSS_MAX_IRS],
                                    CROSS_IRS_PER_PAIR):
                CROSS_TRAIN_TRIPLES.append((_i, _j, _n))
    for _i in range(len(TRAIN_CLIPS), len(CLIPS)):
        for _j in _pick_aims(_i, side=1):
            for _n in _irs_for_pair(_i, _j, HELD_EVAL_IRS,
                                    CROSS_HELD_IRS_PER_PAIR):
                CROSS_HELD_TRIPLES.append((_i, _j, _n))

TRAIN_TRIPLES = [(i, i, n) for i in range(len(TRAIN_CLIPS)) for n in IR_ORDER]
HELD_TRIPLES = [(len(TRAIN_CLIPS) + k, len(TRAIN_CLIPS) + k, n)
                for k in range(len(HELD_CLIPS)) for n in HELD_EVAL_IRS]

_n_same_tr, _n_x_tr = len(TRAIN_TRIPLES), len(CROSS_TRAIN_TRIPLES)
_n_same_he, _n_x_he = len(HELD_TRIPLES), len(CROSS_HELD_TRIPLES)
print(f"pairs — train same {_n_same_tr} (cached s4), train cross {_n_x_tr}, "
      f"held same {_n_same_he} (cached s4), held cross {_n_x_he}")

# anchors must be fully pre-cached — a partial anchor read means the cache and
# the corpus disagree, and training would silently learn from a subset.
_miss_anchor = [t for t in TRAIN_TRIPLES + HELD_TRIPLES
                if pair_key(*t) not in CACHE]
assert not _miss_anchor, (
    f"{len(_miss_anchor)} anchor pairs missing from the s4 cache "
    f"(e.g. {_miss_anchor[:2]}) — STAGE_IN cache incomplete or corpus changed")

# ── extraction (cross pairs only) ────────────────────────────────────────────


def _extract(triples, tag):
    todo = [t for t in triples if pair_key(*t) not in CACHE]
    print(f"  {tag}: {len(triples)} pairs, {len(todo)} to extract "
          f"({len(triples) - len(todo)} cached)", flush=True)
    done = 0
    _t = time.time()
    for (i, j, n) in triples:
        k = pair_key(i, j, n)
        if k in CACHE:
            continue
        a, b = CLIPS[i][1], CLIPS[j][1]
        CACHE[k] = flat_candidate(eye_blocks(
            a, convolve_clip(b, ALL_WAVES[n])))
        done += 1
        if done and (done % 50 == 0 or done == len(todo)):
            _el = time.time() - _t
            print(f"    {tag}: {done}/{len(todo)}  "
                  f"({_el / done:.2f} s/pair, "
                  f"~{_el / done * (len(todo) - done) / 60:.0f} min left)",
                  flush=True)
    if done:
        print(f"  {tag}: extracted {done} cross pairs in "
              f"{(time.time() - _t) / 60:.1f} min")


if STAGE >= 2:
    _extract(CROSS_TRAIN_TRIPLES, "train cross")
    _extract(CROSS_HELD_TRIPLES, "held cross")
else:
    print("stage 1: no cross extraction (anchors only)")

_keys = sorted(CACHE)
np.savez_compressed(str(CACHE_PATH), keys=np.array(_keys),
                    matrix=np.array([CACHE[k] for k in _keys]),
                    blocks=np.array(GB))
print(f"cache: {len(_keys)} pairs written → {CACHE_PATH} "
      f"({CACHE_PATH.stat().st_size / 1e6:.1f} MB)")

# ══════════════════════════════════════════════════════════════════════════════
# GATE 1 — label truths (on the READ roster) + cross-coverage
# ══════════════════════════════════════════════════════════════════════════════
if RUN_GATE1:
    print(f"\n{'='*68}\nGATE 1 — roster truths + cross coverage\n{'='*68}")
    import itertools
    _K = {n: IR_KNOBS[n].astype(np.float64) for n in ALL_WAVES}

    _close = []
    for a, b in itertools.combinations(sorted(_K), 2):
        _d = float(np.max(np.abs(_K[a] - _K[b])))
        if _d < MIN_PAIR_DIST:
            _close.append((a, b, round(_d, 3)))
    assert not _close, (
        f"IR pairs closer than {MIN_PAIR_DIST} in knob space — a label "
        f"contradiction the s4 generator should have rejected: {_close[:5]}")
    _mind = min(float(np.max(np.abs(_K[a] - _K[b])))
                for a, b in itertools.combinations(sorted(_K), 2))
    _near_id = [n for n, v in _K.items()
                if float(np.max(np.abs(v - IDENTITY))) < MIN_FROM_IDENTITY]
    _g2fail = [n for n, v in _K.items()
               if sum(1 for val in (float(np.max(np.abs(v[:6] - 0.5))),
                                    float(np.max(v[6:14])), float(v[14]),
                                    float(min(v[15], v[16])))
                      if val >= MIN_GROUP_DEV) < 2]
    print(f"  [{len(_K)} IRs] closest knob pair {_mind:.3f} (floor "
          f"{MIN_PAIR_DIST}) — s4's roster rule still holds")
    print(f"  near-identity {_near_id or 'none'}   single-group "
          f"{_g2fail or 'none'} (maker's rules, reported — roster is INPUT)")

    if STAGE >= 2:
        _dry_seen = {i for (i, j, n) in CROSS_TRAIN_TRIPLES}
        _same_take = [1 for (i, j, n) in CROSS_TRAIN_TRIPLES + CROSS_HELD_TRIPLES
                      if CLIPS[i][0] == CLIPS[j][0]
                      and (CLIPS[i][2], CLIPS[i][3]) == (CLIPS[j][2], CLIPS[j][3])]
        _ir_used = {n for (i, j, n) in CROSS_TRAIN_TRIPLES}
        assert len(_dry_seen) == len(TRAIN_CLIPS), (
            f"only {len(_dry_seen)}/{len(TRAIN_CLIPS)} dry clips got cross pairs")
        assert not _same_take, "same-take cross pairs banned, found some"
        _held_voice_mix = {CLIPS[i][0] == CLIPS[j][0]
                           for (i, j, n) in CROSS_TRAIN_TRIPLES}
        _per_dry = {}
        for (i, j, n) in CROSS_TRAIN_TRIPLES:
            _per_dry[i] = _per_dry.get(i, 0) + 1
        # 720 seeded draws over 125 IRs: full coverage is a coin flip, so the
        # gate asks for a working majority and the exact count is printed.
        assert len(_ir_used) >= int(0.9 * len(IR_ORDER)), (
            f"only {len(_ir_used)}/{len(IR_ORDER)} IRs appear in cross pairs — "
            f"the rotation is broken, fix _irs_for_pair")
        print(f"  coverage: {len(_dry_seen)} dry clips, "
              f"{min(_per_dry.values())}-{max(_per_dry.values())} pairs each "
              f"(budget {CROSS_AIMS_PER_DRY}x{CROSS_IRS_PER_PAIR}); same-take 0; "
              f"IRs used {len(_ir_used)}/{len(IR_ORDER)}; aim pools same "
              f"{True in _held_voice_mix}, cross {False in _held_voice_mix}")
    else:
        print("  cross coverage n/a — stage 1")

    # LOO identity diagnostic on the SAME-CLIP anchors (eye space); cross
    # pairs have no analogue — their verdict lives in cell_7's MAE counters.
    _TRAIN_KEYS = [clip_key(c, n) for c in TRAIN_CLIPS for n in IR_ORDER]
    _M = np.array([CACHE[k] for k in _TRAIN_KEYS])
    _mu, _sd = _M.mean(axis=0), _M.std(axis=0) + 1e-12
    _V = {k: (CACHE[k] - _mu) / _sd for k in _TRAIN_KEYS}

    def _cos(a, b):
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na < 1e-9 or nb < 1e-9:
            return 1.0
        return 1.0 - float(a @ b) / (na * nb)

    _NC, _NI = len(TRAIN_CLIPS), len(IR_ORDER)
    _ident = 0
    for _i in range(_NC):
        _ci = TRAIN_CLIPS[_i]
        _others = [TRAIN_CLIPS[j] for j in range(_NC) if j != _i]
        _cent = {n: np.mean([_V[clip_key(_oc, n)] for _oc in _others], axis=0)
                 for n in IR_ORDER}
        for n in IR_ORDER:
            _x = _V[clip_key(_ci, n)]
            _me = _cos(_x, _cent[n])
            _rival_d = min(_cos(_x, _cent[m]) for m in IR_ORDER if m != n)
            if _rival_d > _me:
                _ident += 1
    _tot = _NC * _NI
    print(f"  LOO identity (anchors, diagnostic): {_ident}/{_tot} = "
          f"{_ident / _tot:.1%}")
    with open(CHECKPOINT_DIR / 'gate1.json', 'w') as f:
        json.dump({"min_knob_pair_dist": _mind,
                   "near_identity": _near_id, "single_group": _g2fail,
                   "cross_pairs_train": _n_x_tr,
                   "cross_pairs_held": _n_x_he,
                   "loo_identity": f"{_ident}/{_tot}",
                   "same_take_pairs": 0}, f, indent=1)
else:
    print("GATE 1 skipped (RUN_GATE1=False)")
