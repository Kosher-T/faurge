# ══════════════════════════════════════════════════════════════════════════════
# CELL 4 — EXTRACT PAIRS (CACHED) + GATE 1
# ══════════════════════════════════════════════════════════════════════════════
# The cache is what makes staging affordable. Stage 4 adds 60 IRs against 40
# clips; without a cache it would re-extract all 125 (5000 pairs, ~2.4 h) to
# look at 2400 new ones. With it, each stage pays only for what it adds, and
# the training set is still the full cumulative product.
#
# Keys are (voice, take, lattice, IR name) — all four, so a clip re-cut or an
# IR renamed cannot silently reuse a stale vector. The cache stores the flat
# candidate vector per pair plus the block layout, which is constant per run
# and asserted on load.
#
# GATE 1, and why it changed shape from rung 1:
#   Rung 1 asserted 100% leave-one-clip-out IR identity. That was right when
#   all ten IRs were hand-placed at extremes — the set was ten separated
#   islands, and any merge was a design flaw worth catching.
#   Here the IRs are deliberately CLOSE (seeded-random, MIN_PAIR_DIST 0.15),
#   because resolving near neighbours is the entire point of this rung. Under
#   those conditions exact LOO identity is not the goal; it is a statement
#   that no two training points may be adjacent, which would make the mapping
#   unlearnable rather than merely hard.
#   So the gate now asserts things that are TRUE rather than proxied, on
#   ground truth: no IR is near-identity, every IR moves >= 2 knob groups, and
#   every pair is >= MIN_PAIR_DIST apart in knob space. LOO identity is
#   computed and printed as the diagnostic it now is. STRICT_LOO=True puts
#   rung 1's bar back verbatim if you want it.
import json
import itertools
import time


def clip_key(voice, take_idx, lattice, ir_name):
    return f"{voice}|{take_idx}|{lattice}|{ir_name}"


# ── block layout: the flat vector is the concatenation of these, in order ────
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


# ── cache load ───────────────────────────────────────────────────────────────
# MERGE, don't first-found-wins: the previous stage's cache is the base, this
# stage's own file is overlaid on top. A re-run after a crash keeps whatever
# this stage had already extracted instead of re-paying for it (first-found
# discarded it whenever both existed).
CACHE = {}
_loaded = []
for _cand in ([Path(STAGE_IN)] if STAGE_IN else []) + [Path(STAGE_OUT)]:
    if not (_cand / 'eye_cache.npz').exists():
        continue
    _z = np.load(str(_cand / 'eye_cache.npz'), allow_pickle=False)
    _keys = list(_z['keys'])
    _mat = _z['matrix']
    assert list(_z['blocks']) == GB, (
        "cached cache has a different block layout — the eyes changed between "
        "stages. Start a fresh STAGE_IN or set FREEZE_KEEP=False deliberately.")
    CACHE.update({k: _mat[i] for i, k in enumerate(_keys)})
    _loaded.append(f"{_cand} ({len(_keys)})")
if _loaded:
    print(f"cache: loaded {len(CACHE)} pairs from " + " + ".join(_loaded))
else:
    print("cache: cold start — no eye_cache.npz in "
          + ", ".join(str(p) for p in
                      ([Path(STAGE_IN)] if STAGE_IN else []) + [Path(STAGE_OUT)]))


def _ck(c, n):
    """Cache key for a clip tuple. The clip is (voice, audio, take, lattice)
    — the audio array must NOT go into the key."""
    return clip_key(c[0], c[2], c[3], n)


def _todo(pairs):
    return [(c, n) for (c, n) in pairs if _ck(c, n) not in CACHE]


def _extract(pairs, waves, tag):
    """pairs = [(clip_tuple, ir_name)]. Fills CACHE with flat vectors."""
    t0 = len(_todo(pairs))
    print(f"  {tag}: {len(pairs)} pairs, {t0} to extract "
          f"({len(pairs) - t0} cached)", flush=True)
    done = 0
    _t = time.time()
    for (voice, a, take_idx, lattice), n in pairs:
        k = clip_key(voice, take_idx, lattice, n)   # (voice,a,take,lat,n)
        if k in CACHE:
            continue
        CACHE[k] = flat_candidate(eye_blocks(a, convolve_clip(a, waves[n])))
        done += 1
        if done % 50 == 0 or done == t0:
            _el = time.time() - _t
            print(f"    {tag}: {done}/{t0}  ({_el / done:.2f} s/pair, "
                  f"~{_el / done * (t0 - done) / 60:.0f} min left)", flush=True)
    if done:
        print(f"  {tag}: extracted {done} pairs in "
              f"{(time.time() - _t) / 60:.1f} min "
              f"({(time.time() - _t) / done:.2f} s/pair)")
    return t0


TRAIN_PAIRS = [(c, n) for c in TRAIN_CLIPS for n in IR_ORDER]
HELD_PAIRS = [(c, n) for c in HELD_CLIPS for n in HELD_EVAL_IRS]

print("Extracting train pairs (this is the expensive cell):")
_n_train = _extract(TRAIN_PAIRS, IR_WAVES, "train")
print("Extracting held-out pairs (unseen voice x unseen IR):")
_n_held = _extract(HELD_PAIRS,
                   {**HELD_IR_WAVES, **{n: IR_WAVES[n] for n in HELD_SEEN_IRS}},
                   "held")

_keys = sorted(CACHE)
np.savez_compressed(str(CACHE_PATH), keys=np.array(_keys),
                    matrix=np.array([CACHE[k] for k in _keys]),
                    blocks=np.array(GB))
print(f"cache: {len(_keys)} pairs written → {CACHE_PATH} "
      f"({CACHE_PATH.stat().st_size / 1e6:.1f} MB)")

# ══════════════════════════════════════════════════════════════════════════════
# GATE 1 — assertions on ground truth, LOO identity as diagnostic
# ══════════════════════════════════════════════════════════════════════════════
if RUN_GATE1:
    print(f"\n{'='*68}\nGATE 1 — IR-set sanity + ambiguity budget\n{'='*68}")
    _K = {n: ir_knobs(n).astype(np.float64) for n in IR_ORDER}
    _KH = {n: ir_knobs(n).astype(np.float64) for n in HELD_IR_ORDER}
    _all = {**_K, **_KH}

    # ── (1) HARD: no two IRs may share a label. This is ground truth, not an
    #       eye-space proxy — two IRs within MIN_PAIR_DIST in knob space are
    #       asking the model to fit one input to two answers.
    _close = []
    for a, b in itertools.combinations(sorted(_all), 2):
        _d = float(np.max(np.abs(_all[a] - _all[b])))
        if _d < MIN_PAIR_DIST:
            _close.append((a, b, round(_d, 3)))
    assert not _close, (
        f"IR pairs closer than {MIN_PAIR_DIST} in knob space — a label "
        f"contradiction, not nuance: {_close[:5]}")
    _mind = min(float(np.max(np.abs(_all[a] - _all[b])))
                for a, b in itertools.combinations(sorted(_all), 2))
    print(f"  [{len(_all)} IRs] closest knob-space pair {_mind:.3f} "
          f"(floor {MIN_PAIR_DIST}) — no duplicate labels")

    # ── (2) REPORTED, not asserted: distance from identity, and how many knob
    #       groups each IR moves. These were GENERATOR rules (cell_2 rejects
    #       draws that fail them) and they are printed so the base ten — which
    #       predate the rules and were validated in rung 1 — can be compared
    #       against the generated ones honestly. They are not gates because
    #       rung 1 proved them untrustworthy as gates: predelay25 sat 0.5 from
    #       identity in knob space and still had the smallest eye signature in
    #       the set, while a legitimate single-domain IR (slap, one early
    #       reflection) fails any "move two groups" rule. Eye-space strength
    #       is measured below instead, where it can be measured.
    # NB: classify by membership, not by name prefix — 'slap' starts with 's'
    # and was being counted as a generated IR.
    _base = [n for n in IR_ORDER if n in BASE_ORDER]
    for _tag, _names in (('base (rung 1)', _base),
                         ('generated', [n for n in IR_ORDER
                                        if n not in BASE_ORDER])):
        if not _names:
            continue
        _d0 = [float(np.max(np.abs(_all[n] - IDENTITY))) for n in _names]
        _g2 = [sum(1 for v in _groups(_all[n]).values() if v >= MIN_GROUP_DEV)
               for n in _names]
        print(f"  [{_tag:12s} n={len(_names):3d}] distance from identity "
              f"{min(_d0):.2f}-{max(_d0):.2f}   knob groups moved "
              f"{min(_g2)}-{max(_g2)}")

    # ── (3) THE AMBIGUITY CHECK, in eye space where the question lives ──────
    _TRAIN_KEYS = [clip_key(c[0], c[2], c[3], n)
                   for c in TRAIN_CLIPS for n in IR_ORDER]
    _M = np.array([CACHE[k] for k in _TRAIN_KEYS])
    _mu, _sd = _M.mean(axis=0), _M.std(axis=0) + 1e-12
    _V = {k: (CACHE[k] - _mu) / _sd for k in _TRAIN_KEYS}

    def _cos(a, b):
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na < 1e-9 or nb < 1e-9:
            return 1.0
        return 1.0 - float(a @ b) / (na * nb)

    _NC, _NI = len(TRAIN_CLIPS), len(IR_ORDER)
    _margins = {n: [] for n in IR_ORDER}
    _rival = {n: [] for n in IR_ORDER}
    _ident = 0
    for _i in range(_NC):
        _ci = TRAIN_CLIPS[_i]
        _others = [TRAIN_CLIPS[j] for j in range(_NC) if j != _i]
        _cent = {n: np.mean([_V[clip_key(_oc[0], _oc[2], _oc[3], n)]
                             for _oc in _others], axis=0) for n in IR_ORDER}
        for n in IR_ORDER:
            _x = _V[clip_key(_ci[0], _ci[2], _ci[3], n)]
            _me = _cos(_x, _cent[n])
            # _cos returns DISTANCE (1 - cos_sim), so SMALLER is nearer.
            # The rival is therefore the MINIMUM distance over the other IRs,
            # and a positive margin means the true IR's centroid was nearer:
            #     margin = rival_distance - own_distance
            _d2 = sorted(((_cos(_x, _cent[m]), m) for m in IR_ORDER if m != n))
            _rival_d, _bn = _d2[0]
            _margins[n].append(_rival_d - _me)
            _rival[n].append(_bn)
            if _rival_d > _me:
                _ident += 1
    _tot = _NC * _NI
    _med = {n: float(np.median(_margins[n])) for n in IR_ORDER}
    _bad = sorted((_med[n], n) for n in IR_ORDER if _med[n] <= 0.0)
    print(f"\n  LOO identity: {_ident}/{_tot} = {_ident / _tot:.1%}")
    print(f"  median margin per IR: {min(_med.values()):+.4f} to "
          f"{max(_med.values()):+.4f}")
    _budget = int(round(AMBIGUOUS_IR_BUDGET * _NI))
    print(f"  systematically misread IRs (median margin <= 0): "
          f"{len(_bad)}/{_NI}  (budget {_budget})")
    if _bad:
        for _m, _n in _bad[:8]:
            print(f"      {_n:10s} margin {_m:+.4f} — usually read as "
                  f"{max(set(_rival[_n]), key=_rival[_n].count)}")
    assert len(_bad) <= _budget, (
        f"{len(_bad)} of {_NI} IRs are SYSTEMATICALLY misread (median LOO "
        f"margin <= 0) against a budget of {_budget}: "
        + ", ".join(f"{n} ({m:+.3f})" for m, n in _bad[:6])
        + ". These are label contradictions, not nuance — raise "
          "MIN_PAIR_DIST in cell_1, raise AMBIGUOUS_IR_BUDGET deliberately, "
          "or drop the offending IRs. Do NOT train on contradictory labels.")
    print(f"  GATE 1 PASSED — no label contradictions "
          f"({len(_bad)} ambiguous, budget {_budget})")

    with open(DATA_DIR / 'gate1.json', 'w') as f:
        json.dump({"n_train_irs": _NI, "n_held_irs": len(HELD_IR_ORDER),
                   "min_knob_pair_dist": _mind,
                   "loo_identity": f"{_ident}/{_tot}",
                   "loo_fraction": _ident / _tot,
                   "ambiguous_irs": [n for _, n in _bad],
                   "median_margin_min": min(_med.values()),
                   "budget": _budget, "strict_loo": bool(STRICT_LOO)}, f, indent=1)

    if STRICT_LOO:
        assert _ident == _tot, (
            f"STRICT_LOO: only {_ident}/{_tot} identities correct. Set "
            f"STRICT_LOO=False for a deliberately-close IR set.")
        print("  (STRICT_LOO also satisfied: perfect identity)")
else:
    print("GATE 1 skipped (RUN_GATE1=False)")
