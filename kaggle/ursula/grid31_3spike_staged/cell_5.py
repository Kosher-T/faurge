# ══════════════════════════════════════════════════════════════════════════════
# LTAS 512 — GRID31-3SPIKE-STAGED: Generate Dataset (3 bells, 4-step floor, 3 stages)
# ══════════════════════════════════════════════════════════════════════════════
# Per-clip, per-stage generation: S1 wide → S2 adjacent → S3 overlap (floors
# in cell_1 STAGE_MIN_SEP_OCT). Every sample carries a stage id (1/2/3) so
# cell_6 can train cumulatively (2K → 8K → 24K) and cell_7 can autopsy by
# stage. Consolidated file also stores F_params/G_params/clip_idx so cell_6
# can re-synthesize held-out samples for the closed-loop gate.
import time, json
from pathlib import Path as _Path

t_start = time.time()
X_norm = None
Y = None
stage = None
normalizer = None
_shard_cache = {}  # clip_idx -> (raw_degraded_529D, freqs(N,2), gains(N,2), grid(N,31), stage(N,))

# Config fingerprint — stamps every shard and consolidated file so a resume
# can never silently mix data generated under different settings. Stages are
# part of the identity: different floors = different data.
CONFIG_FP = {
    'metric_dim': METRIC_DIM, 'ltas_dim': LTAS_DIM,
    'eq_freq_min': EQ_FREQ_MIN_HZ, 'eq_freq_max': EQ_FREQ_MAX_HZ,
    'male_range': list(MALE_FREQ_RANGE), 'female_range': list(FEMALE_FREQ_RANGE),
    'gain_range': list(EQ_GAIN_RANGE_DB), 'gain_min_abs': EQ_GAIN_MIN_ABS_DB, 'q': EQ_FIXED_Q,
    'hz_indices': list(HZ_FEATURE_INDICES),
    'stages': [[STAGE_NAMES[k], round(STAGE_MIN_SEP_OCT[k], 6), STAGE_PER_CLIP[k]]
               for k in range(3)],
    'n_bells': N_BELLS, 'stack_cap_db': STACK_CAP_DB,
    'grid_n': GRID_N, 'grid_range': [GRID_FMIN_HZ, GRID_FMAX_HZ],
    'grid_db_range': list(GRID_DB_RANGE),
}
_CONFIG_JSON = json.dumps(CONFIG_FP, sort_keys=True)
_N_PER_CLIP = sum(STAGE_PER_CLIP)

def _check_fp(found_json, where):
    try:
        found = json.loads(str(found_json)) if isinstance(found_json, (np.ndarray, str)) else dict(found_json)
        mism = [k for k in CONFIG_FP if found.get(k) != CONFIG_FP[k]]
        if mism:
            print(f"  WARNING: config mismatch in {where}: {mism}")
            print(f"    file: { {k: found.get(k) for k in mism} }")
            print(f"    now:  { {k: CONFIG_FP[k] for k in mism} }")
            return False
        return True
    except Exception as e:
        print(f"  WARNING: could not verify config in {where}: {e}")
        return False

def _load_shards_from_list(files):
    cache = {}
    for sf in files:
        try:
            d = np.load(sf, allow_pickle=True)
        except Exception as e:
            print(f"  skip {sf}: {e}")
            continue
        if 'X_shard' not in d:
            continue
        try:
            ci = int(d['clip_idx']) if 'clip_idx' in d else -1
        except Exception:
            ci = -1
        # staged shards store raw degraded + bell params + grid labels + stage id
        if 'freqs' not in d or 'gains' not in d or 'grid' not in d or 'stage' not in d:
            print(f"  skip {sf}: missing freqs/gains/grid/stage (not a staged shard)")
            continue
        if 'config_json' in d and not _check_fp(d['config_json'], sf):
            print(f"  skip {sf}: generated under different config — will regenerate clip {ci}")
            continue
        cache[ci] = (np.array(d['X_shard']),
                     np.array(d['freqs']).reshape(-1, N_BELLS),
                     np.array(d['gains']).reshape(-1, N_BELLS),
                     np.array(d['grid']).reshape(-1, GRID_N),
                     np.array(d['stage']).reshape(-1).astype(np.int64))
    return cache

def _resolve_dataset(var_name, allow_dir=False):
    """Wired path or bust: return a usable path, or None with a loud reason.

    A set-but-missing path used to fall through silently to fresh generation,
    which looks exactly like the variable being ignored. Never silent now.
    """
    val = globals().get(var_name)
    if not val:
        return None
    p = _Path(val)
    if not p.exists():
        print(f"  WARNING: {var_name}={val} does not exist — ignoring it (fresh generation)")
        return None
    if p.is_file() or allow_dir:
        return p
    inner = p / 'data.npz'
    if inner.is_file():
        print(f"  {var_name} is a directory — using {inner}")
        return inner
    print(f"  WARNING: {var_name}={val} is a directory with no data.npz — ignoring it (fresh generation)")
    return None

_COMPLETE_FILE = _resolve_dataset('COMPLETE_DATASET_PATH')
_PARTIAL_FILE = _resolve_dataset('PARTIAL_DATASET_PATH', allow_dir=True)

if _COMPLETE_FILE is not None:
    print(f"COMPLETE found at {_COMPLETE_FILE} — skipping generation")
    data = np.load(_COMPLETE_FILE, allow_pickle=True)
    if 'config_json' in data:
        _check_fp(data['config_json'], _COMPLETE_FILE)
    else:
        print(f"  WARNING: complete file has no config stamp — cannot verify it matches current settings")
    X_norm, Y = data['X_norm'], data['Y']
    stage = np.array(data['stage']).reshape(-1).astype(np.int64)
    nj = data['normalizer_json'] if 'normalizer_json' in data else data['normalizer']
    if isinstance(nj, np.ndarray): nj = str(nj)
    normalizer = json.loads(nj) if isinstance(nj, str) else dict(nj)
    metric_min = np.array(normalizer['min'], dtype=np.float32)
    metric_range = np.array(normalizer['range'], dtype=np.float32)
    print(f"  Loaded {len(X_norm):,} samples "
          f"(S1 {(stage == 1).sum():,} / S2 {(stage == 2).sum():,} / S3 {(stage == 3).sum():,})")
    # COMPLETE skips generation, but downstream (closed-loop gate) reads
    # F_params/G_params/clip_idx from DATA_DIR/data.npz — mirror it locally
    # so a COMPLETE session leaves the same workspace a fresh run would.
    for _k in ('F_params', 'G_params', 'clip_idx', 'stage'):
        if _k not in data:
            raise KeyError(
                f"COMPLETE file {_COMPLETE_FILE} lacks '{_k}' — the staged run needs "
                f"F_params/G_params/clip_idx/stage (staged files carry them; "
                f"unstaged files don't). Regenerate instead of wiring COMPLETE.")
    _dest = DATA_DIR / 'data.npz'
    if _Path(_COMPLETE_FILE).resolve() != _dest.resolve():
        import shutil
        shutil.copy2(_COMPLETE_FILE, _dest)
        print(f"  Mirrored to {_dest} for the closed-loop gate")
elif _PARTIAL_FILE is not None:
    p = _PARTIAL_FILE
    print(f"PARTIAL found at {p} — resuming")
    # Collect candidate shard files: dir -> all shard_*.npz; file shard_* -> all siblings; else single file
    candidates = []
    if p.is_dir():
        candidates = sorted(p.glob('shard_*.npz'))
        # also allow data.npz partial inside dir
        if not candidates and (p / 'data.npz').exists():
            candidates = [p / 'data.npz']
    elif p.is_file():
        if p.name.startswith('shard_'):
            # load all sibling shards so prefix 0..max is complete (not just this one file)
            candidates = sorted(p.parent.glob('shard_*.npz'))
            print(f"  shard file wired — found {len(candidates)} sibling shard(s) in {p.parent}")
        else:
            candidates = [p]
    # Try shard format first
    _shard_cache = _load_shards_from_list([c for c in candidates if str(c).endswith('.npz') and 'shard_' in str(c)])
    if _shard_cache:
        idxs = sorted(_shard_cache.keys())
        print(f"  Loaded {len(_shard_cache)} shard(s) for clips {idxs} "
              f"({sum(len(v[1]) for v in _shard_cache.values()):,} samples)")
        missing = [i for i in range(len(clean_clips)) if i not in _shard_cache]
        if missing:
            print(f"  Missing clips {missing} will be generated fresh")
        # Normalizer fits on S1 below (fresh or resumed) — nothing to load here.
        # keep X_norm=None so we enter generation/merge branch below
    else:
        # Consolidated file, not shards: usable as COMPLETE, never as PARTIAL.
        # A finished data.npz carries no clip_offset, so "resuming" from it
        # would regenerate everything and double-count. Refuse loudly instead.
        try:
            target = candidates[0] if candidates else p
            part = np.load(str(target), allow_pickle=True)
            keys = list(part.keys())
            if 'X_norm' in part and part['Y'].ndim == 2 and part['Y'].shape[1] == GRID_N:
                print(f"  NOTE: {target} looks like a finished grid data.npz "
                      f"({len(part['X_norm']):,} samples) — wire it as COMPLETE_DATASET_PATH "
                      f"to skip generation, or point PARTIAL at a shard dir to resume. "
                      f"Falling through to fresh generation.")
            else:
                print(f"  WARNING: {target} has keys {keys} — not staged shards "
                      f"(need X_shard/freqs/gains/grid/stage) and not a grid consolidated file "
                      f"(need X_norm/Y[*,{GRID_N}]). Falling through to fresh generation.")
            X_norm = None
        except Exception as e:
            print(f"  WARNING: could not read partial {candidates}: {e} — fresh generation")
            X_norm = None

if X_norm is None:
    print(f"\nGenerating per clip: " + " + ".join(
        f"S{k+1} {STAGE_PER_CLIP[k]}@{STAGE_MIN_SEP_OCT[k]:.2f}oct"
        for k in range(3)) + f" = {_N_PER_CLIP}/clip (× {N_BELLS} bells)...")
    print(f"  (S3 floor 0.0 needs no span; S1 needs ≥{STAGE_MIN_SEP_OCT[0]:.1f} oct span; "
          f"range has {np.log2(EQ_FREQ_MAX_HZ / EQ_FREQ_MIN_HZ):.1f} — feasible)")
    np.random.seed(RNG_SEED)  # reproducible degradation stream

    all_degraded, all_freqs, all_gains, all_grid, all_stage = [], [], [], [], []
    _sources = []  # audit: per-clip 'reused' or 'generated'
    for i, clip in enumerate(clean_clips):
        if i in _shard_cache:
            raw_c, f_c, g_c, gr_c, st_c = _shard_cache[i]
            assert f_c.shape == (_N_PER_CLIP, N_BELLS), \
                f"shard clip {i} has {f_c.shape}, expected ({_N_PER_CLIP}, {N_BELLS})"
            assert gr_c.shape == (_N_PER_CLIP, GRID_N), \
                f"shard clip {i} grid has {gr_c.shape}, expected ({_N_PER_CLIP}, {GRID_N})"
            assert st_c.shape == (_N_PER_CLIP,), \
                f"shard clip {i} stage has {st_c.shape}, expected ({_N_PER_CLIP},)"
            all_degraded.extend([r for r in raw_c])
            all_freqs.extend([tuple(float(x) for x in row) for row in f_c])
            all_gains.extend([tuple(float(x) for x in row) for row in g_c])
            all_grid.extend([row.astype(np.float64) for row in gr_c])
            all_stage.extend([int(s) for s in st_c])
            _sources.append(f"clip{i}=reused")
            print(f"  Clip {i+1}/{len(clean_clips)} ({clip_names[i]}): reused shard ({len(f_c)} samples)")
            continue
        clip_name = clip_names[i]
        _clip_deg, _clip_f, _clip_g, _clip_gr, _clip_st = [], [], [], [], []
        for k in range(3):
            _overflow = 0
            for _ in range(STAGE_PER_CLIP[k]):
                degraded, freqs, gains, capped_ok = degrade_with_eq(
                    clip, clip_name, min_sep_oct=STAGE_MIN_SEP_OCT[k])
                assert len(freqs) == N_BELLS and len(gains) == N_BELLS
                _clip_deg.append(extract_metrics_529d(degraded))
                _clip_f.append(tuple(float(x) for x in freqs))
                _clip_g.append(tuple(float(x) for x in gains))
                _clip_gr.append(grid_labels_from_bells(freqs, gains))
                _clip_st.append(k + 1)
                _overflow += (not capped_ok)
            if _overflow:
                print(f"    S{k+1}: {_overflow}/{STAGE_PER_CLIP[k]} over cap "
                      f"(best-effort least-stacked kept)")
        tmp = DATA_DIR / f'shard_{i}.npz.tmp'
        final = DATA_DIR / f'shard_{i}.npz'
        with open(tmp, 'wb') as f:
            np.savez(f, X_shard=np.array(_clip_deg, dtype=np.float32),
                     freqs=np.array(_clip_f), gains=np.array(_clip_g),
                     grid=np.array(_clip_gr, dtype=np.float64),
                     stage=np.array(_clip_st, dtype=np.int64),
                     clip_idx=i, config_json=_CONFIG_JSON)
        tmp.rename(final)
        all_degraded.extend(_clip_deg)
        all_freqs.extend(_clip_f)
        all_gains.extend(_clip_g)
        all_grid.extend(_clip_gr)
        all_stage.extend(_clip_st)
        _sources.append(f"clip{i}=generated")
        print(f"  Clip {i+1}/{len(clean_clips)} ({clip_name}): {_N_PER_CLIP} — {final.name}")

    all_degraded = np.array(all_degraded, dtype=np.float32)
    all_freqs = np.array(all_freqs, dtype=np.float64)  # (M, N) bells low→high
    all_gains = np.array(all_gains, dtype=np.float32)  # (M, N)
    all_grid = np.array(all_grid, dtype=np.float64)    # (M, 31) dB per band
    stage = np.array(all_stage, dtype=np.int64)        # (M,) stage id 1/2/3
    assert all_freqs.shape[1] == N_BELLS and all_gains.shape[1] == N_BELLS
    assert all_grid.shape[1] == GRID_N and stage.shape == (len(all_degraded),)

    # Separation audit PER STAGE: validates the sampler on the data.
    for k in range(3):
        m = stage == (k + 1)
        _gaps = np.diff(np.log2(all_freqs[m]), axis=1)
        _min_per_sample = _gaps.min(axis=1)
        print(f"  S{k+1} {STAGE_NAMES[k]} sep audit: min {_min_per_sample.min():.3f} oct, "
              f"mean {_gaps.mean():.3f} oct, "
              f"{100 * (_min_per_sample < STAGE_MIN_SEP_OCT[k] - 1e-9).mean():.2f}% below "
              f"{STAGE_MIN_SEP_OCT[k]:.4f} oct floor (n={m.sum():,})")
    # Label audit per stage: S3 overlap stacks same-sign bells the hardest —
    # the cap exists so this line must read ≤ STACK_CAP_DB (else the sampler
    # exhausted CAP_TRIES and kept best-effort; overflow printed per clip).
    for k in range(3):
        m = stage == (k + 1)
        _mx = np.abs(all_grid[m]).max()
        print(f"  S{k+1} label audit: max|band gain| {_mx:.2f} dB "
              f"(cap ±{STACK_CAP_DB:.0f}, map spans {GRID_DB_RANGE})"
              f"{'  OVER CAP — sampler exhausted tries' if _mx > STACK_CAP_DB else ''}")

    # Normalizer fits on STAGE 1 ONLY, then freezes (cell_1 header: honest
    # curriculum — S2/S3 stats never leak into the input map).
    _s1 = all_degraded[stage == 1].copy()
    for idx in HZ_FEATURE_INDICES:
        _s1[:, idx] = np.log1p(_s1[:, idx])
    _lo = _s1.min(axis=0).astype(np.float64)
    _rng = (_s1.max(axis=0) - _lo).astype(np.float64)
    _rng[_rng < 1e-6] = 1.0  # constant dims map to 0, never divide by zero
    normalizer = {'min': _lo.astype(np.float32).tolist(),
                  'range': _rng.astype(np.float32).tolist(),
                  'hz_log_indices': list(HZ_FEATURE_INDICES)}
    metric_min = np.array(normalizer['min'], dtype=np.float32)
    metric_range = np.array(normalizer['range'], dtype=np.float32)
    with open(DATA_DIR / 'normalizer.json', 'w') as f:
        json.dump(normalizer, f)
    print(f"  Normalizer fit on S1 ({(stage == 1).sum():,} samples), frozen for S2/S3")

    for idx in normalizer['hz_log_indices']:
        all_degraded[:, idx] = np.log1p(all_degraded[:, idx])

    X_norm = (all_degraded - metric_min) / metric_range
    Y = normalize_grid_db(all_grid).astype(np.float32)
    # Closed-loop keys: re-synthesize held-out repairs in cell_6
    clip_idx_arr = np.repeat(np.arange(len(clean_clips)), _N_PER_CLIP)

    expected = len(clean_clips) * _N_PER_CLIP
    assert len(X_norm) == expected, f"got {len(X_norm)} samples, expected {expected} — resume merge is broken"
    print(f"  Audit: {' '.join(_sources)}  →  {len(X_norm):,} samples total "
          f"(S1 {(stage == 1).sum():,} / S2 {(stage == 2).sum():,} / S3 {(stage == 3).sum():,})")

    consolidated = DATA_DIR / 'data.npz'
    tmp_c = DATA_DIR / 'data.npz.tmp'
    with open(tmp_c, 'wb') as f:
        np.savez(f, X_norm=X_norm, Y=Y, stage=stage, normalizer_json=json.dumps(normalizer),
                 config_json=_CONFIG_JSON,
                 F_params=all_freqs, G_params=all_gains, clip_idx=clip_idx_arr)
    tmp_c.rename(consolidated)
    print(f"\nConsolidated saved to {consolidated} ({len(X_norm):,} samples)")
    print(f"  Closed-loop keys: F_params {all_freqs.shape}, G_params {all_gains.shape}, "
          f"clip_idx {clip_idx_arr.shape}, stage {stage.shape}")
else:
    print(f"\nUsing pre-loaded dataset: X_norm {X_norm.shape}, Y {Y.shape}, "
          f"stage S1 {(stage == 1).sum():,} / S2 {(stage == 2).sum():,} / S3 {(stage == 3).sum():,}")

elapsed = time.time() - t_start
print(f"\nDataset ready: {elapsed:.0f}s ({elapsed/60:.1f}min)")
print(f"X_norm {X_norm.shape}  Y {Y.shape}  stage {stage.shape}")
print(f"Input range [{X_norm.min():.3f}, {X_norm.max():.3f}]")
