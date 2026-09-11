# ══════════════════════════════════════════════════════════════════════════════
# LTAS 512 — GRID31-5SPIKE: Generate Dataset (529D → 31 band gains, 5 bells)
# ══════════════════════════════════════════════════════════════════════════════
# Same bells as 5spike, analytic grid labels. Consolidated file also stores
# F_params/G_params/clip_idx so cell_6 can re-synthesize held-out samples
# for the closed-loop gate (metrics alone can't run the repair).
import time, json
from pathlib import Path as _Path

t_start = time.time()
X_norm = None
Y = None
normalizer = None
_shard_cache = {}  # clip_idx -> (raw_degraded_529D, freqs(N,5), gains(N,5), grid(N,31))

# Config fingerprint — stamps every shard and consolidated file so a resume
# can never silently mix data generated under different settings.
CONFIG_FP = {
    'metric_dim': METRIC_DIM, 'ltas_dim': LTAS_DIM,
    'eq_freq_min': EQ_FREQ_MIN_HZ, 'eq_freq_max': EQ_FREQ_MAX_HZ,
    'male_range': list(MALE_FREQ_RANGE), 'female_range': list(FEMALE_FREQ_RANGE),
    'gain_range': list(EQ_GAIN_RANGE_DB), 'gain_min_abs': EQ_GAIN_MIN_ABS_DB, 'q': EQ_FIXED_Q,
    'hz_indices': list(HZ_FEATURE_INDICES),
    'n_base': DEGRADATIONS_PER_CLIP, 'n_over': OVERSAMPLE_PER_GENDER,
    'n_bells': N_BELLS, 'min_sep_oct': MIN_SEP_OCT,
    'grid_n': GRID_N, 'grid_range': [GRID_FMIN_HZ, GRID_FMAX_HZ],
    'grid_db_range': list(GRID_DB_RANGE),
}
_CONFIG_JSON = json.dumps(CONFIG_FP, sort_keys=True)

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
        # grid31 shards store raw degraded + bell params + analytic grid labels
        if 'freqs' not in d or 'gains' not in d or 'grid' not in d:
            print(f"  skip {sf}: missing freqs/gains/grid (not a grid31 shard)")
            continue
        if 'config_json' in d and not _check_fp(d['config_json'], sf):
            print(f"  skip {sf}: generated under different config — will regenerate clip {ci}")
            continue
        cache[ci] = (np.array(d['X_shard']),
                       np.array(d['freqs']).reshape(-1, N_BELLS),
                       np.array(d['gains']).reshape(-1, N_BELLS),
                       np.array(d['grid']).reshape(-1, GRID_N))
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
    nj = data['normalizer_json'] if 'normalizer_json' in data else data['normalizer']
    if isinstance(nj, np.ndarray): nj = str(nj)
    normalizer = json.loads(nj) if isinstance(nj, str) else dict(nj)
    metric_min = np.array(normalizer['min'], dtype=np.float32)
    metric_range = np.array(normalizer['range'], dtype=np.float32)
    print(f"  Loaded {len(X_norm):,} samples")
    # COMPLETE skips generation, but downstream (closed-loop gate) reads
    # F_params/G_params/clip_idx from DATA_DIR/data.npz — mirror it locally
    # so a COMPLETE session leaves the same workspace a fresh run would.
    for _k in ('F_params', 'G_params', 'clip_idx'):
        if _k not in data:
            raise KeyError(
                f"COMPLETE file {_COMPLETE_FILE} lacks '{_k}' — the closed-loop gate "
                f"needs F_params/G_params/clip_idx (grid-family files carry them; "
                f"tuple-era files don't). Regenerate instead of wiring COMPLETE.")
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
        # Normalizer comes from pretrained (same ruler) — shards are raw
        with open(PRETRAINED_NORMALIZER_PATH) as f:
            normalizer = json.load(f)
        metric_min = np.array(normalizer['min'], dtype=np.float32)
        metric_range = np.array(normalizer['range'], dtype=np.float32)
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
                print(f"  NOTE: {target} looks like a finished grid31 data.npz "
                      f"({len(part['X_norm']):,} samples) — wire it as COMPLETE_DATASET_PATH "
                      f"to skip generation, or point PARTIAL at a shard dir to resume. "
                      f"Falling through to fresh generation.")
            else:
                print(f"  WARNING: {target} has keys {keys} — not grid31 shards "
                      f"(need X_shard/freqs/gains/grid) and not a grid31 consolidated file "
                      f"(need X_norm/Y[*,{GRID_N}]). Falling through to fresh generation.")
            X_norm = None
        except Exception as e:
            print(f"  WARNING: could not read partial {candidates}: {e} — fresh generation")
            X_norm = None

if X_norm is None:
    # Need normalizer if not already loaded from partial shards
    if normalizer is None:
        with open(PRETRAINED_NORMALIZER_PATH) as f:
            normalizer = json.load(f)
        metric_min = np.array(normalizer['min'], dtype=np.float32)
        metric_range = np.array(normalizer['range'], dtype=np.float32)
        print(f"Loaded 529D normalizer (hz_log_indices={normalizer['hz_log_indices']})")
        with open(DATA_DIR / 'normalizer.json', 'w') as f:
            json.dump(normalizer, f)
    else:
        # ensure pass-through copy exists
        with open(DATA_DIR / 'normalizer.json', 'w') as f:
            json.dump(normalizer, f)

    n_base, n_over = DEGRADATIONS_PER_CLIP, OVERSAMPLE_PER_GENDER
    print(f"\nGenerating {n_base} base + {n_over} oversampled per clip (× {N_BELLS} bells, min sep {MIN_SEP_OCT} oct)...")
    print(f"  ({N_BELLS} bells at {MIN_SEP_OCT} oct need ≥{(N_BELLS - 1) * MIN_SEP_OCT:.1f} oct span; "
          f"range has {np.log2(EQ_FREQ_MAX_HZ / EQ_FREQ_MIN_HZ):.1f} — feasible)")
    np.random.seed(RNG_SEED)  # reproducible degradation stream

    all_degraded, all_freqs, all_gains, all_grid = [], [], [], []
    _sources = []  # audit: per-clip 'reused' or 'generated'
    for i, clip in enumerate(clean_clips):
        if i in _shard_cache:
            raw_c, f_c, g_c, gr_c = _shard_cache[i]
            assert f_c.shape == (n_base + n_over, N_BELLS), \
                f"shard clip {i} has {f_c.shape}, expected ({n_base + n_over}, {N_BELLS})"
            assert gr_c.shape == (n_base + n_over, GRID_N), \
                f"shard clip {i} grid has {gr_c.shape}, expected ({n_base + n_over}, {GRID_N})"
            all_degraded.extend([r for r in raw_c])
            all_freqs.extend([tuple(float(x) for x in row) for row in f_c])
            all_gains.extend([tuple(float(x) for x in row) for row in g_c])
            all_grid.extend([row.astype(np.float64) for row in gr_c])
            _sources.append(f"clip{i}=reused")
            print(f"  Clip {i+1}/{len(clean_clips)} ({clip_names[i]}): reused shard ({len(f_c)} samples)")
            continue
        clip_name = clip_names[i]
        for _ in range(n_base + n_over):
            degraded, freqs, gains = degrade_with_eq(clip, clip_name)
            assert len(freqs) == N_BELLS and len(gains) == N_BELLS
            all_degraded.append(extract_metrics_529d(degraded))
            all_freqs.append(tuple(float(x) for x in freqs))
            all_gains.append(tuple(float(x) for x in gains))
            all_grid.append(grid_labels_from_bells(freqs, gains))
        tmp = DATA_DIR / f'shard_{i}.npz.tmp'
        final = DATA_DIR / f'shard_{i}.npz'
        shard_deg = np.array(all_degraded[-(n_base + n_over):], dtype=np.float32)
        shard_f = np.array(all_freqs[-(n_base + n_over):])
        shard_g = np.array(all_gains[-(n_base + n_over):])
        shard_gr = np.array(all_grid[-(n_base + n_over):], dtype=np.float64)
        with open(tmp, 'wb') as f:
            np.savez(f, X_shard=shard_deg, freqs=shard_f, gains=shard_g, grid=shard_gr,
                     clip_idx=i, config_json=_CONFIG_JSON)
        tmp.rename(final)
        _sources.append(f"clip{i}=generated")
        print(f"  Clip {i+1}/{len(clean_clips)} ({clip_name}): {n_base + n_over} — {final.name}")

    all_degraded = np.array(all_degraded, dtype=np.float32)
    all_freqs = np.array(all_freqs, dtype=np.float64)  # (M, N) bells low→high
    all_gains = np.array(all_gains, dtype=np.float32)  # (M, N)
    all_grid = np.array(all_grid, dtype=np.float64)    # (M, 31) dB per band
    assert all_freqs.shape[1] == N_BELLS and all_gains.shape[1] == N_BELLS
    assert all_grid.shape[1] == GRID_N

    # Separation audit: validates the sampler (fresh or resumed) on the data
    if N_BELLS > 1:
        _gaps = np.diff(np.log2(all_freqs), axis=1)
        _min_per_sample = _gaps.min(axis=1)
        print(f"  Sep audit: min {_min_per_sample.min():.3f} oct, mean {_gaps.mean():.3f} oct, "
              f"{100 * (_min_per_sample < MIN_SEP_OCT).mean():.2f}% samples below {MIN_SEP_OCT} oct floor")
    else:
        print("  Sep audit: n/a (single bell — no pairs)")
    print(f"  Label audit: max|band gain| {np.abs(all_grid).max():.2f} dB "
          f"(map spans {GRID_DB_RANGE} — no clipping, linear map is exact anywhere)")

    for idx in normalizer['hz_log_indices']:
        all_degraded[:, idx] = np.log1p(all_degraded[:, idx])

    X_norm = (all_degraded - metric_min) / metric_range
    Y = normalize_grid_db(all_grid).astype(np.float32)
    # Closed-loop keys: re-synthesize held-out repairs in cell_6
    clip_idx_arr = np.repeat(np.arange(len(clean_clips)), n_base + n_over)

    expected = len(clean_clips) * (n_base + n_over)
    assert len(X_norm) == expected, f"got {len(X_norm)} samples, expected {expected} — resume merge is broken"
    print(f"  Audit: {' '.join(_sources)}  →  {len(X_norm):,} samples total")

    consolidated = DATA_DIR / 'data.npz'
    tmp_c = DATA_DIR / 'data.npz.tmp'
    with open(tmp_c, 'wb') as f:
        np.savez(f, X_norm=X_norm, Y=Y, normalizer_json=json.dumps(normalizer),
                 config_json=_CONFIG_JSON,
                 F_params=all_freqs, G_params=all_gains, clip_idx=clip_idx_arr)
    tmp_c.rename(consolidated)
    print(f"\nConsolidated saved to {consolidated} ({len(X_norm):,} samples)")
    print(f"  Closed-loop keys: F_params {all_freqs.shape}, G_params {all_gains.shape}, "
          f"clip_idx {clip_idx_arr.shape}")
else:
    print(f"\nUsing pre-loaded dataset: X_norm {X_norm.shape}, Y {Y.shape}")

elapsed = time.time() - t_start
print(f"\nDataset ready: {elapsed:.0f}s ({elapsed/60:.1f}min)")
print(f"X_norm {X_norm.shape}  Y {Y.shape}")
print(f"Input range [{X_norm.min():.3f}, {X_norm.max():.3f}]")
