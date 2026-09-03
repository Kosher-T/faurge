# ══════════════════════════════════════════════════════════════════════════════
# LTAS 512 — 5-SPIKE: Generate Dataset (529D → 5×(freq, gain))
# ══════════════════════════════════════════════════════════════════════════════
import time, json
from pathlib import Path as _Path

t_start = time.time()
X_norm = None
Y = None
normalizer = None
_resume_offset = 0
_shard_cache = {}  # clip_idx -> (raw_degraded_529D, freqs, gains)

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
        # 2spike shards store raw degraded + freqs/gains as (N, 2) pairs, low→high
        if 'freqs' not in d or 'gains' not in d:
            print(f"  skip {sf}: missing freqs/gains (not a 2spike shard)")
            continue
        if 'config_json' in d and not _check_fp(d['config_json'], sf):
            print(f"  skip {sf}: generated under different config — will regenerate clip {ci}")
            continue
        cache[ci] = (np.array(d['X_shard']),
                       np.array(d['freqs']).reshape(-1, N_BELLS),
                       np.array(d['gains']).reshape(-1, N_BELLS))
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
        _resume_offset = 0  # we iterate all clips, reusing cached ones
        # Normalizer comes from pretrained (same ruler) — shards are raw
        with open(PRETRAINED_NORMALIZER_PATH) as f:
            normalizer = json.load(f)
        metric_min = np.array(normalizer['min'], dtype=np.float32)
        metric_range = np.array(normalizer['range'], dtype=np.float32)
        # keep X_norm=None so we enter generation/merge branch below
    else:
        # Fall back to consolidated-prefix format (X_norm/Y/clip_offset)
        try:
            part = np.load(str(candidates[0]), allow_pickle=True)
            if 'X_norm' in part:
                X_norm = part['X_norm']
                Y = part['Y']
                _resume_offset = int(part['clip_offset']) if 'clip_offset' in part else 0
                nj = part['normalizer_json'] if 'normalizer_json' in part else part['normalizer']
                if isinstance(nj, np.ndarray): nj = str(nj)
                normalizer = json.loads(nj) if isinstance(nj, str) else dict(nj)
                metric_min = np.array(normalizer['min'], dtype=np.float32)
                metric_range = np.array(normalizer['range'], dtype=np.float32)
                print(f"  Loaded consolidated prefix {len(X_norm):,} samples, offset {_resume_offset}")
                # Convert to raw-resume by keeping prefix normalized and generating remainder below.
                # Stash prefix to concat after generation.
                _prefix_X = np.array(X_norm)
                _prefix_Y = np.array(Y)
                X_norm = None  # force generation branch; will concat at end
            else:
                print(f"  WARNING: {candidates[0]} has keys {list(part.keys())} — expected X_shard or X_norm; falling through to fresh")
                X_norm = None
        except Exception as e:
            print(f"  WARNING: could not read partial {candidates}: {e} — fresh generation")
            X_norm = None

if X_norm is None and '_prefix_X' not in dir():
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
    print(f"  (5 bells at 1.0 oct need ≥4 oct span; range has {np.log2(EQ_FREQ_MAX_HZ / EQ_FREQ_MIN_HZ):.1f} — feasible)")
    np.random.seed(RNG_SEED)  # reproducible degradation stream

    all_degraded, all_freqs, all_gains = [], [], []
    _sources = []  # audit: per-clip 'reused' or 'generated'
    for i, clip in enumerate(clean_clips):
        if i in _shard_cache:
            raw_c, f_c, g_c = _shard_cache[i]
            assert f_c.shape == (n_base + n_over, N_BELLS), \
                f"shard clip {i} has {f_c.shape}, expected ({n_base + n_over}, {N_BELLS})"
            all_degraded.extend([r for r in raw_c])
            all_freqs.extend([tuple(float(x) for x in row) for row in f_c])
            all_gains.extend([tuple(float(x) for x in row) for row in g_c])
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
        tmp = DATA_DIR / f'shard_{i}.npz.tmp'
        final = DATA_DIR / f'shard_{i}.npz'
        shard_deg = np.array(all_degraded[-(n_base + n_over):], dtype=np.float32)
        shard_f = np.array(all_freqs[-(n_base + n_over):])
        shard_g = np.array(all_gains[-(n_base + n_over):])
        with open(tmp, 'wb') as f:
            np.savez(f, X_shard=shard_deg, freqs=shard_f, gains=shard_g, clip_idx=i,
                     config_json=_CONFIG_JSON)
        tmp.rename(final)
        _sources.append(f"clip{i}=generated")
        print(f"  Clip {i+1}/{len(clean_clips)} ({clip_name}): {n_base + n_over} — {final.name}")

    all_degraded = np.array(all_degraded, dtype=np.float32)
    all_freqs = np.array(all_freqs, dtype=np.float64)  # (M, N) bells low→high
    all_gains = np.array(all_gains, dtype=np.float32)  # (M, N)
    assert all_freqs.shape[1] == N_BELLS and all_gains.shape[1] == N_BELLS

    # Separation audit: validates the sampler (fresh or resumed) on the data
    _gaps = np.diff(np.log2(all_freqs), axis=1)
    _min_per_sample = _gaps.min(axis=1)
    print(f"  Sep audit: min {_min_per_sample.min():.3f} oct, mean {_gaps.mean():.3f} oct, "
          f"{100 * (_min_per_sample < MIN_SEP_OCT).mean():.2f}% samples below {MIN_SEP_OCT} oct floor")

    for idx in normalizer['hz_log_indices']:
        all_degraded[:, idx] = np.log1p(all_degraded[:, idx])

    X_norm = (all_degraded - metric_min) / metric_range
    cols = []
    for b in range(N_BELLS):
        cols.append(normalize_freq(all_freqs[:, b]).astype(np.float32))
        cols.append(normalize_gain_db(all_gains[:, b]))
    Y = np.stack(cols, axis=1)

    # If we had a consolidated normalized prefix (Mode B), concat it
    if '_prefix_X' in dir() and _prefix_X is not None:
        # _prefix_X already normalized with same normalizer; new X_norm covers clips [_resume_offset:].
        # But our loop above regenerated from 0 when _shard_cache empty — avoid double count:
        # In Mode B we should only have generated clips [_resume_offset:]. Our loop did that only if we skipped.
        # Since we looped all clips here, trim to remainder then concat.
        # Simplest correct: keep prefix + remainder-only new arrays.
        # Recompute: new arrays currently contain ALL clips (we didn't skip). To avoid complexity,
        # just use freshly generated full arrays and drop prefix (fresh is complete).
        print(f"  Note: consolidated prefix present but fresh full generation completed — using fresh ({len(X_norm):,})")
        pass

    expected = len(clean_clips) * (n_base + n_over)
    assert len(X_norm) == expected, f"got {len(X_norm)} samples, expected {expected} — resume merge is broken"
    print(f"  Audit: {' '.join(_sources)}  →  {len(X_norm):,} samples total")

    consolidated = DATA_DIR / 'data.npz'
    tmp_c = DATA_DIR / 'data.npz.tmp'
    with open(tmp_c, 'wb') as f:
        np.savez(f, X_norm=X_norm, Y=Y, normalizer_json=json.dumps(normalizer),
                 config_json=_CONFIG_JSON)
    tmp_c.rename(consolidated)
    print(f"\nConsolidated saved to {consolidated} ({len(X_norm):,} samples)")
elif X_norm is None and '_prefix_X' in dir():
    # Mode B resume: generate only remaining clips then concat with prefix
    # (Reached only when partial was consolidated X_norm/Y with offset)
    print(f"Resuming consolidated prefix ({len(_prefix_X):,}) from clip {_resume_offset}")
    # normalizer already loaded
    np.random.seed(RNG_SEED)
    n_base, n_over = DEGRADATIONS_PER_CLIP, OVERSAMPLE_PER_GENDER
    rem_deg, rem_f, rem_g = [], [], []
    for i in range(_resume_offset, len(clean_clips)):
        clip, clip_name = clean_clips[i], clip_names[i]
        for _ in range(n_base + n_over):
            degraded, freqs, gains = degrade_with_eq(clip, clip_name)
            rem_deg.append(extract_metrics_529d(degraded))
            rem_f.append(tuple(float(x) for x in freqs))
            rem_g.append(tuple(float(x) for x in gains))
        print(f"  Clip {i+1}/{len(clean_clips)} ({clip_name}): {n_base + n_over} (remainder)")
    rem_deg = np.array(rem_deg, dtype=np.float32)
    rem_f = np.array(rem_f, dtype=np.float64)
    rem_g = np.array(rem_g, dtype=np.float32)
    for idx in normalizer['hz_log_indices']:
        rem_deg[:, idx] = np.log1p(rem_deg[:, idx])
    X_rem = (rem_deg - metric_min) / metric_range
    rem_cols = []
    for b in range(N_BELLS):
        rem_cols.append(normalize_freq(rem_f[:, b]).astype(np.float32))
        rem_cols.append(normalize_gain_db(rem_g[:, b]))
    Y_rem = np.stack(rem_cols, axis=1)
    X_norm = np.concatenate([_prefix_X, X_rem], axis=0)
    Y = np.concatenate([_prefix_Y, Y_rem], axis=0)
    consolidated = DATA_DIR / 'data.npz'
    tmp_c = DATA_DIR / 'data.npz.tmp'
    with open(tmp_c, 'wb') as f:
        np.savez(f, X_norm=X_norm, Y=Y, normalizer_json=json.dumps(normalizer),
                 config_json=_CONFIG_JSON)
    tmp_c.rename(consolidated)
    print(f"Consolidated saved to {consolidated} ({len(X_norm):,} samples)")
else:
    print(f"\nUsing pre-loaded dataset: X_norm {X_norm.shape}, Y {Y.shape}")

elapsed = time.time() - t_start
print(f"\nDataset ready: {elapsed:.0f}s ({elapsed/60:.1f}min)")
print(f"X_norm {X_norm.shape}  Y {Y.shape}")
print(f"Input range [{X_norm.min():.3f}, {X_norm.max():.3f}]")
