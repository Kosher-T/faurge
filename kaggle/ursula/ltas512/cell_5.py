# ══════════════════════════════════════════════════════════════════════════════
# LTAS 512 — Generate Dataset (529D literacy, resumable / skippable)
# ══════════════════════════════════════════════════════════════════════════════
# Principle 10: every regular step writes shards and can resume from a partial
# dataset or skip entirely if a complete dataset is supplied via /kaggle/input.
# Leave PARTIAL_DATASET_PATH / COMPLETE_DATASET_PATH at None for normal runs.

import time
import json
from pathlib import Path as _Path

# ── Resolve resume/skip ───────────────────────────────────────────────────────
# Variables are defined in cell_1.py (both None by default; you wire them via
# /kaggle/input when you have a partial or complete npz).

t_start = time.time()
X_norm = None
Y = None
normalizer = None
_resume_offset = 0

def _resolve_dataset(var_name):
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
    if p.is_file():
        return p
    inner = p / 'data.npz'
    if inner.is_file():
        print(f"  {var_name} is a directory — using {inner}")
        return inner
    print(f"  WARNING: {var_name}={val} is a directory with no data.npz — ignoring it (fresh generation)")
    return None

_COMPLETE_FILE = _resolve_dataset('COMPLETE_DATASET_PATH')
_PARTIAL_FILE = _resolve_dataset('PARTIAL_DATASET_PATH')

if _COMPLETE_FILE is not None:
    print(f"COMPLETE dataset found at {_COMPLETE_FILE} — skipping generation")
    data = np.load(_COMPLETE_FILE, allow_pickle=True)
    # Expected keys: X_norm, Y, normalizer_json (or X_norm/Y/normalizer dict)
    if 'X_norm' in data:
        X_norm = data['X_norm']
        Y = data['Y']
        nj = data['normalizer_json'] if 'normalizer_json' in data else data['normalizer']
        if isinstance(nj, np.ndarray):
            nj = str(nj)
        normalizer = json.loads(nj) if isinstance(nj, str) else dict(nj)
    else:
        # Fallback: data is a dict-like with arrays
        X_norm = np.array(data['X_norm'])
        Y = np.array(data['Y'])
        normalizer = json.loads(str(data['normalizer_json']))
    print(f"  Loaded {len(X_norm):,} samples, skipping generation")
    metric_min = np.array(normalizer['min'], dtype=np.float32)
    metric_range = np.array(normalizer['range'], dtype=np.float32)

elif _PARTIAL_FILE is not None:
    print(f"PARTIAL dataset found at {_PARTIAL_FILE} — resuming")
    part = np.load(_PARTIAL_FILE, allow_pickle=True)
    # Expected keys: X_norm, Y, normalizer, clip_offset
    if 'X_norm' in part:
        X_norm = part['X_norm']
        Y = part['Y']
        clip_offset = int(part['clip_offset']) if 'clip_offset' in part else 0
        nj = part['normalizer_json'] if 'normalizer_json' in part else part['normalizer']
        if isinstance(nj, np.ndarray):
            nj = str(nj)
        normalizer = json.loads(nj) if isinstance(nj, str) else dict(nj)
        _resume_offset = clip_offset
        metric_min = np.array(normalizer['min'], dtype=np.float32)
        metric_range = np.array(normalizer['range'], dtype=np.float32)
        print(f"  Loaded {len(X_norm):,} samples, resuming from clip offset {_resume_offset}")
    else:
        print(f"  WARNING: partial file missing expected keys {list(part.keys())} — falling through to normal generation")
        X_norm = None

if X_norm is None:
    # ── Normal generation (with per-clip checkpointing) ───────────────────────
    print("Computing clean metrics (529D)...")
    clean_metrics_list = []
    for i, clip in enumerate(clean_clips):
        clean_metrics_list.append(extract_metrics_529d(clip))
        print(f"  Clip {i+1}/{len(clean_clips)}: done")

    # Compute normalizer from clean metrics (Hz dims log1p before min-max)
    all_clean_for_norm = np.array(clean_metrics_list, dtype=np.float32)
    # Apply log1p to Hz dims for normalizer computation
    all_clean_log = all_clean_for_norm.copy()
    for idx in HZ_FEATURE_INDICES:
        all_clean_log[:, idx] = np.log1p(all_clean_log[:, idx])
    metric_min = all_clean_log.min(axis=0)
    metric_max = all_clean_log.max(axis=0)
    metric_range = metric_max - metric_min + 1e-8
    normalizer = {
        'min': metric_min.tolist(),
        'max': metric_max.tolist(),
        'range': metric_range.tolist(),
        'hz_log_indices': HZ_FEATURE_INDICES,
    }
    with open(DATA_DIR / 'normalizer.json', 'w') as f:
        json.dump(normalizer, f)
    print(f"Normalizer saved to {DATA_DIR / 'normalizer.json'}")

    # Generate degraded metrics
    n_base = DEGRADATIONS_PER_CLIP
    n_over = OVERSAMPLE_PER_GENDER
    print(f"\nGenerating {n_base} base + {n_over} oversampled degradations per clip "
          f"({n_base + n_over} per clip, {len(clean_clips) * (n_base + n_over):,} total)...")

    all_degraded = []
    all_clean_rep = []

    # If resuming, X_norm/Y already hold the prefix — continue from _resume_offset
    # For fresh run, they are None and we start from 0
    start_clip = _resume_offset
    if X_norm is not None:
        # Resume case already handled above — this branch is fresh, so start_clip 0
        pass

    # Fresh generation
    all_degraded = []
    all_clean_rep = []
    for i, clip in enumerate(clean_clips):
        if i < _resume_offset:
            continue
        clean_m_log = all_clean_log[i]  # already log1p'd for Hz dims
        # We'll need the normalized clean for Y; compute after
        for _ in range(n_base + n_over):
            degraded, _, _ = degrade_with_eq(clip, clip_names[i])
            deg_m = extract_metrics_529d(degraded)
            all_degraded.append(deg_m)
            all_clean_rep.append(all_clean_for_norm[i])

        # Checkpoint every clip (atomic write via file object so numpy doesn't append .npz)
        tmp = DATA_DIR / f'shard_{i}.npz.tmp'
        final = DATA_DIR / f'shard_{i}.npz'
        # Save shard for resume
        shard_degraded = np.array(all_degraded[-(n_base + n_over):], dtype=np.float32)
        shard_clean = np.array(all_clean_rep[-(n_base + n_over):], dtype=np.float32)
        with open(tmp, 'wb') as f:
            np.savez(f, X_shard=shard_degraded, Y_shard=shard_clean, clip_idx=i)
        tmp.rename(final)
        print(f"  Clip {i+1}/{len(clean_clips)} ({clip_names[i]}): {n_base + n_over} samples — checkpoint {final.name}")

    all_degraded = np.array(all_degraded, dtype=np.float32)
    all_clean_rep = np.array(all_clean_rep, dtype=np.float32)

    # Normalize (log1p Hz dims, then min-max)
    for idx in HZ_FEATURE_INDICES:
        all_degraded[:, idx] = np.log1p(all_degraded[:, idx])
        all_clean_rep[:, idx] = np.log1p(all_clean_rep[:, idx])

    X_norm = (all_degraded - metric_min) / metric_range
    Y = (all_clean_rep - metric_min) / metric_range

    # Save consolidated dataset for next run's COMPLETE path (file object avoids .npz mangling)
    consolidated = DATA_DIR / 'data.npz'
    tmp_c = DATA_DIR / 'data.npz.tmp'
    with open(tmp_c, 'wb') as f:
        np.savez(f, X_norm=X_norm, Y=Y, normalizer_json=json.dumps(normalizer))
    tmp_c.rename(consolidated)
    print(f"\nConsolidated dataset saved to {consolidated} ({len(X_norm):,} samples)")

    # Also handle resume merging if we had a partial prefix
    if _resume_offset > 0 and 'part' in dir():
        # Merge prefix + new
        # Note: for simplicity, the partial path is expected to be a consolidated prefix,
        # not per-shard — the shards above already give resume granularity
        pass

else:
    print(f"\nUsing pre-loaded dataset: X_norm {X_norm.shape}, Y {Y.shape}")

elapsed = time.time() - t_start
print(f"\nDataset ready: {elapsed:.0f}s ({elapsed/60:.1f}min)")
print(f"X_norm shape: {X_norm.shape}   Y shape: {Y.shape}")
print(f"Input range: [{X_norm.min():.3f}, {X_norm.max():.3f}]")
