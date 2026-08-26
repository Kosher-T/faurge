# ══════════════════════════════════════════════════════════════════════════════
# Step 2c — Generate Dataset (Hz log-normalization)
# ══════════════════════════════════════════════════════════════════════════════
# Hz-based features (Centroid, Bandwidth, Rolloff) are log-transformed
# before min-max normalization. This compresses their 10,000+ Hz range
# into ~5-7 log-units, making loss contributions comparable.

import time
import json

t_start = time.time()

print("Computing clean metrics...")
clean_metrics_list = []
for i, clip in enumerate(clean_clips):
    clean_metrics_list.append(extract_metrics_81d(clip))
    print(f"  Clip {i+1}/{len(clean_clips)}: done")

print(f"\nGenerating {DEGRADATIONS_PER_CLIP} EQ degradations per clip...")

all_degraded = []
all_clean = []

for i, clip in enumerate(clean_clips):
    clean_m = clean_metrics_list[i]

    for _ in range(DEGRADATIONS_PER_CLIP):
        degraded = degrade_with_eq(clip)
        deg_m = extract_metrics_81d(degraded)

        all_degraded.append(deg_m)
        all_clean.append(clean_m)

    print(f"  Clip {i+1}/{len(clean_clips)}: {DEGRADATIONS_PER_CLIP} samples")

all_degraded = np.array(all_degraded, dtype=np.float32)
all_clean = np.array(all_clean, dtype=np.float32)

# ── Log-transform Hz features before computing normalizer ────────────────────
# Hz features: Centroid (67), Bandwidth (68), Rolloff (71)
# Apply log1p to compress dynamic range, then min-max to [0,1]

all_clean_log = all_clean.copy()
all_degraded_log = all_degraded.copy()

for idx in HZ_FEATURE_INDICES:
    all_clean_log[:, idx] = np.log1p(all_clean_log[:, idx])
    all_degraded_log[:, idx] = np.log1p(all_degraded_log[:, idx])

# ── Compute normalizer from log-transformed clean metrics ─────────────────────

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

# ── Normalize ─────────────────────────────────────────────────────────────────

all_degraded_norm = (all_degraded_log - metric_min) / metric_range
all_clean_norm = (all_clean_log - metric_min) / metric_range

elapsed = time.time() - t_start
print(f"\nGeneration complete: {elapsed:.0f}s ({elapsed/60:.1f}min)")
print(f"Degraded shape: {all_degraded_norm.shape}")
print(f"Clean shape:    {all_clean_norm.shape}")
print(f"Hz log-norm applied to indices: {HZ_FEATURE_INDICES}")
print(f"Normalizer saved to: {DATA_DIR / 'normalizer.json'}")

# ── Verify ────────────────────────────────────────────────────────────────────
print(f"\nAfter normalization:")
print(f"  Degraded range: [{all_degraded_norm.min():.3f}, {all_degraded_norm.max():.3f}]")
print(f"  Clean range:    [{all_clean_norm.min():.3f}, {all_clean_norm.max():.3f}]")
print(f"  Hz features (log-normed):")
for idx in HZ_FEATURE_INDICES:
    names = ['Centroid', 'Bandwidth', 'Rolloff']
    i = HZ_FEATURE_INDICES.index(idx)
    print(f"    {names[i]:>12}: norm range [{all_clean_norm[:, idx].min():.3f}, {all_clean_norm[:, idx].max():.3f}]")
