# ══════════════════════════════════════════════════════════════════════════════
# Step 3a — Generate Dataset (degraded metrics → applied EQ params)
# ══════════════════════════════════════════════════════════════════════════════
# Input normalization reuses step_2c's normalizer verbatim (matched pair with
# the pretrained trunk). Same clip selection seed as 2c, so the clean-metric
# ranges that normalizer was computed from are exactly these clips.
#
# NOTE: split is degradation-level (same clip appears in train and val).
# Clip-level generalization is deliberately out of scope until Phase D.

import time
import json

t_start = time.time()

with open(PRETRAINED_NORMALIZER_PATH) as f:
    normalizer = json.load(f)
metric_min = np.array(normalizer['min'], dtype=np.float32)
metric_range = np.array(normalizer['range'], dtype=np.float32)

print(f"Loaded step_2c normalizer (hz_log_indices={normalizer['hz_log_indices']})")

n_base = DEGRADATIONS_PER_CLIP
n_oversample = OVERSAMPLE_PER_GENDER
print(f"\nGenerating {n_base} base + {n_oversample} gender-oversampled labeled "
      f"EQ degradations per clip...")

all_degraded = []
all_freqs = []
all_gains = []

for i, clip in enumerate(clean_clips):
    clip_name = clip_names[i]

    for _ in range(n_base):
        degraded, freq_hz, gain_db = degrade_with_eq_labeled(clip, clip_name)
        all_degraded.append(extract_metrics_81d(degraded))
        all_freqs.append(freq_hz)
        all_gains.append(gain_db)

    for _ in range(n_oversample):
        degraded, freq_hz, gain_db = degrade_with_eq_labeled(clip, clip_name)
        all_degraded.append(extract_metrics_81d(degraded))
        all_freqs.append(freq_hz)
        all_gains.append(gain_db)

    print(f"  Clip {i+1}/{len(clean_clips)} ({clip_name}): "
          f"{n_base} base + {n_oversample} oversampled")

all_degraded = np.array(all_degraded, dtype=np.float32)
all_freqs = np.array(all_freqs, dtype=np.float64)
all_gains = np.array(all_gains, dtype=np.float32)

# ── Normalize inputs (2c normalizer: log1p Hz dims, then min-max) ─────────────
for idx in normalizer['hz_log_indices']:
    all_degraded[:, idx] = np.log1p(all_degraded[:, idx])

X_norm = (all_degraded - metric_min) / metric_range

# ── Normalize labels ──────────────────────────────────────────────────────────
Y_norm = np.stack([
    normalize_freq(all_freqs).astype(np.float32),
    normalize_gain_db(all_gains),
], axis=1)

label_stats = {
    'freq_log_min': FREQ_LOG_MIN,
    'freq_log_max': FREQ_LOG_MAX,
    'gain_min_db': EQ_GAIN_RANGE_DB[0],
    'gain_max_db': EQ_GAIN_RANGE_DB[1],
}
with open(DATA_DIR / 'label_normalizer.json', 'w') as f:
    json.dump(label_stats, f)

elapsed = time.time() - t_start
print(f"\nGeneration complete: {elapsed:.0f}s ({elapsed/60:.1f}min)")
print(f"X shape: {X_norm.shape}   Y shape: {Y_norm.shape}")
print(f"Input range: [{X_norm.min():.3f}, {X_norm.max():.3f}]")
print(f"Label normalizer saved to: {DATA_DIR / 'label_normalizer.json'}")

# ── Verify ────────────────────────────────────────────────────────────────────
print(f"\nFreq norm range: [{Y_norm[:,0].min():.3f}, {Y_norm[:,0].max():.3f}]")
print(f"Gain norm range: [{Y_norm[:,1].min():.3f}, {Y_norm[:,1].max():.3f}]")