# ══════════════════════════════════════════════════════════════════════════════
# Step 3b — Generate Dataset (degraded 81D → 2×(freq, gain) sorted)
# ══════════════════════════════════════════════════════════════════════════════

import time
import json

t_start = time.time()

with open(PRETRAINED_NORMALIZER_PATH) as f:
    normalizer = json.load(f)
metric_min = np.array(normalizer['min'], dtype=np.float32)
metric_range = np.array(normalizer['range'], dtype=np.float32)

# Pass through to this notebook's output so the next notebook doesn't have to
# reach all the way back to 2c. The 81D normalizer travels with the chain.
with open(DATA_DIR / 'normalizer.json', 'w') as f:
    json.dump(normalizer, f)
print(f"Loaded 81D normalizer (hz_log_indices={normalizer['hz_log_indices']}) "
      f"→ saved copy to {DATA_DIR / 'normalizer.json'}")

n_base = DEGRADATIONS_PER_CLIP
n_over = OVERSAMPLE_PER_GENDER
print(f"\nGenerating {n_base} base + {n_over} oversampled 2-bell "
      f"degradations per clip...")

all_degraded = []
all_targets = []  # (N, 4) — 2 slots × (freq_norm, gain_norm), sorted low→high

for i, clip in enumerate(clean_clips):
    clip_name = clip_names[i]
    for _ in range(n_base + n_over):
        degraded, freqs, gains = degrade_with_eqs(clip, clip_name)
        all_degraded.append(extract_metrics_81d(degraded))

        target = np.zeros(PARAM_DIM, dtype=np.float32)
        for slot in range(MAX_BELLS):
            target[slot * 2 + 0] = normalize_freq(freqs[slot])
            target[slot * 2 + 1] = normalize_gain_db(gains[slot])
        all_targets.append(target)

    print(f"  Clip {i+1}/{len(clean_clips)} ({clip_name}): {n_base + n_over} samples")

all_degraded = np.array(all_degraded, dtype=np.float32)
all_targets = np.array(all_targets, dtype=np.float32)

# ── Normalize inputs (log1p Hz dims, then min-max) ───────────────────────────
for idx in normalizer['hz_log_indices']:
    all_degraded[:, idx] = np.log1p(all_degraded[:, idx])

X_norm = (all_degraded - metric_min) / metric_range

elapsed = time.time() - t_start
print(f"\nGeneration complete: {elapsed:.0f}s ({elapsed/60:.1f}min)")
print(f"X shape: {X_norm.shape}   Y shape: {all_targets.shape}")
print(f"Input range: [{X_norm.min():.3f}, {X_norm.max():.3f}]")
print(f"Target freq range: [{all_targets[:, 0::2].min():.3f}, {all_targets[:, 0::2].max():.3f}]")
