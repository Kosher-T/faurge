# ══════════════════════════════════════════════════════════════════════════════
# Validation — Degradation + Inverse EQ helpers
# ══════════════════════════════════════════════════════════════════════════════
# Same degrader as Step 3b (fixed 2 bells, 3.0 oct, gender-aware) plus a
# helper to apply the *inverse* EQ predicted by the model.

import sys
sys.path.insert(0, str(PLUGIN_DIR / 'equalizer'))
import equalizer as eq_plugin

# Match Step 3b's sampling: 3000 base + 400 gender-specific → p ≈ 0.118
GENDER_OVERSAMPLE_PROB = 400 / 3400

def sample_freq_for_clip(clip_name):
    use_gender = np.random.rand() < GENDER_OVERSAMPLE_PROB
    if use_gender and clip_name.startswith('m'):
        f_min, f_max = MALE_FREQ_RANGE
    elif use_gender and clip_name.startswith('f'):
        f_min, f_max = FEMALE_FREQ_RANGE
    else:
        f_min, f_max = EQ_FREQ_MIN_HZ, EQ_FREQ_MAX_HZ
    return float(np.exp(np.random.uniform(np.log(f_min), np.log(f_max))))

def _valid_log_intervals(existing, lo, hi):
    import math
    intervals = []
    cur = math.log(lo)
    for f in sorted(existing):
        block_lo = math.log(f / MIN_SEP_RATIO)
        block_hi = math.log(f * MIN_SEP_RATIO)
        if block_lo > cur:
            intervals.append((cur, min(block_lo, math.log(hi))))
        cur = max(cur, block_hi)
    if cur < math.log(hi):
        intervals.append((cur, math.log(hi)))
    return [(a, b) for a, b in intervals if b > a]

def sample_freqs_with_separation(clip_name, k, max_tries=50):
    import math
    freqs = []
    for _ in range(k):
        placed = False
        for _ in range(max_tries):
            f = sample_freq_for_clip(clip_name)
            if all(abs(np.log2(f / g)) >= MIN_SEP_OCT for g in freqs):
                freqs.append(f)
                placed = True
                break
        if not placed:
            intervals = _valid_log_intervals(freqs, EQ_FREQ_MIN_HZ, EQ_FREQ_MAX_HZ)
            if not intervals:
                raise RuntimeError(
                    f"No valid placement for {k} bells at {MIN_SEP_OCT} oct in "
                    f"{EQ_FREQ_MIN_HZ:.0f}-{EQ_FREQ_MAX_HZ:.0f} Hz")
            weights = np.array([b - a for a, b in intervals])
            a, b = intervals[np.random.choice(len(intervals), p=weights / weights.sum())]
            freqs.append(float(10 ** np.random.uniform(a, b)))
    return freqs

def degrade_with_eqs(audio, clip_name, sr=SR):
    freqs = sample_freqs_with_separation(clip_name, MAX_BELLS)
    gains = [float(np.random.uniform(*EQ_GAIN_RANGE_DB)) for _ in range(MAX_BELLS)]
    pairs = sorted(zip(freqs, gains), key=lambda x: x[0])
    freqs = [p[0] for p in pairs]
    gains = [p[1] for p in pairs]
    bands = [
        {"freq_hz": f, "gain_db": g, "q": EQ_FIXED_Q, "filter_type": "peak"}
        for f, g in zip(freqs, gains)
    ]
    degraded, _ = eq_plugin.process(audio, sr=sr, bands=bands)
    return np.clip(degraded, -1.0, 1.0), freqs, gains

def repair_with_inverse_eq(audio, freqs, gains, sr=SR):
    """Apply inverse EQ: same freqs, negated gains."""
    bands = [
        {"freq_hz": f, "gain_db": -g, "q": EQ_FIXED_Q, "filter_type": "peak"}
        for f, g in zip(freqs, gains)
    ]
    repaired, _ = eq_plugin.process(audio, sr=sr, bands=bands)
    return np.clip(repaired, -1.0, 1.0)

print(f"Degrader: {MAX_BELLS} bells, {EQ_FREQ_MIN_HZ:.0f}-{EQ_FREQ_MAX_HZ:.0f} Hz, "
      f"min sep {MIN_SEP_OCT} oct (×{MIN_SEP_RATIO:.1f})")
print(f"Inverse EQ helper ready.")
