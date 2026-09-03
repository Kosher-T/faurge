# ══════════════════════════════════════════════════════════════════════════════
# Step 3b — Degradation Function (fixed 2 bells, log separation)
# ══════════════════════════════════════════════════════════════════════════════
# Gender-aware per bell (m 70–350 Hz, f 5–10 kHz, base 100 Hz–12 kHz).
# Enforces MIN_SEP_OCT so bells don't merge — matches Q=1 width scaling.

import sys
sys.path.insert(0, str(PLUGIN_DIR / 'equalizer'))
import equalizer as eq_plugin

GENDER_OVERSAMPLE_PROB = OVERSAMPLE_PER_GENDER / (DEGRADATIONS_PER_CLIP + OVERSAMPLE_PER_GENDER)

def sample_freq_for_clip(clip_name):
    """Draw one frequency, gender-aware."""
    use_gender = np.random.rand() < GENDER_OVERSAMPLE_PROB
    if use_gender and clip_name.startswith('m'):
        f_min, f_max = MALE_FREQ_RANGE
    elif use_gender and clip_name.startswith('f'):
        f_min, f_max = FEMALE_FREQ_RANGE
    else:
        f_min, f_max = EQ_FREQ_MIN_HZ, EQ_FREQ_MAX_HZ
    return float(np.exp(np.random.uniform(np.log(f_min), np.log(f_max))))

def _valid_log_intervals(existing, lo, hi):
    """Log-intervals within [lo, hi] Hz that are >= MIN_SEP_OCT from all existing freqs."""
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
    """Sample k frequencies all >= MIN_SEP_OCT apart (log ratio).

    Guaranteed placement: if gender/base draws keep failing (e.g. a gender band
    is entirely inside the forbidden zone at large separations), fall back to
    log-uniform sampling from the exact valid sub-intervals of the base range.
    """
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
    """Apply exactly MAX_BELLS bells. Return (degraded, freqs, gains) sorted low→high."""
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

print(f"Degradation: {MAX_BELLS} bells fixed, freq {EQ_FREQ_MIN_HZ:.0f}-{EQ_FREQ_MAX_HZ:.0f} Hz, "
      f"gain {EQ_GAIN_RANGE_DB}, Q={EQ_FIXED_Q}, min sep {MIN_SEP_OCT} oct (×{MIN_SEP_RATIO:.3f})")
print(f"Gender oversample p={GENDER_OVERSAMPLE_PROB:.3f} "
      f"(m {MALE_FREQ_RANGE[0]:.0f}-{MALE_FREQ_RANGE[1]:.0f}, "
      f"f {FEMALE_FREQ_RANGE[0]:.0f}-{FEMALE_FREQ_RANGE[1]:.0f})")
