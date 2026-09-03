# ══════════════════════════════════════════════════════════════════════════════
# LTAS 512 — 5-SPIKE Degradation Function (5×EQ, vocal-range, min separation)
# ══════════════════════════════════════════════════════════════════════════════
# Bell 1 carries the gender oversample (as in 1spike); bells 2–5 are
# full-range. Rejection sampling enforces MIN_SEP_OCT on every adjacent pair
# after sorting (~3% acceptance at 1.0 oct in 6.9 oct span — cheap draws).
# Fallback keeps the best-effort draw; cell_5's audit reports the true floor.

import sys
sys.path.insert(0, str(PLUGIN_DIR / 'equalizer'))
import equalizer as eq_plugin

GENDER_OVERSAMPLE_PROB = OVERSAMPLE_PER_GENDER / (DEGRADATIONS_PER_CLIP + OVERSAMPLE_PER_GENDER)

def sample_freq_for_clip(clip_name):
    use_gender = np.random.rand() < GENDER_OVERSAMPLE_PROB
    if use_gender and clip_name.startswith('m'):
        f_min, f_max = MALE_FREQ_RANGE
    elif use_gender and clip_name.startswith('f'):
        f_min, f_max = FEMALE_FREQ_RANGE
    else:
        f_min, f_max = EQ_FREQ_MIN_HZ, EQ_FREQ_MAX_HZ
    return float(np.exp(np.random.uniform(np.log(f_min), np.log(f_max))))

def sample_n_freqs(clip_name, n_bells=N_BELLS, min_sep_oct=MIN_SEP_OCT, tries=500):
    lo, hi = np.log(EQ_FREQ_MIN_HZ), np.log(EQ_FREQ_MAX_HZ)
    best, best_gap = None, -1.0
    for _ in range(tries):
        f1 = sample_freq_for_clip(clip_name)  # bell 1 carries gender oversample
        rest = [float(np.exp(np.random.uniform(lo, hi))) for _ in range(n_bells - 1)]
        cand = sorted([float(f1)] + rest)
        min_gap = float(np.diff(np.log2(cand)).min())
        if min_gap >= min_sep_oct:
            return tuple(cand)
        if min_gap > best_gap:
            best, best_gap = cand, min_gap
    return tuple(best)  # best-effort; cell_5 audit reports samples below floor

def sample_floored_gain():
    # Principle 2 corollary: |gain| >= 2 dB or the bell is unanswerable.
    mag = np.random.uniform(EQ_GAIN_MIN_ABS_DB, EQ_GAIN_RANGE_DB[1])
    return mag if np.random.rand() < 0.5 else -mag

def degrade_with_eq(audio, clip_name, sr=SR):
    freqs = sample_n_freqs(clip_name)
    gains = tuple(sample_floored_gain() for _ in range(N_BELLS))
    degraded, _ = eq_plugin.process(
        audio, sr=sr,
        bands=[{"freq_hz": f, "gain_db": float(g), "q": EQ_FIXED_Q, "filter_type": "peak"}
               for f, g in zip(freqs, gains)]
    )
    return np.clip(degraded, -1.0, 1.0), freqs, tuple(float(g) for g in gains)

print(f"Degradation: {N_BELLS}×EQ (freq {EQ_FREQ_MIN_HZ:.0f}-{EQ_FREQ_MAX_HZ:.0f} Hz, gain ±[{EQ_GAIN_MIN_ABS_DB:.0f},{EQ_GAIN_RANGE_DB[1]:.0f}] dB each, Q={EQ_FIXED_Q}, min sep {MIN_SEP_OCT} oct)")
print(f"Gender oversample p={GENDER_OVERSAMPLE_PROB:.3f} "
      f"(m {MALE_FREQ_RANGE[0]:.0f}-{MALE_FREQ_RANGE[1]:.0f}, "
      f"f {FEMALE_FREQ_RANGE[0]:.0f}-{FEMALE_FREQ_RANGE[1]:.0f})")
