# ══════════════════════════════════════════════════════════════════════════════
# LTAS 512 — 2-SPIKE Degradation Function (2×EQ, vocal-range, min separation)
# ══════════════════════════════════════════════════════════════════════════════
# Bell 1 carries the gender oversample (as in 1spike); bell 2 is full-range
# with a MIN_SEP_OCT floor from bell 1 — Q=1 bells closer than ~1 oct
# superpose into one ambiguous blob (Step 3b lesson), so we start at 2.0.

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

def sample_two_freqs(clip_name, min_sep_oct=MIN_SEP_OCT, tries=50):
    f1 = sample_freq_for_clip(clip_name)
    lo, hi = np.log(EQ_FREQ_MIN_HZ), np.log(EQ_FREQ_MAX_HZ)
    f2 = float(np.exp(np.random.uniform(lo, hi)))
    for _ in range(tries):
        if abs(np.log2(f2 / f1)) >= min_sep_oct:
            break
        f2 = float(np.exp(np.random.uniform(lo, hi)))
    return tuple(sorted((float(f1), float(f2))))

def sample_floored_gain():
    # Principle 2 corollary: |gain| >= 2 dB or the bell is unanswerable.
    mag = np.random.uniform(EQ_GAIN_MIN_ABS_DB, EQ_GAIN_RANGE_DB[1])
    return mag if np.random.rand() < 0.5 else -mag

def degrade_with_eq(audio, clip_name, sr=SR):
    (f1, f2) = sample_two_freqs(clip_name)
    g1, g2 = sample_floored_gain(), sample_floored_gain()
    degraded, _ = eq_plugin.process(
        audio, sr=sr,
        bands=[{"freq_hz": f1, "gain_db": float(g1), "q": EQ_FIXED_Q, "filter_type": "peak"},
               {"freq_hz": f2, "gain_db": float(g2), "q": EQ_FIXED_Q, "filter_type": "peak"}]
    )
    return np.clip(degraded, -1.0, 1.0), (f1, f2), (float(g1), float(g2))

print(f"Degradation: 2×EQ (freq {EQ_FREQ_MIN_HZ:.0f}-{EQ_FREQ_MAX_HZ:.0f} Hz, gain ±[{EQ_GAIN_MIN_ABS_DB:.0f},{EQ_GAIN_RANGE_DB[1]:.0f}] dB each, Q={EQ_FIXED_Q}, min sep {MIN_SEP_OCT} oct)")
print(f"Gender oversample p={GENDER_OVERSAMPLE_PROB:.3f} "
      f"(m {MALE_FREQ_RANGE[0]:.0f}-{MALE_FREQ_RANGE[1]:.0f}, "
      f"f {FEMALE_FREQ_RANGE[0]:.0f}-{FEMALE_FREQ_RANGE[1]:.0f})")
