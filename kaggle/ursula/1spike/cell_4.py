# ══════════════════════════════════════════════════════════════════════════════
# LTAS 512 — 1-SPIKE Degradation Function (EQ, vocal-range)
# ══════════════════════════════════════════════════════════════════════════════
# Same vocal-range bands as Step 3a v2, single bell for literacy.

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

def degrade_with_eq(audio, clip_name, sr=SR):
    freq_hz = sample_freq_for_clip(clip_name)
    # Floor at ±EQ_GAIN_MIN_ABS_DB: weaker bells drown in natural voice
    # spectral wobble and make freq unrecoverable (see cell_1 + cell_7).
    mag = np.random.uniform(EQ_GAIN_MIN_ABS_DB, EQ_GAIN_RANGE_DB[1])
    eq_gain_db = mag if np.random.rand() < 0.5 else -mag
    degraded, _ = eq_plugin.process(
        audio, sr=sr,
        bands=[{"freq_hz": freq_hz, "gain_db": float(eq_gain_db), "q": EQ_FIXED_Q, "filter_type": "peak"}]
    )
    return np.clip(degraded, -1.0, 1.0), freq_hz, float(eq_gain_db)

print(f"Degradation: EQ (freq {EQ_FREQ_MIN_HZ:.0f}-{EQ_FREQ_MAX_HZ:.0f} Hz, gain ±[{EQ_GAIN_MIN_ABS_DB:.0f},{EQ_GAIN_RANGE_DB[1]:.0f}] dB, Q={EQ_FIXED_Q})")
print(f"Gender oversample p={GENDER_OVERSAMPLE_PROB:.3f} "
      f"(m {MALE_FREQ_RANGE[0]:.0f}-{MALE_FREQ_RANGE[1]:.0f}, "
      f"f {FEMALE_FREQ_RANGE[0]:.0f}-{FEMALE_FREQ_RANGE[1]:.0f})")
