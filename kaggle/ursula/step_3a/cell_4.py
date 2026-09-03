# ══════════════════════════════════════════════════════════════════════════════
# Step 3a — Degradation Function (EQ with parameter labels)
# ══════════════════════════════════════════════════════════════════════════════
# Same distribution as step_2c, but returns the applied (freq, gain) so we can
# supervise the inversion task. Gender-aware oversampling concentrates training
# signal where each gender's mic-matching signature lives: males 70-350 Hz
# (fundamental + first harmonic), females 5-10 kHz (sibilance).

import sys
sys.path.insert(0, str(PLUGIN_DIR / 'equalizer'))
import equalizer as eq_plugin

def degrade_with_eq_labeled(audio, clip_name, sr=SR):
    """Apply random EQ band. Return (degraded audio, freq_hz, gain_db).

    Male clips (stem starts with 'm') draw from MALE_FREQ_RANGE.
    Female clips (stem starts with 'f') draw from FEMALE_FREQ_RANGE.
    Base log-uniform draws over EQ_FREQ_MIN_HZ-EQ_FREQ_MAX_HZ for everyone.
    """
    if clip_name.startswith('m'):
        f_min, f_max = MALE_FREQ_RANGE
    elif clip_name.startswith('f'):
        f_min, f_max = FEMALE_FREQ_RANGE
    else:
        f_min, f_max = EQ_FREQ_MIN_HZ, EQ_FREQ_MAX_HZ

    freq_hz = float(np.exp(np.random.uniform(np.log(f_min), np.log(f_max))))
    eq_gain_db = np.random.uniform(*EQ_GAIN_RANGE_DB)

    degraded, _ = eq_plugin.process(
        audio, sr=sr,
        bands=[{
            "freq_hz": freq_hz,
            "gain_db": float(eq_gain_db),
            "q": EQ_FIXED_Q,
            "filter_type": "peak",
        }]
    )
    return np.clip(degraded, -1.0, 1.0), freq_hz, float(eq_gain_db)

print(f"Degradation: EQ labeled (freq {EQ_FREQ_MIN_HZ}-{EQ_FREQ_MAX_HZ} Hz, "
      f"gain {EQ_GAIN_RANGE_DB}, Q={EQ_FIXED_Q})")
print(f"Oversample: male {MALE_FREQ_RANGE[0]:.0f}-{MALE_FREQ_RANGE[1]:.0f} Hz, "
      f"female {FEMALE_FREQ_RANGE[0]:.0f}-{FEMALE_FREQ_RANGE[1]:.0f} Hz")