# ══════════════════════════════════════════════════════════════════════════════
# Step 2b — Degradation Function (EQ Only, ±18dB)
# ══════════════════════════════════════════════════════════════════════════════
# Harder EQ than step 2a: ±18dB (up from ±12dB).
# Larger range forces more spectral variation → better Tier 1 learning.

import sys
sys.path.insert(0, str(PLUGIN_DIR / 'equalizer'))
import equalizer as eq_plugin

def degrade_with_eq(audio, sr=SR):
    """Apply random EQ band. Return degraded audio."""
    freq_hz = float(np.exp(np.random.uniform(
        np.log(EQ_FREQ_MIN_HZ), np.log(EQ_FREQ_MAX_HZ))))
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
    return np.clip(degraded, -1.0, 1.0)

print(f"Degradation: EQ (freq {EQ_FREQ_MIN_HZ}-{EQ_FREQ_MAX_HZ} Hz, gain {EQ_GAIN_RANGE_DB}, Q={EQ_FIXED_Q})")
