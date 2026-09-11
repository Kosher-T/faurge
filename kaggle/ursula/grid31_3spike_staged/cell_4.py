# ══════════════════════════════════════════════════════════════════════════════
# LTAS 512 — GRID31-2SPIKE-V2 Degradation + Label Projection (2×EQ → 31 band gains, staged floors)
# ══════════════════════════════════════════════════════════════════════════════
# Same 2-bell sampler as grid31_2spike (bell 1 gender-biased, rest
# full-range) with the floor now PER-STAGE (cell_5 passes the stage floor per
# sample — wide → adjacent → overlap). Series peaking biquads sum in dB, so
# the grid label is analytic: label[band] = Σ_bells peak_dB(center).
# Overlapping bells just add — the superposition ambiguity that killed tuples
# cannot exist here, because we never ask "which bell was which".

import sys
sys.path.insert(0, str(PLUGIN_DIR / 'equalizer'))
import equalizer as eq_plugin

GENDER_OVERSAMPLE_PROB = GENDER_FRAC  # folded into every stage at the old 1/6 ratio (see cell_1)

def sample_freq_for_clip(clip_name):
    use_gender = np.random.rand() < GENDER_OVERSAMPLE_PROB
    if use_gender and clip_name.startswith('m'):
        f_min, f_max = MALE_FREQ_RANGE
    elif use_gender and clip_name.startswith('f'):
        f_min, f_max = FEMALE_FREQ_RANGE
    else:
        f_min, f_max = EQ_FREQ_MIN_HZ, EQ_FREQ_MAX_HZ
    return float(np.exp(np.random.uniform(np.log(f_min), np.log(f_max))))

def sample_n_freqs(clip_name, n_bells=N_BELLS, min_sep_oct=0.0, tries=500):
    if n_bells == 1:
        # No pairs: no floor, no rejection. Gender-aware single draw.
        return (float(sample_freq_for_clip(clip_name)),)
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

def degrade_with_eq(audio, clip_name, sr=SR, min_sep_oct=0.0):
    # Stacking cap (STACK_CAP_DB, cell_1): same-sign pileups past the cap are
    # resampled — the failed 5-bell run proved they break the ±24 label map.
    # Label projection is cheap (no audio), so draw up to CAP_TRIES sets and
    # keep the least-stacked; best-effort with audit (cell_5 reports overflow).
    # grid_labels_from_bells is defined below — resolved at call time, after
    # the whole cell has executed.
    best, best_peak = None, float('inf')
    for _ in range(CAP_TRIES):
        freqs = sample_n_freqs(clip_name, min_sep_oct=min_sep_oct)
        gains = tuple(sample_floored_gain() for _ in range(N_BELLS))
        peak = float(np.abs(grid_labels_from_bells(freqs, gains)).max())
        if peak <= STACK_CAP_DB:
            best, best_peak = (freqs, gains), peak
            break
        if peak < best_peak:
            best, best_peak = (freqs, gains), peak
    freqs, gains = best
    degraded, _ = eq_plugin.process(
        audio, sr=sr,
        bands=[{"freq_hz": f, "gain_db": float(g), "q": EQ_FIXED_Q, "filter_type": "peak"}
               for f, g in zip(freqs, gains)]
    )
    capped_ok = best_peak <= STACK_CAP_DB
    return np.clip(degraded, -1.0, 1.0), freqs, tuple(float(g) for g in gains), capped_ok

print(f"Degradation: {N_BELLS}×EQ (freq {EQ_FREQ_MIN_HZ:.0f}-{EQ_FREQ_MAX_HZ:.0f} Hz, gain ±[{EQ_GAIN_MIN_ABS_DB:.0f},{EQ_GAIN_RANGE_DB[1]:.0f}] dB each, Q={EQ_FIXED_Q}, per-stage floors — see cell_1 banner)")

# ── Fixed output grid + analytic labels ──────────────────────────────────────
GRID_FREQS = np.logspace(np.log10(GRID_FMIN_HZ), np.log10(GRID_FMAX_HZ), GRID_N)

def rbj_peak_db(f, f0, gain_db, q=EQ_FIXED_Q, sr=SR):
    """Exact dB magnitude of an RBJ peaking biquad at f (vectorized over f)."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2.0 * q)
    b0, b1, b2 = 1.0 + alpha * A, -2.0 * np.cos(w0), 1.0 - alpha * A
    a0, a1, a2 = 1.0 + alpha / A, -2.0 * np.cos(w0), 1.0 - alpha / A
    e1 = np.exp(-1j * 2.0 * np.pi * np.asarray(f) / sr)
    e2 = e1 * e1
    h = (b0 + b1 * e1 + b2 * e2) / (a0 + a1 * e1 + a2 * e2)
    return 20.0 * np.log10(np.abs(h) + 1e-12)

def grid_labels_from_bells(freqs, gains):
    """Project free bells onto the fixed grid. Assumes the plugin implements
    standard RBJ peaking biquads (true for plugins_port EQ — same math)."""
    assert len(freqs) == len(gains)
    total = np.zeros(GRID_N)
    for f0, g in zip(freqs, gains):
        total += rbj_peak_db(GRID_FREQS, float(f0), float(g))
    return total.astype(np.float64)  # dB per band, both signs

def normalize_grid_db(g):
    lo, hi = GRID_DB_RANGE
    return (np.asarray(g) - lo) / (hi - lo)

def denormalize_grid_db(gn):
    lo, hi = GRID_DB_RANGE
    return np.asarray(gn) * (hi - lo) + lo

# Sanity: one +6 dB bell exactly on grid center 7 → label[7] ≈ +6, neighbors fall off
_probe = grid_labels_from_bells((float(GRID_FREQS[7]),), (6.0,))
print(f"Grid: {GRID_N} bands {GRID_FMIN_HZ:.0f}–{GRID_FMAX_HZ:.0f} Hz "
      f"(spacing {np.log2(GRID_FREQS[1]/GRID_FREQS[0]):.3f} oct)")
print(f"  Probe bell +6dB @ band 7 ({GRID_FREQS[7]:.0f} Hz): "
      f"label[7]={_probe[7]:+.2f} dB, neighbors {_probe[6]:+.2f}/{_probe[8]:+.2f} dB")
print(f"Gender oversample p={GENDER_OVERSAMPLE_PROB:.3f} "
      f"(m {MALE_FREQ_RANGE[0]:.0f}-{MALE_FREQ_RANGE[1]:.0f}, "
      f"f {FEMALE_FREQ_RANGE[0]:.0f}-{FEMALE_FREQ_RANGE[1]:.0f})")
