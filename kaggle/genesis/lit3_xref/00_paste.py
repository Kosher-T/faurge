# ══════════════════════════════════════════════════════════════════════
# VENDORED CELL — READ THIS BEFORE EDITING.
# ══════════════════════════════════════════════════════════════════════
# This cell is a COPY of kaggle/genesis/lit2_staged/00_paste.py, baked in so the notebook is self-contained.
# The two must never drift:
#   - source of truth is ALWAYS kaggle/genesis/lit2_staged/00_paste.py — edit it, never this.
#   - after editing it, re-run: python3 tools/vendor_cell.py kaggle/genesis/lit2_staged/00_paste.py kaggle/genesis/lit3_xref/00_paste.py
#   - tools/cells_to_ipynb.py refuses to build if the fingerprint below does
#     not match the source. That check is the whole reason this header exists.
# VENDORED-FROM: kaggle/genesis/lit2_staged/00_paste.py  md5: ee18e1bac6e60c8dc2e746b25b35d31c
# ══════════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════════
# VENDORED CELL — READ THIS BEFORE EDITING.
# ══════════════════════════════════════════════════════════════════════
# This cell is a COPY of kaggle/genesis/lit2_eyes_hands/00_paste.py, baked in so the notebook is self-contained.
# The two must never drift:
#   - source of truth is ALWAYS kaggle/genesis/lit2_eyes_hands/00_paste.py — edit it, never this.
#   - after editing it, re-run: python3 tools/vendor_cell.py kaggle/genesis/lit2_eyes_hands/00_paste.py kaggle/genesis/lit2_staged/00_paste.py
#   - tools/cells_to_ipynb.py refuses to build if the fingerprint below does
#     not match the source. That check is the whole reason this header exists.
# VENDORED-FROM: kaggle/genesis/lit2_eyes_hands/00_paste.py  md5: 37e9d1c4551411c0c1fc61feb68d3a4d
# ══════════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════════
# VENDORED CELL — READ THIS BEFORE EDITING.
# ══════════════════════════════════════════════════════════════════════
# This cell is a COPY of tools/genesis_synth.py, baked in so the notebook is self-contained.
# The two must never drift:
#   - source of truth is ALWAYS tools/genesis_synth.py — edit it, never this.
#   - after editing it, re-run: python3 tools/vendor_cell.py tools/genesis_synth.py kaggle/genesis/lit2_eyes_hands/00_paste.py
#   - tools/cells_to_ipynb.py refuses to build if the fingerprint below does
#     not match the source. That check is the whole reason this header exists.
# VENDORED-FROM: tools/genesis_synth.py  md5: bc9563485a085829022b2fb1fc97edfa
# ══════════════════════════════════════════════════════════════════════

#!/usr/bin/env python3
"""genesis_synth.py — the fixed box: 19 knob values → ir.wav samples.

This is the SAME box in training data generation and (later) in the
trainable pipeline: deterministic, smooth (small knob nudges = small sound
changes), no learning inside. Contract: docs/genesis_synth_contract.md.

Knobs (all 0..1), in order:
  [0:6]   tone gains at [100, 250, 630, 1600, 4000, 9000] Hz → ±12 dB
  [6:14]  early echoes at [0.5, 1, 2, 4, 8, 16, 32, 64] ms → silent..full
  [14]    start delay → 0..50 ms
  [15]    exciter drive → clean..hot
  [16]    exciter mix → dry..full
  [17]    diffuse tail level → silent..0 dB (vs direct peak); 0 gates off
  [18]    T60 of the tail → 50 ms..1.6 s, exponential

Why [17:19] exist: the bank exam (2026-10-19) showed 80% of the real IR bank
is diffuse reverb tails, which 8 discrete taps cannot express in the
envelope sense (halls: env residual 2.6-8.7 dB, eye ratio 0.8-1.3). The tail
is exponentially-decayed noise shaped by the SAME tone body, so tone knobs
color the tail too (as in a real room). The noise texture is a fixed
canonical vector, not knob-hashed: a hash would make a 1e-9 knob nudge swap
the whole tail texture and break the smoothness contract.

Needs: numpy + scipy (firwin2/PCHIP). No torch here — the differentiable
twin arrives when audio-loss training does; data generation needs numpy only.
"""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import firwin2, fftconvolve

SR = 48000
TONE_FREQS = np.array([100.0, 250.0, 630.0, 1600.0, 4000.0, 9000.0])
ECHO_MS = np.array([0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0])
N_KNOBS = 19
TONE_TAPS = 1023  # short body filter (mic chains live under 100 ms)
TAIL_MAX_S = 1.6          # knob [18] at 1.0 → T60 = 1.6 s
TAIL_T60_MIN_S = 0.05     # knob [18] at 0.0 → T60 = 50 ms
TAIL_SEED = 20261019      # fixed texture, see docstring
TAIL_NOISE_LEN = int(TAIL_MAX_S * SR)


_TAIL_SHAPED_CACHE = {}


def _shaped_noise(body):
    """Canonical noise convolved with the tone body, full length, cached by
    body content. The same body is rendered against ~60 tail candidates in
    the fitter's grid, so recomputing a 77k-sample convolution each time
    would be the dominant cost."""
    key = body.tobytes()
    shaped = _TAIL_SHAPED_CACHE.get(key)
    if shaped is None:
        shaped = fftconvolve(tail_noise(), body, mode="full")
        if len(_TAIL_SHAPED_CACHE) >= 4:
            _TAIL_SHAPED_CACHE.pop(next(iter(_TAIL_SHAPED_CACHE)))
        _TAIL_SHAPED_CACHE[key] = shaped
    return shaped


def tail_template(body, t60_s, n):
    """Unit-peak tail waveform of length n: canonical noise shaped by the
    tone `body`, exponentially decaying at T60. Shared by synthesize (where
    it is scaled by the level knob) and by the fitters (where its level is
    solved for). Deterministic."""
    t = np.arange(n) / SR
    tau = t60_s / 6.907755278982137  # e^-6.9078 = -60 dB
    shaped = _shaped_noise(np.asarray(body, dtype=np.float64))[:n]
    peak = np.abs(shaped).max()
    if peak > 0:
        shaped = shaped / peak
    return shaped * np.exp(-t / tau)


_TAIL_NOISE = None


def tail_noise():
    """Canonical 1.6 s of seeded white noise (cached)."""
    global _TAIL_NOISE
    if _TAIL_NOISE is None:
        _TAIL_NOISE = np.random.RandomState(TAIL_SEED).randn(TAIL_NOISE_LEN)
    return _TAIL_NOISE
# Hard bound on the tone CURVE, in dB. The curve is a cubic through 6 points
# spanning 100 Hz–9 kHz, but it is sampled from 20 Hz to 20 kHz — so outside the
# knob range it is an edge-cubic extrapolation, and that extrapolation is
# UNBOUNDED. Measured over 4,064 knob sets it reached |167 dB| from a ±12 dB
# knob setting, which broke the contract's own "smooth, downhill everywhere"
# rule and is what NaN'd stage 1 at epoch 357 (2026-10-06): the numpy twin got
# away with it, but the torch twin runs a second interpolation over the curve and
# overshot to 1e37 = +inf.
#
# 18 dB = 1.5x the ±12 dB knob range. It is deliberately NON-BINDING: re-fitting
# every target under caps of 18/36/60/120 dB gives identical results (the fit
# never asks for more than ±18), so this clamp removes the pathology without
# costing a single bit of fit quality — verified dev floor 0.337 and 2.44 dB
# residual, both exactly what the unclamped box produced.
CURVE_CLAMP_DB = 18.0


def denormalize_knobs(k):
    """0..1 knobs → physical units dict. Inverse: normalize_knobs."""
    k = np.asarray(k, dtype=np.float64)
    assert k.shape == (N_KNOBS,), f"want {N_KNOBS} knobs, got {k.shape}"
    return {
        "tone_db": k[0:6] * 24.0 - 12.0,          # ±12 dB
        "echo_db": np.where(k[6:14] <= 0.0, -np.inf, (k[6:14] - 1.0) * 60.0),
        "predelay_ms": float(k[14] * 50.0),
        "drive": float(k[15]),
        "mix": float(k[16]),
        "tail_level": float(k[17]),               # raw knob; 0 = off
        "t60_ms": float(TAIL_T60_MIN_S * 1000.0
                        * (TAIL_MAX_S / TAIL_T60_MIN_S) ** k[18]),
    }


def normalize_knobs(p):
    """Physical units dict → 0..1 knobs (exact inverse of denormalize).
    Tail keys are optional: dicts from before the tail knobs existed (all
    rung-1/rung-2 IR presets) default to tails-off and render unchanged."""
    k = np.zeros(N_KNOBS)
    k[0:6] = (np.asarray(p["tone_db"]) + 12.0) / 24.0
    k[6:14] = np.asarray(p["echo_db"]) / 60.0 + 1.0
    k[14] = p["predelay_ms"] / 50.0
    k[15] = p["drive"]
    k[16] = p["mix"]
    k[17] = p.get("tail_level", 0.0)
    t60_ms = p.get("t60_ms", TAIL_T60_MIN_S * 1000.0)
    k[18] = np.log(t60_ms / (TAIL_T60_MIN_S * 1000.0)) / np.log(
        TAIL_MAX_S / TAIL_T60_MIN_S)
    return np.clip(k, 0.0, 1.0)


def tone_body(tone_db, sr=SR):
    """The box's body filter: smooth tone curve through the 6 knobs (no
    kinks, no overshoot), realized as a short linear-phase FIR.
    The edge-cubic extrapolation beyond the 6 knob positions is real (it
    is what lets the curve shape 9–20 kHz, inside the vocal range) but it
    is unbounded — hence CURVE_CLAMP_DB, see its definition above. Measured
    non-binding: caps of 18/36/60/120 dB fit identically. Shared by
    synthesize and the fitters (tail templates ride on it)."""
    dense_f = np.logspace(np.log10(20.0), np.log10(20000.0), 512)
    curve = PchipInterpolator(np.log2(TONE_FREQS),
                              np.asarray(tone_db, dtype=np.float64),
                              extrapolate=True)(np.log2(dense_f))
    curve = np.clip(curve, -CURVE_CLAMP_DB, CURVE_CLAMP_DB)
    amp = 10.0 ** (curve / 20.0)
    f = np.concatenate([[0.0], dense_f])
    f[0], f[-1] = 0.0, sr / 2
    a = np.concatenate([[amp[0]], amp])
    return firwin2(TONE_TAPS, f, a, fs=sr)


def synthesize(knobs, sr=SR):
    """Knobs (19,) in 0..1 → mono IR waveform (float64, peak-normalized).

    Steps mirror the contract: smooth tone curve → short body filter →
    echoes → start delay → sparkle blend → normalize. Flat knobs
    (tone 0.5, echoes 0, tail 0, delay 0, drive/mix 0) return the identity:
    a single spike at sample 0 (checked in __main__).
    """
    knobs = np.asarray(knobs, dtype=np.float64)
    p = denormalize_knobs(knobs)

    # 1. Smooth tone curve through the 6 knobs, realized as a short body.
    body = tone_body(p["tone_db"], sr=sr)

    # 2. Early echoes: delayed, quieted copies added onto a longer bed.
    n_out = TONE_TAPS + int(sr * 0.075)  # body + 75 ms room for the echoes
    ir = np.zeros(n_out)
    ir[:TONE_TAPS] += body
    for delay_ms, gdb in zip(ECHO_MS, p["echo_db"]):
        if not np.isfinite(gdb):
            continue  # knob at 0 = that echo doesn't exist
        at = int(round(delay_ms * sr / 1000.0))
        g = 10.0 ** (gdb / 20.0)
        if at < n_out:
            end = min(n_out, at + TONE_TAPS)
            ir[at:end] += g * body[: end - at]

    # 2b. Diffuse tail: exponentially decaying tone-shaped noise starting at
    #     the direct. Level is relative to the pre-tail peak; knob 0 gates
    #     the whole path off (IR stays byte-identical to the 17-knob box).
    if knobs[17] > 0.0:
        level_db = (knobs[17] - 1.0) * 60.0
        t60_s = TAIL_T60_MIN_S * (TAIL_MAX_S / TAIL_T60_MIN_S) ** knobs[18]
        n_tail = int(round(t60_s * sr))
        tmpl = tail_template(body, t60_s, n_tail)
        tail = tmpl * (np.abs(ir).max() * 10.0 ** (level_db / 20.0))
        if n_tail > len(ir):
            ir = np.concatenate([ir, np.zeros(n_tail - len(ir))])
        ir[:n_tail] += tail

    # 3. Start delay: shift everything later, front stays silent.
    pre = int(round(p["predelay_ms"] * sr / 1000.0))
    if pre > 0:
        ir = np.concatenate([np.zeros(pre), ir])

    # 4. Sparkle: saturated copy of the bright part, blended back in.
    if p["mix"] > 0 and p["drive"] > 0:
        from scipy.signal import butter, sosfilt
        sos = butter(4, 8000.0, btype="highpass", fs=sr, output="sos")
        bright = sosfilt(sos, ir)
        hot = np.tanh(p["drive"] * 4.0 * bright / (np.abs(bright).max() + 1e-12))
        ir = (1.0 - p["mix"]) * ir + p["mix"] * hot * (np.abs(ir).max() + 1e-12)

    # 5. Peak-normalize (loudness is Fabian's job, never the IR's).
    peak = np.abs(ir).max()
    if peak > 0:
        ir = ir / peak
    return ir.astype(np.float64)


LATENCY = (TONE_TAPS - 1) // 2  # 511 samples (~10.6 ms): the body
# filter's fixed delay, where time 0 sits. Echoes hang later; Fabian's live
# convolver compensates this same constant.


def convolve_clip(audio, ir):
    """Full convolution, same length as input, aligned to the body delay
    (not the IR length — echoes must not shift time)."""
    from scipy.signal import fftconvolve
    full = fftconvolve(np.asarray(audio, dtype=np.float64), ir, mode="full")
    out = full[LATENCY:LATENCY + len(audio)]
    return np.clip(out, -1.0, 1.0)


if __name__ == "__main__":
    # Self-test 1: flat knobs must be the identity (spike at LATENCY —
    # the linear-phase body delay — silence elsewhere) AND convolving any
    # clip through it must return the clip itself.
    flat = np.zeros(N_KNOBS)
    flat[:6] = 0.5
    ir = synthesize(flat)
    peak_at = int(np.abs(ir).argmax())
    rest = np.abs(np.delete(ir, peak_at)).max()
    print(f"flat IR: peak {ir[peak_at]:.4f} at sample {peak_at} "
          f"(expect 1.0 at LATENCY={LATENCY}), loudest elsewhere {rest:.2e}")
    assert peak_at == LATENCY and rest < 1e-3, "flat knobs are not identity!"
    rng = np.random.RandomState(0)
    clip = rng.randn(SR).astype(np.float64) * 0.1  # stays inside ±1 (convolve_clip clips by design)
    assert np.abs(clip).max() < 1.0
    back = convolve_clip(clip, ir)
    assert np.abs(back - clip).max() < 1e-6, "identity IR does not pass audio through!"
    print(f"identity passthrough: max deviation {np.abs(back - clip).max():.2e}")

    # Self-test 2: knob round-trip (physical → 0..1 → physical).
    p = {"tone_db": [-8, -2, 0, 1, -4, -9], "echo_db": [-40, -50, -np.inf,
         -np.inf, -np.inf, -np.inf, -np.inf, -np.inf],
         "predelay_ms": 0.0, "drive": 0.0, "mix": 0.0}
    back = denormalize_knobs(normalize_knobs(p))
    assert np.allclose(back["tone_db"], p["tone_db"]), "tone round-trip broke"
    print("knob round-trip: exact")

    # Self-test 3: a dull cheap-mic preset renders short and finite.
    dull = normalize_knobs({"tone_db": [+2, +1, 0, -1, -5, -9],
                            "echo_db": [-25, -35] + [-np.inf] * 6,
                            "predelay_ms": 0.0, "drive": 0.0, "mix": 0.0})
    ir2 = synthesize(dull)
    assert np.all(np.isfinite(ir2)) and len(ir2) < SR * 0.2
    print(f"dull-mic IR: {len(ir2)} samples ({len(ir2)/SR*1000:.0f} ms), "
          f"finite, peak-normalized to {np.abs(ir2).max():.3f}")

    # Self-test 4: tail knobs. Tails-off must render exactly like the 17-knob
    # box (same length); tails-on must decay, stay finite, and be smooth.
    assert len(ir2) == TONE_TAPS + int(SR * 0.075), "tail gate changed tail-off length"
    hall = normalize_knobs({"tone_db": [0] * 6, "echo_db": [-np.inf] * 8,
                            "predelay_ms": 0.0, "drive": 0.0, "mix": 0.0,
                            "tail_level": 0.7, "t60_ms": 500.0})
    irh = synthesize(hall)
    early = np.sum(irh[:SR // 10] ** 2)
    late = np.sum(irh[len(irh) - SR // 10:] ** 2)
    assert np.all(np.isfinite(irh)) and late < early * 1e-3, "tail does not decay"
    nudge = hall.copy()
    nudge[17] += 1e-3
    d = np.abs(synthesize(nudge) - irh).max()
    assert d < 2e-3, f"tail level knob is not smooth ({d})"
    assert np.array_equal(synthesize(hall), irh), "tail is not deterministic"
    print(f"tail IR: {len(irh)} samples ({len(irh)/SR*1000:.0f} ms, T60 500 ms), "
          f"late/early energy {late/early:.1e}, smooth, deterministic")
    print("ALL SYNTH SELF-TESTS PASSED")
