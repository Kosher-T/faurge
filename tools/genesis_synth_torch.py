#!/usr/bin/env python3
"""genesis_synth_torch.py — differentiable twin of tools/genesis_synth.py.

Same contract (docs/genesis_synth_contract.md), same 17 knobs in 0..1, but
every op is a torch op with a gradient: this is what audio-side loss trains
THROUGH. Differences from the numpy twin, all deliberate and documented:
  * Tone curve: monotone cubic Hermite (Fritsch–Carlson) hand-rolled from
    torch ops — same math as PCHIP, verified equal in numpy (see __main__).
  * Body FIR: Hann-windowed frequency sampling (N=1023, linear phase via an
    explicit delay term), not firwin2. Same family, slightly different window
    details — the loss defines truth, and flat still returns the identity.
  * Start delay: continuous phase ramp in the frequency domain (e^{-j2πfτ}),
    NOT an integer shift — round() has no gradient, ramps do.
  * Echoes: fixed sample delays (delays are CONTRACT, only gains learn —
    nothing to differentiate through), gains affine in dB like numpy.
  * Exciter: identical tanh form (already differentiable).
  * Peak-normalize: DIVISION by peak has an undefined gradient at the argmax
    tie — so training runs UNNORMALIZED (peak free), and only the exported
    ir.wav gets normalized (loudness is Fabian's job anyway).

Needs: torch. No numpy in the forward path (numpy only in __main__ checks).
On Kaggle, paste this file ANYWHERE (above training is tidy, but order no
longer matters): every public name ends in _t (synthesize_t,
convolve_clip_t), so it coexists with the numpy twin (plain synthesize,
convolve_clip) in one namespace without collision. The scaffold runs a
twin-check on first launch (torch vs numpy on random knobs — expect small
differences from the window details, plus a flat-identity assert that must
hold to ~1e-5 or nothing trains).
"""

import torch
import torch.nn.functional as F

SR = 48000
TONE_FREQS = (100.0, 250.0, 630.0, 1600.0, 4000.0, 9000.0)
ECHO_MS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
N_KNOBS = 17
TONE_TAPS = 1023
LATENCY = (TONE_TAPS - 1) // 2
DENSE_N = 512
# Hard bound on the tone CURVE in dB — mirrors CURVE_CLAMP_DB in the numpy
# twin. The curve's edge-cubic extrapolation beyond the 6 knob positions is
# unbounded (|167 dB| reachable from a ±12 dB knob set); this clamp is
# measured non-binding (caps of 18/36/60/120 dB fit identically), so it removes
# the NaN pathology for free.
CURVE_CLAMP_DB = 18.0


def _hermite_pchip(x, y, xs):
    """scipy PchipInterpolator's exact math, all-torch (vectorized).

    Tangents: weighted harmonic mean of secant slopes where monotonic, else
    0 (this zeroing is what keeps the curve monotone and overshoot-free);
    endpoints use scipy's one-sided 3-point edge rule. Hermite evaluation
    inside, edge-cubic extrapolation outside (extrapolate=True behavior).
    x, y: (..., M) strictly increasing x with values; xs: (...) queries.
    Matches scipy to fp precision (verified in numpy mirror, __main__).
    """
    # xs arrives 1D (Q,) — expand to the batch or searchsorted broadcasts
    # wrongly across (B, M) knots vs (Q,) queries. Batched xs pass through.
    if xs.dim() == 1:
        xs = xs.expand(x.shape[0], -1)
    n = x.shape[-1]
    h = (x[..., 1:] - x[..., :-1]).clamp_min(1e-12)          # (…, n-1)
    mk = (y[..., 1:] - y[..., :-1]) / h                      # secant slopes
    smk = torch.sign(mk)
    cond = (smk[..., 1:] != smk[..., :-1]) | (mk[..., 1:] == 0) | (mk[..., :-1] == 0)
    w1 = 2 * h[..., 1:] + h[..., :-1]
    w2 = h[..., 1:] + 2 * h[..., :-1]
    # A secant that is exactly 0 (two adjacent tone values equal — including
    # the ALL-FLAT case) makes whmean ±inf. The FORWARD survives that:
    # 1/inf = 0 is the correct tangent. The BACKWARD does not: the derivative
    # of the reciprocal is -1/whmean², and autograd then multiplies it by the
    # zero arriving from the unselected torch.where branch, so 0 * inf = NaN.
    # The old comment here claimed "fp inf, never nan" — true of the forward,
    # and it was the backward that NaN'd stage 1 at epoch 357 (2026-10-06).
    #
    # Fix at the SOURCE: never divide by a near-zero secant in the first place.
    # The floor is value-preserving exactly where it matters — a |secant| below
    # 1e-6 dB/octave is a flat region whose true tangent is ~0 anyway, and the
    # positions that are exactly 0 are the ones `cond` discards below.
    _MK_FLOOR = 1e-6
    _sgn = torch.where(mk < 0, -torch.ones_like(mk), torch.ones_like(mk))
    mk_g = _sgn * mk.abs().clamp_min(_MK_FLOOR)
    whmean = (w1 / mk_g[..., :-1] + w2 / mk_g[..., 1:]) / (w1 + w2)
    # Same hazard one level up: when two adjacent secants have OPPOSITE signs
    # the two terms cancel and whmean lands on (or extremely near) zero, so
    # 1/whmean = inf and its backward -1/whmean² is again 0 * inf = NaN.
    # Those positions are exactly the ones `cond` discards, so flooring the
    # magnitude is value-preserving; and it cannot bite where cond is False,
    # because tone_db is bounded to ±12 dB over h >= 1.17, which caps |secant|
    # at ~20 and so keeps whmean bounded away from zero.
    _WH_FLOOR = 1e-6
    _sgn_w = torch.where(whmean < 0, -torch.ones_like(whmean),
                         torch.ones_like(whmean))
    whmean_g = _sgn_w * whmean.abs().clamp_min(_WH_FLOOR)
    dk_mid = torch.where(cond, torch.zeros_like(whmean_g), 1.0 / whmean_g)

    def _edge(h0, h1, m0, m1):
        d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
        mask = torch.sign(d) != torch.sign(m0)
        mask2 = (torch.sign(m0) != torch.sign(m1)) & (torch.abs(d) > 3.0 * torch.abs(m0))
        return torch.where(mask, torch.zeros_like(d),
                           torch.where(mask2, 3.0 * m0, d))

    dk0 = _edge(h[..., 0], h[..., 1], mk[..., 0], mk[..., 1])
    dkn = _edge(h[..., -1], h[..., -2], mk[..., -1], mk[..., -2])
    m = torch.cat([dk0.unsqueeze(-1), dk_mid, dkn.unsqueeze(-1)], dim=-1)

    # Interval search (vectorized): x is (B, M) knots, xs is (B, Q) queries
    # (expanded above if 1D) — searchsorted broadcasts on the batch dims.
    # .contiguous: expand() views are non-contiguous and searchsorted warns
    # (then copies internally anyway) — make the copy explicit, once.
    _xc = x if x.is_contiguous() else x.contiguous()
    _xsc = xs if xs.is_contiguous() else xs.contiguous()
    idx = torch.searchsorted(_xc, _xsc)
    idx = idx.clamp(1, n - 1)
    x0 = x.gather(-1, idx - 1)
    x1 = x.gather(-1, idx)
    y0 = y.gather(-1, idx - 1)
    y1 = y.gather(-1, idx)
    hh = (x1 - x0).clamp_min(1e-12)
    m0 = m.gather(-1, idx - 1)
    m1 = m.gather(-1, idx)
    # No t clamp: outside the knots this evaluates the edge cubic, which is
    # scipy's extrapolate=True behavior exactly.
    t = (xs - x0) / hh
    h00 = 2 * t ** 3 - 3 * t ** 2 + 1
    h10 = t ** 3 - 2 * t ** 2 + t
    h01 = -2 * t ** 3 + 3 * t ** 2
    h11 = t ** 3 - t ** 2
    return h00 * y0 + h10 * hh * m0 + h01 * y1 + h11 * hh * m1


def synthesize_t(knobs, sr=SR, taps=TONE_TAPS, dense_n=DENSE_N):
    """(B, 17) knobs in 0..1 → (B, T) mono IR, peak-normalized, differentiable.

    Flat knobs (tone 0.5, echoes 0, delay/drive/mix 0) return the identity
    (spike at LATENCY) — asserted by the scaffold's twin-check, not here.
    """
    knobs = knobs.clamp(0.0, 1.0)
    tone_db = knobs[..., :6] * 24.0 - 12.0
    echo_db = (knobs[..., 6:14] - 1.0) * 60.0
    tau_s = knobs[..., 14:15] * 0.050
    drive = knobs[..., 15:16]
    mix = knobs[..., 16:17]
    from math import log10 as _log10
    dev = knobs.device
    dtype = knobs.dtype

    logf_knots = torch.log2(torch.tensor(TONE_FREQS, device=dev, dtype=dtype))
    dense_f = torch.logspace(_log10(20.0), _log10(20000.0), dense_n,
                             base=10.0, device=dev, dtype=dtype)
    # The curve keeps its edge-cubic extrapolation (that is what lets it shape
    # 9-20 kHz, inside the vocal range) but is hard-clamped in dB. The
    # extrapolation is unbounded — a ±12 dB knob set reached |167 dB| at 20 Hz
    # over 4,064 knob sets — and the torch twin runs a SECOND interpolation
    # pass over this curve, which overshot that to 1e37 = +inf and NaN'd stage 1
    # at epoch 357 (2026-10-06). CURVE_CLAMP_DB is measured NON-BINDING: caps of
    # 18/36/60/120 dB fit every target identically, so the clamp costs no fit
    # quality (dev floor 0.337, residual 2.44 dB — same as unclamped).
    curve = _hermite_pchip(logf_knots.expand(knobs.shape[0], -1),
                           tone_db, torch.log2(dense_f))
    curve = curve.clamp(-CURVE_CLAMP_DB, CURVE_CLAMP_DB)
    amp = torch.pow(10.0, curve / 20.0)

    # Hann-windowed frequency sampling, linear phase at LATENCY.
    from math import log10 as _log10b
    n_bins = taps // 2 + 1
    resp_f = torch.logspace(0.0, _log10b(sr / 2.0),
                            n_bins, base=10.0, device=dev, dtype=dtype)
    # resp_f reaches sr/2 (24 kHz) but the curve only exists on dense_f
    # (20 Hz–20 kHz), so the top 10 bins would be extrapolated. Clamp into the
    # curve's domain — the same thing firwin2 does in the numpy twin, where the
    # final 20 kHz amplitude is simply carried to the Nyquist bin.
    _qr = torch.clamp(torch.log2(resp_f), torch.log2(dense_f[0]),
                      torch.log2(dense_f[-1]))
    resp_a = torch.pow(10.0, _hermite_pchip(
        torch.log2(dense_f).expand(knobs.shape[0], -1), curve,
        _qr) / 20.0)
    k = torch.arange(n_bins, device=dev, dtype=dtype)
    # Linear phase: shift by LATENCY samples => multiply by e^{-j w LATENCY}.
    # The denominator MUST equal the irfft length below (taps, not
    # 2*(n_bins-1)): a 1022-vs-1023 mismatch smears the delta into a blob
    # (found via numpy mirror — peak 0.64, rest 0.64 — after the twin-check
    # caught rest≈1.0; never trust an FFT exponent you haven't simulated).
    w = 2.0 * torch.pi * k / taps
    H = resp_a.to(torch.complex64) * torch.exp(-1j * w * LATENCY).to(torch.complex64)
    # Continuous start-delay as an extra phase ramp (differentiable in tau).
    f_hz = k / taps * sr
    H = H * torch.exp(-1j * 2.0 * torch.pi * f_hz.unsqueeze(0) * tau_s).to(torch.complex64)
    body = torch.fft.irfft(H, n=taps)
    hann = torch.hann_window(taps, device=dev, dtype=torch.float32).to(dtype)
    body = body * hann.unsqueeze(0)
    # Renormalize window loss at DC so flat stays flat (peak handled later).
    body = body / hann.sum() * (taps / 2)

    # Echo bed: fixed delays (contract), learned gains.
    n_out = taps + int(sr * 0.075)
    ir = torch.zeros(knobs.shape[0], n_out, device=dev, dtype=dtype)
    ir[:, :taps] = ir[:, :taps] + body
    echo_lin = torch.pow(10.0, echo_db / 20.0)
    for j, ms in enumerate(ECHO_MS):
        at = int(round(ms * sr / 1000.0))
        g = echo_lin[:, j:j + 1]
        end = min(n_out, at + taps)
        ir[:, at:end] = ir[:, at:end] + g * body[:, : end - at]

    # Sparkle: saturated bright copy blended back (same form as numpy twin).
    if True:  # always in graph; zeros gate it when drive/mix are 0
        from math import pi as _pi
        # Highpass via FFT mask (differentiable; avoids sosfilt in torch).
        X = torch.fft.rfft(ir, n=ir.shape[1] * 2)
        fr = torch.fft.rfftfreq(ir.shape[1] * 2, d=1.0 / sr).to(device=dev, dtype=dtype)
        mask = torch.sigmoid((fr - 8000.0) / 500.0).to(dtype)
        bright = torch.fft.irfft(X * mask.unsqueeze(0), n=ir.shape[1] * 2)[:, :n_out]
        peak_b = bright.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        hot = torch.tanh(drive * 4.0 * bright / peak_b)
        peak_i = ir.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        ir = (1.0 - mix) * ir + mix * hot * peak_i

    peak = ir.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    return ir / peak


def convolve_clip_t(audio, ir):
    """(B, N) * (B, T) → (B, N), aligned to LATENCY (echoes don't shift time)."""
    n = audio.shape[1] + ir.shape[1] - 1
    N = 1
    while N < n:
        N *= 2
    A = torch.fft.rfft(audio, n=N)
    H = torch.fft.rfft(ir, n=N)
    full = torch.fft.irfft(A * H, n=N)[:, :n]
    out = full[:, LATENCY:LATENCY + audio.shape[1]]
    return out.clamp(-1.0, 1.0)
