# ══════════════════════════════════════════════════════════════════════
# VENDORED CELL — READ THIS BEFORE EDITING.
# ══════════════════════════════════════════════════════════════════════
# This cell is a COPY of kaggle/genesis/lit2_staged/cell_3.py, baked in so the notebook is self-contained.
# The two must never drift:
#   - source of truth is ALWAYS kaggle/genesis/lit2_staged/cell_3.py — edit it, never this.
#   - after editing it, re-run: python3 tools/vendor_cell.py kaggle/genesis/lit2_staged/cell_3.py kaggle/genesis/lit3_xref/cell_3.py
#   - tools/cells_to_ipynb.py refuses to build if the fingerprint below does
#     not match the source. That check is the whole reason this header exists.
# VENDORED-FROM: kaggle/genesis/lit2_staged/cell_3.py  md5: a2f470fd063a199fecb7d1146c1fbb58
# ══════════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════════
# VENDORED CELL — READ THIS BEFORE EDITING.
# ══════════════════════════════════════════════════════════════════════
# This cell is a COPY of kaggle/genesis/lit2_eyes_hands/cell_3.py, baked in so the notebook is self-contained.
# The two must never drift:
#   - source of truth is ALWAYS kaggle/genesis/lit2_eyes_hands/cell_3.py — edit it, never this.
#   - after editing it, re-run: python3 tools/vendor_cell.py kaggle/genesis/lit2_eyes_hands/cell_3.py kaggle/genesis/lit2_staged/cell_3.py
#   - tools/cells_to_ipynb.py refuses to build if the fingerprint below does
#     not match the source. That check is the whole reason this header exists.
#
# the 29 candidate eyes, FROZEN from rung 1 after it reached 100%
# VENDORED-FROM: kaggle/genesis/lit2_eyes_hands/cell_3.py  md5: c84895c4ffcb6075c00fd6ae0b13dabc
# ══════════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════════════════
# CELL 3 — EVERY CANDIDATE EYE (all tested locally on real clips first)
# ══════════════════════════════════════════════════════════════════════════════
# Two groups. (1) The established stack, ported verbatim from staged/cell_4:
# 528D ruler, 1/3-octave envelope, cepstrum, group delay. (2) The new eyes,
# each built AND direction-checked locally before this notebook existed:
# Tier-2 decay profiler (rt60/edt/c50/drr), tail slope, phase linearity, THD,
# MFCC, F0, formants, SNR/HNR, plus HF-ratio, high-quefrency cepstral peak,
# and xcorr-lag predelay.
#
# NO CLAP in this rung, on purpose: the question is whether the PHYSICAL /
# chain eyes carry the answer. CLAP rejoins once that is proven, not before —
# including it now would confound the answer (a texture eye can memorize
# clip→IR while the chain eyes learn nothing).
#
# Nothing here is kept by declaration. Cell_5's audit measures IR-sensitivity
# vs voice-dependence per block and cuts. Local pre-run on 8 clips x 10 IRs:
# 14 KEEP, flat/bands/hf WEAK-keep, kurt/thd/Tier-2-blind/F0/formants/SNR/HNR
# CUT. The notebook re-derives this on Kaggle data; the local numbers are the
# prediction, not the verdict.
import scipy.signal

def compute_ltas(audio, sr=SR, fft_size=FFT_SIZE, hop_size=HOP_SIZE, n_bands=LTAS_DIM):
    freqs, times, Zxx = scipy.signal.stft(audio, fs=sr, nperseg=fft_size, noverlap=fft_size - hop_size)
    power = np.abs(Zxx) ** 2
    # STFT freqs are linear: 0, 11.72, 23.44, ... Hz
    # For log-spaced LTAS, define band edges log-spaced in Hz
    if LTAS_LOG_SPACED:
        # Log-spaced edges from BARK_LOW_HZ to BARK_HIGH_HZ
        log_edges = np.logspace(np.log10(BARK_LOW_HZ), np.log10(BARK_HIGH_HZ), n_bands + 1)
        # Map each edge to the nearest STFT bin
        stft_freqs = np.fft.rfftfreq(fft_size, d=1.0 / sr)
        band_edges_bins = np.searchsorted(stft_freqs, log_edges)
        band_edges_bins = np.clip(band_edges_bins, 0, power.shape[0])
    else:
        low_bin = max(int(BARK_LOW_HZ / (sr / fft_size)), 1)
        high_bin = min(int(BARK_HIGH_HZ / (sr / fft_size)), power.shape[0])
        power = power[low_bin:high_bin, :]
        band_edges_bins = np.linspace(0, power.shape[0], n_bands + 1, dtype=int)

    # Normalise to the loudest band BEFORE the log, whichever binning is in
    # use. Without this, scaling the clip adds a constant 2*log10(g) to every
    # band, which the ref-dry delta is supposed to cancel — but the +1e-10
    # floor clamps quiet bands and breaks that cancellation, so ltas_d drifted
    # 0.31 under a 4x gain change (measured; see the level probe in this cell).
    # Making the reference relative makes invariance structural, not accidental.
    def _bands(edges):
        out = np.zeros(n_bands)
        for i in range(n_bands):
            lo, hi = edges[i], edges[i + 1]
            if hi <= lo:
                hi = lo + 1
            bp = power[lo:hi, :]
            out[i] = np.mean(bp) if bp.size > 0 else 1e-10
        return out

    ltas = _bands(band_edges_bins)
    ltas = ltas / max(ltas.max(), 1e-12)
    return np.log10(ltas + 1e-10)

def compute_lufs(audio, sr=SR):
    return np.clip(-0.691 + 10 * np.log10(np.mean(audio ** 2) + 1e-10), -70, 0)

def compute_crest(audio, frame_size=2048, hop_size=512):
    frames = [audio[i:i + frame_size] for i in range(0, len(audio) - frame_size, hop_size)]
    if not frames:
        return 0.0
    rms = np.sqrt(np.mean(np.array(frames) ** 2, axis=1) + 1e-10)
    peak = np.max(np.abs(np.array(frames)), axis=1) + 1e-10
    return np.mean(20 * np.log10(peak / rms + 1e-10))

def compute_zcr(audio, frame_size=2048, hop_size=512):
    frames = [audio[i:i + frame_size] for i in range(0, len(audio) - frame_size, hop_size)]
    if not frames:
        return 0.0
    return np.mean(np.sum(np.abs(np.diff(np.sign(np.array(frames)))), axis=1) / (2 * frame_size))

# ── Tier 1: Spectral features ────────────────────────────────────────────────

def compute_stft(audio, sr=SR, fft_size=FFT_SIZE, hop_size=HOP_SIZE):
    freqs, times, Zxx = scipy.signal.stft(audio, fs=sr, nperseg=fft_size, noverlap=fft_size - hop_size)
    mag = np.abs(Zxx)
    return freqs, mag

def compute_spectral_centroid(freqs, mag):
    power = mag ** 2
    total_power = np.sum(power, axis=0) + 1e-10
    centroid = np.sum(freqs[:, None] * power, axis=0) / total_power
    return np.mean(centroid)

def compute_spectral_bandwidth(freqs, mag, centroid_hz):
    power = mag ** 2
    total_power = np.sum(power, axis=0) + 1e-10
    bw = np.sqrt(np.sum(((freqs[:, None] - centroid_hz) ** 2) * power, axis=0) / total_power)
    return np.mean(bw)

def compute_spectral_flatness(mag):
    # Scale-invariant by construction: the geo/arith ratio of a spectrum is
    # unchanged when every bin is multiplied by g^2. The old absolute +1e-10
    # floors broke that for quiet clips (measured drift 0.70 at gain x0.25) —
    # normalise by the loudest bin instead, so the floor is always relative.
    power = mag ** 2
    power = power / max(power.max(), 1e-12)
    power = power + 1e-10
    log_power = np.log(power)
    geometric_mean = np.exp(np.mean(log_power, axis=0))
    arithmetic_mean = np.mean(power, axis=0) + 1e-10
    flatness = geometric_mean / arithmetic_mean
    return np.mean(np.clip(flatness, 0, 1))

def compute_spectral_flux(mag):
    # RELATIVE flux. The old version took sqrt(sum(diff(mag)**2)) on linear
    # magnitude, which scales exactly with gain — measured 0.75 relative change
    # at gain x0.25, i.e. this eye was reporting loudness, not the chain.
    # Dividing by each frame's RMS keeps the shape and drops the level.
    diff = np.diff(mag, axis=1)
    flux = np.sqrt(np.sum(diff ** 2, axis=0))
    # rms over the SAME frames the differences span (mag[:, :-1]), or the
    # two vectors differ by one and will not broadcast
    rms = np.sqrt(np.mean(mag[:, :-1] ** 2, axis=0))
    return np.mean(flux / (rms + 1e-12))

def compute_spectral_rolloff(freqs, mag, threshold=0.85):
    power = mag ** 2
    cumulative = np.cumsum(power, axis=0)
    # scale-free: normalise the cumulative sum by its own top, so the guard
    # below is relative instead of an absolute 1e-10 that only bites on quiet
    # clips (measured drift 0.10 at gain x0.25)
    total = cumulative[-1:, :]
    cumulative = cumulative / (total + 1e-12)
    ratio = cumulative
    rolloff_bins = np.argmax(ratio >= threshold, axis=0)
    rolloff_hz = freqs[rolloff_bins]
    return np.mean(rolloff_hz)

def compute_spectral_skewness(freqs, mag):
    power = mag ** 2
    total_power = np.sum(power, axis=0) + 1e-10
    centroid = np.sum(freqs[:, None] * power, axis=0) / total_power
    normalized = (freqs[:, None] - centroid) / (np.sqrt(np.sum(((freqs[:, None] - centroid) ** 2) * power, axis=0) / total_power) + 1e-10)
    skew = np.sum(normalized ** 3 * power, axis=0) / total_power
    return np.mean(skew)

def compute_spectral_kurtosis(freqs, mag):
    power = mag ** 2
    total_power = np.sum(power, axis=0) + 1e-10
    centroid = np.sum(freqs[:, None] * power, axis=0) / total_power
    std = np.sqrt(np.sum(((freqs[:, None] - centroid) ** 2) * power, axis=0) / total_power) + 1e-10
    normalized = (freqs[:, None] - centroid) / std
    kurt = np.sum(normalized ** 4 * power, axis=0) / total_power - 3.0
    return np.mean(kurt)

def compute_spectral_slope(freqs, mag):
    mean_mag = np.mean(mag, axis=1) + 1e-10
    log_mag = 20 * np.log10(mean_mag)
    valid = freqs > 0
    x = np.log2(freqs[valid])
    y = log_mag[valid]
    slope = np.polyfit(x, y, 1)[0]
    return slope

def compute_band_energy_ratios(freqs, mag, sr=SR):
    power = np.mean(mag ** 2, axis=1)
    total = np.sum(power) + 1e-10
    edges_hz = [20, 100, 500, 2000, 6000, 20000]
    ratios = []
    for i in range(len(edges_hz) - 1):
        low_bin = np.searchsorted(freqs, edges_hz[i])
        high_bin = np.searchsorted(freqs, edges_hz[i + 1])
        band_energy = np.sum(power[low_bin:high_bin])
        ratios.append(band_energy / total)
    return np.array(ratios)

def compute_rms_energy(audio):
    rms = np.sqrt(np.mean(audio ** 2) + 1e-10)
    return np.clip(20 * np.log10(rms + 1e-10), -60, 0)

# ── 528D: Ursula's exact ruler minus RMS (last slot) ──────────────────────────
# RMS is appended last in the 529D layout, so cutting it is slicing, not
# surgery — zero new DSP code, bit-identical to Ursula's ruler otherwise.

def extract_metrics_528d(audio, sr=SR):
    """528D = 512 LTAS log-spaced + 16 other (RMS cut)."""
    ltas = compute_ltas(audio, sr)
    lufs = np.array([compute_lufs(audio, sr)])
    crest = np.array([compute_crest(audio)])
    zcr = np.array([compute_zcr(audio)])
    freqs, mag = compute_stft(audio, sr)
    centroid_hz = compute_spectral_centroid(freqs, mag)
    spectral_features = np.array([
        compute_spectral_centroid(freqs, mag),
        compute_spectral_bandwidth(freqs, mag, centroid_hz),
        compute_spectral_flatness(mag),
        compute_spectral_flux(mag),
        compute_spectral_rolloff(freqs, mag),
        compute_spectral_skewness(freqs, mag),
        compute_spectral_kurtosis(freqs, mag),
        compute_spectral_slope(freqs, mag),
    ])
    band_ratios = compute_band_energy_ratios(freqs, mag, sr)
    tier1 = np.concatenate([spectral_features, band_ratios])
    return np.concatenate([ltas, lufs, crest, zcr, tier1]).astype(np.float32)


# ── Chain-delta eyes (Input D): the linear difference itself ─────────────────
# Smoothing kills phoneme content (fine structure), keeps chain (broad shape).

def third_octave_envelope(audio, sr=SR, n_bands=32, fmin=50.0, fmax=16000.0):
    """Smoothed log magnitude spectrum (1/3-octave-ish bins)."""
    freqs, mag = compute_stft(audio, sr)
    power = np.mean(mag ** 2, axis=1)
    power = power / max(power.max(), 1e-12) + 1e-12
    edges = np.logspace(np.log10(fmin), np.log10(fmax), n_bands + 1)
    env = np.zeros(n_bands)
    for i in range(n_bands):
        lo = np.searchsorted(freqs, edges[i])
        hi = np.searchsorted(freqs, edges[i + 1])
        if hi <= lo:
            hi = lo + 1
        env[i] = np.log10(np.mean(power[lo:hi]) + 1e-12)
    return env.astype(np.float32)


def cepstral_vector(audio, sr=SR, n_ceps=13):
    """Low-quefrency cepstrum: filter (mic/room) separated from source."""
    freqs, mag = compute_stft(audio, sr)
    logmag = np.log(np.mean(mag, axis=1) + 1e-10)
    from scipy.fft import dct
    return dct(logmag, type=2, norm='ortho')[:n_ceps].astype(np.float32)


def groupdelay_stats(audio, sr=SR):
    """Mean/std of per-frame group delay (the only phase eyes in the set)."""
    freqs, times, Zxx = scipy.signal.stft(audio, fs=sr, nperseg=2048,
                                          noverlap=2048 - 512)
    phase = np.unwrap(np.angle(Zxx + 1e-12), axis=0)
    w = 2.0 * np.pi * np.fft.rfftfreq(2048, d=1.0 / sr)
    dw = w[1] - w[0]
    gd = -np.diff(phase, axis=0) / dw  # seconds, per bin per frame
    m = np.isfinite(gd)
    return np.array([np.mean(gd[m]), np.std(gd[m])], dtype=np.float32)



def _acorr_fft(x):
    """Autocorrelation via FFT (O(n log n)). Same values as np.correlate for
    the lags we use, ~50x faster than per-frame time-domain correlation."""
    n = 1
    while n < 2 * len(x):
        n *= 2
    X = np.fft.rfft(x, n=n)
    return np.fft.irfft(X * X.conj(), n=n)[:len(x)].real


# ── onset-decay profiler (feeds RT60, EDT, C50, DRR) ──────────────────────────


def _onsets(audio, sr=SR, min_gap_s=0.3, top_k=12):
    """Sample indices of the strongest energy onsets. Envelope = RMS over
    10 ms; an onset is a local max that jumps >6 dB above the preceding
    100 ms floor. Returns [] when the clip has no usable transient."""
    hop = int(sr * 0.010)
    n = max(1, len(audio) // hop)
    env = np.array([np.sqrt(np.mean(audio[i * hop:(i + 1) * hop] ** 2) + 1e-12)
                    for i in range(n)])
    floor = np.maximum.accumulate(
        np.concatenate([np.full(10, env[:10].mean() + 1e-12), env]))[:n]
    peak = (env[1:-1] > env[:-2]) & (env[1:-1] >= env[2:])
    idx = np.nonzero(peak)[0] + 1
    loud = env[idx] > np.median(env) * 2.0
    jump = 20 * np.log10(env[idx] / (floor[idx] + 1e-12)) > 6.0
    idx = idx[loud & jump]
    keep, last = [], -10 ** 9
    for i in idx[np.argsort(-env[idx])]:
        if i - last >= int(min_gap_s / 0.010):
            keep.append(i)
            last = i
        if len(keep) >= top_k:
            break
    return sorted(int(i * hop) for i in keep)


def decay_profiler(audio, sr=SR):
    """Blind decay read from a vocal clip. Returns dict with:
      rt60_s, edt_s  — seconds, from log-energy slope fits (clamped [0, 2])
      c50_db, drr_db — early/late and direct/reverb energy ratios (clamped)
      n_onsets       — how many onsets the fit used (0 = degenerate)
    For a dry clip the late energy is ~0, so C50/DRR read large — that IS the
    dry-vs-wet signal, and the delta between input and reference carries it.
    """
    out = dict(rt60_s=0.0, edt_s=0.0, c50_db=60.0, drr_db=60.0, n_onsets=0)
    on = _onsets(audio, sr)
    if not on:
        return out
    win = int(sr * 0.005)
    slopes_rt, slopes_edt, c50s, drrs = [], [], [], []
    for n0 in on:
        seg = audio[n0:n0 + int(sr * 0.25)]
        if len(seg) < int(sr * 0.2):
            continue
        t = np.arange(len(seg)) / sr
        e = np.array([np.sqrt(np.mean(seg[max(0, i - win):i + win] ** 2) + 1e-12)
                      for i in range(0, len(seg), win)])
        te = np.arange(len(e)) * (win / sr)
        ldb = 20 * np.log10(e + 1e-12)
        # RT60 slope: fit 10–150 ms after onset
        m = (te >= 0.010) & (te <= 0.150)
        if m.sum() >= 5:
            s = np.polyfit(te[m], ldb[m], 1)[0]
            if s < -1.0:
                slopes_rt.append(s)
        # EDT slope: fit 5–50 ms (the first 10 dB live here)
        m2 = (te >= 0.005) & (te <= 0.050)
        if m2.sum() >= 4:
            s2 = np.polyfit(te[m2], ldb[m2], 1)[0]
            if s2 < -1.0:
                slopes_edt.append(s2)
        e2 = seg.astype(np.float64) ** 2
        d = e2[:int(0.0025 * sr)].sum() + 1e-12          # direct, 2.5 ms
        early = e2[:int(0.050 * sr)].sum() + 1e-12       # 0–50 ms
        late = e2[int(0.050 * sr):int(0.200 * sr)].sum() + 1e-12
        c50s.append(10 * np.log10(early / late))
        drrs.append(10 * np.log10(d / (early - d + late + 1e-12)))
    if slopes_rt:
        out['rt60_s'] = float(np.clip(-60.0 / np.median(slopes_rt), 0.0, 2.0))
    if slopes_edt:
        out['edt_s'] = float(np.clip(-60.0 / np.median(slopes_edt), 0.0, 2.0))
    if c50s:
        out['c50_db'] = float(np.clip(np.median(c50s), -20.0, 60.0))
    if drrs:
        out['drr_db'] = float(np.clip(np.median(drrs), -20.0, 60.0))
    out['n_onsets'] = len(on)
    return out


def tier2_vector(audio, sr=SR):
    """The 7 Tier-2 dims that exist for mono (IACC excluded — constant 1.0).
    Order: [rt60_s, edt_s, c50_db, drr_db, tail_slope, phase_lin, thd_db]."""
    d = decay_profiler(audio, sr)
    ts = tail_slope(audio, sr)
    pl = phase_linearity(audio, sr)
    th = thd_db(audio, sr)
    return np.array([d['rt60_s'], d['edt_s'], d['c50_db'], d['drr_db'],
                     ts, pl, th], dtype=np.float32)


# ── tail spectral slope ──────────────────────────────────────────────────────


def tail_slope(audio, sr=SR):
    """dB/octave slope of the LATE energy (50–150 ms after strong onsets),
    averaged. The echo bed's tone. Returns 0.0 when no onset qualifies."""
    on = _onsets(audio, sr)
    slopes = []
    for n0 in on:
        seg = audio[n0 + int(0.050 * sr):n0 + int(0.150 * sr)]
        if len(seg) < 1024:
            continue
        _, mag = _stft_mag(seg)
        f = np.fft.rfftfreq(4096, d=1.0 / sr)
        m = (f >= 200) & (f <= 16000)
        x = np.log2(f[m])
        y = 20 * np.log10(mag[m] + 1e-10)
        if np.all(np.isfinite(y)):
            slopes.append(float(np.polyfit(x, y, 1)[0]))
    return float(np.median(slopes)) if slopes else 0.0


def _stft_mag(seg, n_fft=4096):
    f, _, Zxx = scipy.signal.stft(seg, fs=SR, nperseg=n_fft,
                                  noverlap=n_fft - n_fft // 4)
    return f, np.mean(np.abs(Zxx), axis=1)


# ── phase linearity ──────────────────────────────────────────────────────────


def phase_linearity(audio, sr=SR):
    """Mean over frames of per-frame group-delay std across frequency (ms).
    Tone-only chains stay coherent (low); echo beds scatter it (high)."""
    _, _, Zxx = scipy.signal.stft(audio, fs=sr, nperseg=2048, noverlap=2048 - 512)
    phase = np.unwrap(np.angle(Zxx + 1e-12), axis=0)
    w = 2.0 * np.pi * np.fft.rfftfreq(2048, d=1.0 / sr)
    dw = w[1] - w[0]
    gd = -np.diff(phase, axis=0) / dw * 1000.0  # ms per bin per frame
    m = np.isfinite(gd)
    if m.sum() < 10:
        return 0.0
    per_frame = [gd[:, j][m[:, j]].std() for j in range(gd.shape[1])
                 if m[:, j].sum() > 10]
    return float(np.median(per_frame)) if per_frame else 0.0


# ── THD (the exciter's readout) ──────────────────────────────────────────────


def thd_db(audio, sr=SR, fmin=60.0, fmax=400.0):
    """Total harmonic distortion proxy: per voiced frame, power at 2f0..6f0
    over power at f0 (FFT-bin lookup), median in dB. The exciter (drive/mix)
    adds >8 kHz harmonics, so this eye should move ONLY for the exciter IR."""
    frame, hop = 4096, 2048
    vals = []
    for i in range(0, len(audio) - frame, hop):
        x = audio[i:i + frame].astype(np.float64)
        if np.sqrt(np.mean(x ** 2)) < 1e-4:
            continue
        x = x - x.mean()
        ac = _acorr_fft(x)
        lo, hi = int(sr / fmax), int(sr / fmin)
        seg = ac[lo:hi]
        if seg.max() <= 0 or seg.max() / (ac[0] + 1e-12) < 0.30:
            continue
        f0 = sr / (lo + int(np.argmax(seg)))
        spec = np.abs(np.fft.rfft(x * np.hanning(frame)))
        freqs = np.fft.rfftfreq(frame, d=1.0 / sr)
        p0 = spec[np.argmin(np.abs(freqs - f0))] ** 2 + 1e-12
        ph = sum(spec[np.argmin(np.abs(freqs - h * f0))] ** 2 for h in range(2, 7))
        vals.append(10 * np.log10(ph / p0 + 1e-12))
    return float(np.median(vals)) if len(vals) >= 5 else -60.0


# ── MFCC 26D (delta-only downstream; absolute is speaker-ID) ─────────────────


def mfcc_26(audio, sr=SR, n_mfcc=13):
    """Mean + std of 13 MFCCs over time. librosa, 48 kHz-native."""
    import librosa
    m = librosa.feature.mfcc(y=np.asarray(audio, dtype=np.float32), sr=sr,
                             n_mfcc=n_mfcc, n_fft=2048, hop_length=512)
    return np.concatenate([m.mean(axis=1), m.std(axis=1)]).astype(np.float32)


# ── audit-band: F0, formants, SNR, HNR (expect: voice, not chain — then cut) ──


def f0_stats(audio, sr=SR):
    """[mean, std, min, max, range, voiced_frac] of F0 via librosa piptrack.
    AUDIT ONLY: expected to track the speaker, not the IR."""
    import librosa
    _pt = librosa.piptrack(y=np.asarray(audio, dtype=np.float32),
                             sr=sr, fmin=60, fmax=400)
    f0, mag = _pt[0], _pt[1]  # 0.11 returns (f0, mag); older returned 3-tuple
    idx = mag.argmax(axis=0)
    track = np.array([f0[idx[t], t] if mag[idx[t], t] > np.median(mag) else 0.0
                      for t in range(f0.shape[1])])
    v = track[track > 0]
    if len(v) < 5:
        return np.zeros(6, dtype=np.float32)
    return np.array([v.mean(), v.std(), v.min(), v.max(), v.max() - v.min(),
                     len(v) / len(track)], dtype=np.float32)


def formants_f123(audio, sr=SR, order=12):
    """F1–F3 via librosa LPC + roots. AUDIT ONLY: vocal-tract = content."""
    import librosa
    frame = np.asarray(audio[:sr], dtype=np.float32)
    frame = frame - frame.mean()
    if np.sqrt(np.mean(frame ** 2)) < 1e-4:
        return np.zeros(3, dtype=np.float32)
    try:
        a = librosa.lpc(frame, order=order)
    except Exception:
        return np.zeros(3, dtype=np.float32)
    rts = np.roots(a)
    rts = rts[np.imag(rts) >= 0.01]
    angs = np.arctan2(np.imag(rts), np.real(rts))
    frqs = sorted(float(f) for f in angs * sr / (2 * np.pi) if f > 90)
    out = (frqs[:3] + [0.0] * 3)[:3]
    return np.array(out, dtype=np.float32)


def snr_hnr(audio, sr=SR):
    """[snr_db, hnr_db]. AUDIT ONLY: the chain adds no noise, so these should
    not move with the IR. If they do, something is wrong with the test."""
    frame, hop = 4096, 1024
    e_voice, e_rest, hnrs = [], [], []
    for i in range(0, len(audio) - frame, hop):
        x = audio[i:i + frame].astype(np.float64)
        e = np.mean(x ** 2) + 1e-12
        x = x - x.mean()
        ac = _acorr_fft(x)
        lo, hi = int(sr / 400.0), int(sr / 60.0)
        seg = ac[lo:hi]
        r = seg.max() / (ac[0] + 1e-12)
        if r > 0.5:
            e_voice.append(e)
            hnrs.append(10 * np.log10(r / max(1 - r, 1e-6)))
        else:
            e_rest.append(e)
    snr = (10 * np.log10(np.median(e_voice) / max(np.median(e_rest), 1e-12))
           if e_voice and e_rest else 40.0)
    hnr = float(np.median(hnrs)) if hnrs else 20.0
    return np.array([np.clip(snr, 0, 60), np.clip(hnr, 0, 40)], dtype=np.float32)



# ── eye_blocks: the candidate vector, named per block ────────────────────────
# Mirrors the local audit exactly (same functions, same forms), so the local
# keep/cut prediction transfers 1:1.

def _hf_ratio(a, fcut=8000.0):
    S = np.abs(np.fft.rfft(np.asarray(a, dtype=np.float64)))
    f = np.fft.rfftfreq(len(a), d=1.0 / SR)
    return float((S[f >= fcut] ** 2).sum() / ((S ** 2).sum() + 1e-12))


def _qcep_peak(a, lo_ms=0.5, hi_ms=64.0):
    S = np.abs(np.fft.rfft(np.asarray(a, dtype=np.float64), n=1 << 19)) + 1e-10
    ceps = np.fft.irfft(np.log(S)).real
    qms = np.arange(len(ceps)) / SR * 1000.0
    band = np.abs(ceps[(qms >= lo_ms) & (qms <= hi_ms)])
    return float(band.max() - np.median(band))


def _xcorr_lag_ms(a, b):
    from scipy.signal import fftconvolve as _fc
    n = 1
    while n < len(a) + len(b):
        n *= 2
    A = np.fft.rfft(np.asarray(a, dtype=np.float64) - a.mean(), n=n)
    B = np.fft.rfft(np.asarray(b, dtype=np.float64) - b.mean(), n=n)
    corr = np.fft.irfft(A * B.conj(), n=n)
    lag = int(np.argmax(corr[:len(a) + len(b)])) - (len(b) - 1)
    return float(lag / SR * 1000.0)


def eye_blocks(clip_in, clip_ref):
    """Named candidate eye blocks. Delta form where marked [d]; Tier-2 and
    audit-band are absolute (single-clip by nature or by audit design)."""
    m_in, m_rf = extract_metrics_528d(clip_in), extract_metrics_528d(clip_ref)
    e_in, e_rf = third_octave_envelope(clip_in), third_octave_envelope(clip_ref)
    c_in, c_rf = cepstral_vector(clip_in), cepstral_vector(clip_ref)
    g_in, g_rf = groupdelay_stats(clip_in), groupdelay_stats(clip_ref)
    f_in, f_rf = mfcc_26(clip_in), mfcc_26(clip_ref)
    d_in = decay_profiler(clip_in)
    d_rf = decay_profiler(clip_ref)
    t2_in = np.array([d_in[k] for k in ('rt60_s', 'edt_s', 'c50_db', 'drr_db')] +
                     [tail_slope(clip_in), phase_linearity(clip_in),
                      thd_db(clip_in)], dtype=np.float32)
    t2_rf = np.array([d_rf[k] for k in ('rt60_s', 'edt_s', 'c50_db', 'drr_db')] +
                     [tail_slope(clip_ref), phase_linearity(clip_ref),
                      thd_db(clip_ref)], dtype=np.float32)
    return {
        'ltas_d': m_rf[:512] - m_in[:512],
        'cent_d': m_rf[515:516] - m_in[515:516],
        'bw_d': m_rf[516:517] - m_in[516:517],
        'flat_d': m_rf[517:518] - m_in[517:518],
        'flux_d': m_rf[518:519] - m_in[518:519],
        'roll_d': m_rf[519:520] - m_in[519:520],
        'skew_d': m_rf[520:521] - m_in[520:521],
        'kurt_d': m_rf[521:522] - m_in[521:522],
        'slope_d': m_rf[522:523] - m_in[522:523],
        'bands_d': m_rf[523:528] - m_in[523:528],
        'zcr_d': m_rf[514:515] - m_in[514:515],
        'env_d': e_rf - e_in,
        'ceps_d': np.concatenate([c_rf - c_in, [np.linalg.norm(c_rf - c_in)]]),
        'gd_d': g_rf - g_in,
        'mfcc_d': f_rf - f_in,
        'hf_d': np.array([_hf_ratio(clip_ref) - _hf_ratio(clip_in)]),
        'thd_d': np.array([t2_rf[6] - t2_in[6]]),
        'qcep_d': np.array([_qcep_peak(clip_ref) - _qcep_peak(clip_in)]),
        'lag_ms': np.array([_xcorr_lag_ms(clip_in, clip_ref)]),
        't2_rt60': t2_rf[0:1], 't2_edt': t2_rf[1:2],
        't2_c50': t2_rf[2:3], 't2_drr': t2_rf[3:4],
        't2_tail': t2_rf[4:5], 't2_phlin': t2_rf[5:6],
        'f0': f0_stats(clip_ref),
        'formants': formants_f123(clip_ref),
        'snrhnr': snr_hnr(clip_ref),
        'mfcc_abs': f_rf,
    }


print("candidate eyes loaded (base 528D stack + Tier-2 + audit-band + "
      "hf/qcep/lag)")
_test = np.random.RandomState(0).randn(CLIP_SAMPLES).astype(np.float32) * 0.05
_tb = eye_blocks(_test, _test)
assert all(np.all(np.isfinite(np.atleast_1d(v))) for v in _tb.values()), \
    "an eye returns non-finite on noise input — fix the extractor, not the data"
print(f"  smoke: {len(_tb)} blocks on noise input, all finite "
      f"({sum(np.atleast_1d(v).size for v in _tb.values())} dims total)")
del _test, _tb

# ══════════════════════════════════════════════════════════════════════════════
# LEVEL-INVARIANCE PROBE — which eyes are secretly reporting LOUDNESS?
# ══════════════════════════════════════════════════════════════════════════════
# The delta a block reports is D(c, w) = eyes(conv(c, w)) - eyes(c). If the
# block is doing its job, D describes the CHAIN, so scaling the clip by any
# gain g must leave D unchanged: the IR is the only thing that changed.
#
# A block that violates this is measuring recording level, not the chain. That
# is not a hypothetical — on the first Kaggle run (20 voices, 100 wavs) gate 1
# read only 142/200 IR identities right, with min IR distance 6.56 against a
# clip-to-clip spread of 63.67: the eyes moved ~10x more between SPEAKERS than
# between IRs, because quiet and loud speakers differ more than ten IRs do.
# Locally this was invisible (12 wavs, 4 voices, similar levels) — which is
# exactly why the probe exists: it measures a property of the EYE, so 4 clips
# settle it, while gate 1's verdict needs the whole corpus.
#
# It found two distinct causes, both now fixed in the extractors above:
#   flux  was genuinely level-dependent (linear magnitude — scales exactly
#         with gain), and is now relative to each frame's RMS: 1.88 -> 0.00
#   ltas / flatness / rolloff / envelope were algebraically scale-free but
#         carried ABSOLUTE epsilon floors (+1e-10), which only bind on quiet
#         clips. Made the floors relative: 0.36/0.87/0.03/0.43 -> all 0.00
# The probe stays as a guard: if an extractor regresses, this catches it here
# instead of 500s into a Kaggle run.
#
# mfcc_abs is expected to fail (MFCC[0] is raw energy). Gate 1 excludes it and
# gate 2 cuts it as a voice clue, so it is left alone rather than "fixed".
LEVEL_PROBE_GAIN = 0.25
LEVEL_MAX_CHANGE = 0.05      # median relative change allowed
LEVEL_PROBE_CLIPS = 4        # this is a property of the EYE, not of the clip


def level_probe(clips, gain=LEVEL_PROBE_GAIN):
    """Median relative change in each block's delta when the clip is scaled.

    LEVEL_PROBE_IR_ORDER optionally limits WHICH IRs are probed. The probe
    costs one extraction per (clip, IR), so the staged rung (which reaches 125
    IRs) probes a fixed subset — the eyes are frozen after stage 1 anyway, and
    the property under test belongs to the extractor, not to any one IR.
    """
    use = list(clips)[:LEVEL_PROBE_CLIPS]
    probe_irs = globals().get('LEVEL_PROBE_IR_ORDER', None) or IR_ORDER
    acc = {}
    for _clip in use:
        # clips are (voice, audio) here; the staged rung carries
        # (voice, audio, take_idx, lattice). Take element 1 either way.
        c = _clip[1]
        for n in probe_irs:
            w = IR_WAVES[n]
            dry = eye_blocks(c, c)
            ref = convolve_clip(c, w)
            base = eye_blocks(c, ref)
            cg = c * gain
            e = eye_blocks(cg, convolve_clip(cg, w))
            for b in base:
                b0 = np.atleast_1d(base[b]) - np.atleast_1d(dry[b])
                b1 = np.atleast_1d(e[b]) - np.atleast_1d(dry[b])
                den = float(np.abs(b0).mean()) + 1e-12
                acc.setdefault(b, []).append(
                    float(np.abs(b1 - b0).mean()) / den)
    return {b: float(np.median(v)) for b, v in acc.items()}


if RUN_GATE1 or RUN_GATE2:
    print(f"\n{'='*68}\nLEVEL-INVARIANCE PROBE "
          f"(gain x{LEVEL_PROBE_GAIN}, {LEVEL_PROBE_CLIPS} clips)\n{'='*68}")
    LEVEL_CHANGE = level_probe(TRAIN_CLIPS)
    LEVEL_SAFE = sorted(b for b, ch in LEVEL_CHANGE.items()
                        if ch <= LEVEL_MAX_CHANGE)
    _bad = sorted(((ch, b) for b, ch in LEVEL_CHANGE.items()
                   if ch > LEVEL_MAX_CHANGE), reverse=True)
    for ch, b in _bad:
        print(f"  {b:<12} {ch:8.4f}   CUT — reports level, not the chain")
    print(f"  level-safe: {len(LEVEL_SAFE)}/{len(LEVEL_CHANGE)} blocks")
    print(f"  kept: {', '.join(LEVEL_SAFE)}")
    if not _bad:
        print("  (every block survived — the eyes are already level-invariant)")
else:
    LEVEL_SAFE, LEVEL_CHANGE = None, None
    print("level probe skipped (both gates off)")
