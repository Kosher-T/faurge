# Faurge DSP Plugins & Control Specification

**Scope:** This document details bundled Live DSP plugins, who drives each one,
and physical audio metrics. Faurge v7 also permits optional Workbench and module
tools and real-time modules when declared; they don't inherit this Live-only
roster and jurisdiction. Current v7 core and addenda and Fabian internals apply.
Live architecture can't be rewritten just because Workbench modules exist.
No output standardization. Offline work can't cause Live dropout.

Within this Live document, **Ursula does EQ, Fabian does levels, Genesis does
rooms** is historical shorthand and repo-specific routing; current v7 says
Genesis outputs one mono impulse response covering full linear chain and Ursula
remains paused and additional enabled tools require manifests. No network touches
another's knobs in bundled Live; optional modules need explicit trust +
permission and resource and capability and user/Fabian authority.

## Part 1: Who drives what

| Driver | How | Jurisdiction | Output size |
|---|---|---|---|
| **Ursula** (net) | Learned | 31-band EQ, including surgical sibilance cuts | 31 gains now, +31 Q later (62D) |
| **Fabian** (cold logic) | Fixed rules on metrics | Gain, compressor, limiter, transient shaper | ~10 driven knobs, rest defaulted |
| **Genesis** (net, planned) | Learned | Room IR and harmonic synthesis for dead HF | IR (training not started) |
| **Triage** (pre-AI) | Thresholds | Declipper, denoiser, emergency exciter | Flags, not knobs |

```mermaid
graph LR
    Input[Audio Input] --> Triage[Triage: Declip/Denoise/Excite]
    Triage --> EQ[EQ incl. esser cuts - Ursula]
    EQ --> Comp[Compressor - Fabian]
    Comp --> Limit[Limiter - Fabian]
    Limit --> Trans[Transient - Fabian]
    Trans --> Gain[Gain - Fabian]
    Gain --> Gen[IR and Saturation - Genesis, planned]
    Gen --> Output[Audio Output]
```

## Part 2: EQ plugin (Ursula's actuator)

* **Location**: `dsp/eq/` / `plugins_port/eq/`
* **Stereo Routing**: **Independent Channel Treatment (Asymmetric)**. The
  mono-trained net runs once per channel; corrections land per channel.
* **Function**: Shape the vocal spectrum: remove resonances, restore
  presence, compensate mic roll-off. Sibilance cuts are EQ cuts, not a
  separate processor: narrow notches in 4–10 kHz whose centers come from the
  ZCR and LTAS sibilance peak. Any dynamic gating of those cuts (threshold,
  ratio, attack, release on envelope) is parked under Fabian until static
  cuts prove insufficient.
* **Architecture**: A cascade of 31 biquad filters, peak type, Q fixed
  at 1.0.
* **Bands (locked):** 31 centers, log-spaced 100 Hz–12 kHz (0.23 oct
  spacing). Vocal range stays prioritized; this grid persists as the spec.
  The net outputs one gain per band (±24 dB range). Per-band Q arrives as a
  second 31 outputs when Q starts varying in training data.
* **Render**: The bake draws the smooth curve through the 31 gains (PCHIP:
  through every dot, no overshoot) and realizes it as FIR filtering; where
  the product needs biquads, the curve is fit to this cascade instead. Full
  treatment in `docs/grid_system.md`.
* **Parked**: other filter types (shelves, notch, high/lowpass),
  `stereo_skew` (default 0; dual mono already corrects per channel),
  `dynamic_depth` (default 0; no evidence bands need envelope following).

## Part 3: Fabian's plugins (cold logic, no training)

All rules below read metrics and set knobs directly. No gradients involved.

### 1. Gain
* **Location**: `dsp/gain/` / `plugins_port/gain/`
* **Routing**: Dual mono. `gain_db` per channel = reference LUFS minus
  channel LUFS. `stereo_balance` stays 0.

### 2. Dynamic Range Compressor (14 knobs, 4 driven)
* **Location**: `dsp/compressor/` / `plugins_port/compressor/`
* **Routing**: Mono-downmix inference, stereo-linked application (keeps the
  vocal center from drifting).
* **Architecture**: Attack/release RC smoothing with sidechain filtering,
  knee smoothing, lookahead.
* **Driven knobs:**
  * `threshold` (−60 to 0 dB): LUFS calibrates absolute level, Crest reads
    peaks against average.
  * `ratio` (1:1 to 20:1): Crest delta, degraded vs reference.
  * `attack` (0.1 to 100 ms): Crest and ZCR; transient-heavy signals get
    faster attacks.
  * `release` (10 to 1000 ms): Crest and LUFS.
* The other 10 knobs (knee, lookahead, hold, wet/dry, stereo link, sidechain
  filters, saturate drive, output trim, detector type) stay defaulted until
  a run proves otherwise. `stereo_link` stays fully linked by design.

### 3. Peak Limiter (level safety, Fabian)
* **Location**: `dsp/limiter/` / `plugins_port/limiter/`
* **Routing**: Stereo-linked, same reasoning as the compressor.
* **Architecture**: Lookahead peak predictor, brickwall ceiling,
  anti-aliased oversampling.
* **Driven knobs:** `ceiling` (−12 to 0 dBFS, from reference LUFS and current
  Crest), `release` (1 to 500 ms, from Crest). Rest defaulted.

### 4. Transient Shaper (algorithmic, Fabian)
* **Location**: `dsp/transient/` / `plugins_port/transient/`
* **Routing**: Symmetric application (transient balance must not wander).
* **Architecture**: Transient/sustain splitter via differential envelope
  detection. This one is explicitly nobody's network: rule-driven from
  Crest and Flux.
* **Driven knobs:** `attack_gain` (±24 dB: flat inputs get punch back),
  `sustain_gain` (±24 dB: negative shortens room mud),
  `sensitivity` (−30 to 0 dB: transient detection floor).
  Timing knobs defaulted.

## Part 4: Genesis plugins (planned, training not started)

### 1. Harmonic Saturator (best-effort by nature)
* **Location**: `dsp/saturator/` / `plugins_port/saturator/`
* **Routing**: Stereo-linked (symmetric drive and type per channel).
* **Architecture**: 2× oversampled wave-shaper with pre/post wet-path
  filtering. Knobs: `drive` (0–24 dB), `mix`, `type` (Tube/Tape/Diode/
  Asymmetric), pre `hpf`, post `lpf`, oversampling, `output_trim`.
* **Caveat, stated plainly**: nonlinear damage cannot be inverted perfectly.
  No network recovers harmonics that clipping destroyed; Genesis synthesizes
  plausible replacements (the exciter role for depleted high end) and the
  result is judged by ear-equivalent metrics, not sample accuracy.

### 2. Room IR
Single mono impulse response, convolved identically into L and R. Full flow
in `docs/agents_flow.md` Phase 4.

## Part 5: Ursula's input (529D, degraded-only)

Ursula never sees waveforms. She reads one 529D physical snapshot per clip:

```
                  ┌─────────────────────────────────────────────────┐
                  │              529D Metric Vector                 │
                  └──────┬──────────────────────┬─────────┬─────────┘
                         │                      │         │
              ┌──────────▼──────────┐   ┌───────▼───────┐ │ ┌─────▼─────┐
              │   LTAS 512D         │   │ LUFS / Crest  │ │ │ Tier-1 8D │
              │   log-spaced        │   │ / ZCR (3D)    │ │ │ and ratios  │
              │   ~5Hz@100Hz        │   │               │ │ │ 5D and RMS  │
              │   ~200Hz@10kHz      │   │               │ │ │           │
              └─────────────────────┘   └───────────────┘ │ └───────────┘
```

Per-dim min-max from the clean corpus (`normalizer.json` travels with the
model); Hz-scale dims get `log1p` first. Training runs same-clip
degraded-only; the reference half of the pair layout joins with cross-clip
training. The wider Tier-0 vocabulary (F0, formants, MFCC) feeds Genesis,
never Ursula.

## Part 6: Metric deep dives

### 1. LTAS (Long-Term Average Spectrum): 512 Dimensions
Spectral footprint averaged over the 5 s window.

* **Calculation Method**:
  1. Hann window, STFT (4096 FFT → 11.72 Hz/bin).
  2. Power spectrum $P(f) = |X(f)|^2$.
  3. **512 log-spaced bands, 100 Hz–12 kHz** (~5 Hz at 100 Hz, ~200 Hz at
     10 kHz; the old 64-band Bark layout is retired).
  4. Per-band energy to dB, time-averaged:
     $$LTAS_i = 10 \log_{10} \left( \frac{1}{T} \sum_{t=1}^T E_{i}(t) \right)$$
* **Who uses it**: Ursula reads EQ correction and sibilance-notch centers
  off it (a peak at 500 Hz missing from the target means a cut at 500 Hz).
  Fabian reads sidechain hints off it (low-end bloat raises the compressor
  high-pass so it stops pumping on rumble).

### 2. LUFS (Integrated Loudness): 1 Dimension
ITU-R BS.1770-4: K-weighting, gated mean-square integration (−70 LKFS
absolute, −10 dB relative gates).

* **Who uses it**: Fabian, exclusively. ΔLUFS sets `gain_db` and calibrates
  every threshold knob (compressor, limiter) to speech level instead of peak
  level. Ursula never sees a loudness job.

### 3. Crest Factor and ZCR: 1 Dimension each
* **Crest** $= 20 \log_{10}(x_{peak} / x_{RMS})$: above ~18 dB means spiky
  transients; below ~8 dB means squashed or clipped.
* **ZCR**: sign-change rate; high means sibilance, fricatives, or noise.
* **Who uses them**: Fabian drives compressor, limiter, and transient
  shaper off Crest (with Flux for transients); Ursula takes only the
  sibilance-notch center (ZCR and LTAS peak, 4–10 kHz).

## Part 7: Metric-to-plugin mapping

| Signal | Owner | Plugin → knobs | Rule |
| :--- | :--- | :--- | :--- |
| LTAS shape vs target | Ursula | EQ → 31 band gains | Direct spectral correction on the grid |
| LTAS sibilance peak 4–10 kHz and ZCR | Ursula | EQ → narrow notch | Surgical cut at the measured peak |
| LTAS low-end bloat <150 Hz | Fabian | Comp → sidechain_hp | Starve the detector of rumble |
| ΔLUFS | Fabian | Gain → gain_db | Linear loudness match, per channel |
| Crest delta | Fabian | Comp → threshold, ratio; Limiter → ceiling | Peaky inputs get depth and a lower ceiling |
| Crest and ZCR | Fabian | Comp → attack; Transient → attack_gain, sensitivity | Transients get speed and punch back |
| Crest and LUFS | Fabian | Comp → release | Recovery follows density |
| Spectral Flux | Fabian | Transient → sustain/attack balance | Sustained mud gets shortened, attacks kept |
| Dead HF (>8 kHz absent) | Genesis | Saturator → drive, mix, type | Synthesize harmonics; best-effort (see caveat) |
| Noise floor / SNR | Triage | Denoiser routing | Below threshold, clean before anything else |
| Peak saturation | Triage | Declipper | Before anything else |
