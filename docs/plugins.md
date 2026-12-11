# The Plugins: Real-Time Muscle & Triage

**Scope note:** This document covers bundled Live real-time plugins. Faurge v7 also has optional Workbench and offline and real-time modules, but those aren't added to this Live roster and aren't implied to ship. See `docs/prompts/ui-build-prompt-modules-jobs.md`. Workbench and module work can't reduce Live resource safety and audio continuity. Current v7 scope takes precedence over conflicting historical detail.

## Overview
The Plugins are a suite of hyper-optimized, low-latency audio utilities that run continuously on the live Linux PipeWire stream. Unlike the agent dyad (Ursula and Genesis, directed by Fabian, a deterministic orchestrator and not an agent), the Plugins are not asynchronous "wake-and-bake" agents. They are the frontline infantry, adhering strictly to a <1% CPU footprint and sub-10ms latency budget.

Their sole objective is to handle the non-linear "impossible" tasks: repairing mathematically ruined audio signals before they reach the dyad.

## The Execution Lifecycle
The Plugins are divided into two distinct actuation phases managed by Fabian:

**Phase 1: Blind Triage (Declipper & Denoiser)**
These models are completely blind to user intent and reference audio.
1. **Analyze:** Fabian continuously scans the incoming raw audio buffer.
2. **Trigger:** If Fabian detects absolute physical destruction (0 dBFS peaks or SNR < 15 dB), he flips the execution flags.
3. **Execute:** The active Plugins scrub the buffer, resulting in a **Cleaned Audio** stream.

**Phase 2: Delta-Driven Actuation (The Spectral Exciter)**
Unlike the denoiser, bandwidth extension requires a target.
1. **Compare:** Fabian compares the 512-band LTAS of the Cleaned Audio against the Reference Audio.
2. **Trigger:** If the math proves the raw microphone is missing critical frequency extremes (e.g., >8 kHz harmonics or <200 Hz fundamentals) that exist in the reference clip, Fabian toggles the C++ Spectral Exciter plugin to synthesize them before handing the signal to Ursula.

## The Active Roster

No generative AI model is added to the bundled Live tier. The bundled roster uses lightweight ML and pure C++ DSP; separately installed optional real-time modules aren't part of this guarantee. If an optional real-time module is enabled, its manifest must declare capability and resource needs and permissions and compatibility and cancellation and safety; resource policy reserves Live capacity and can reject and pause and throttle it; measured latency can't replace protecting Live. No model hardware and capability is invented.

### 1. The Denoiser & Dereverberator
* **Architecture:** `DeepFilterNet 3` (Neural, C++/Rust).
* **Stereo Processing:** **Independent Channel Treatment (Asymmetric)**. Left and Right channels are processed independently, as local background noises (sirens, fan whine) and room reflections are highly asymmetrical.
* **Jurisdiction:** Stripping non-stationary background interference (HVAC hum, street sirens, background babble) and suppressing late acoustic room reflections.
* **The Math:** Operates in the STFT domain using a highly optimized, low-complexity neural network designed specifically for real-time voice processing. Because version 3 natively handles both noise and reverb, it runs as a single unified process.

### 2. The Declipper (Waveform Reconstruction)
* **Architecture:** `Algorithmic Cubic/Spline Interpolation` (Standard C++ DSP).
* **Stereo Processing:** **Independent Channel Treatment (Asymmetric)**. Waveform clipping is a localized phenomenon. Fabian runs declipping independently per channel to reconstruct only the clipped peaks of the affected side.
* **Jurisdiction:** Reconstructing chopped waveforms when a user overloads their microphone.
* **The Math:** If a signal flatlines at 0 dBFS, the audio suffers from severe inharmonic distortion. Neural inpainting is too slow for real-time constraints. This Plugin uses standard polynomial interpolation to analyze the slope of the waveform immediately preceding the clip and deterministically redraws the missing peak.

### 3. The Spectral Exciter (Dual-Band)
* **Architecture:** `DSP Harmonic & Subharmonic Synthesis` (Standard C++ LV2 Plugin).
* **Stereo Processing:** **Independent Channel Treatment (Asymmetric)**. Applied independently per channel to correct asymmetric frequency loss (e.g., from off-axis capsules) and synthesize channel-appropriate harmonics. Threshold-triggered DSP, not inference: nothing learns here.
* **Jurisdiction:** Dual-band bandwidth extension. Used when a transmission medium truncates frequencies at either extreme (e.g., removing everything above 8kHz or below 200Hz). This is emergency triage before EQ, not reconstruction: full harmonic rebuilding for dead highs belongs to Genesis (stereo-linked saturator, planned).
* **The Math:** Operates strictly in a single pass to preserve the <10ms latency budget.
  * **High-End:** Generates upper-order harmonics via non-linear saturation.
  * **Low-End:** Tracks the lowest available fundamental and simultaneously calculates mathematically perfect sub-octaves to populate the 80–120 Hz broadcast range.
  * **Summation:** These generated extremes are summed in parallel back into the dry signal. This gives Ursula physical frequency content to EQ without destroying the original signal phase.

## Out-of-Bounds (What the Plugins CANNOT Do)
The Plugins are janitors, not audio engineers. They only clean; they do not balance or simulate. They **do not** handle:
* Dynamic frequency balancing or EQ (Routed to Ursula).
* Target loudness normalization (Routed to Fabian: per-channel ΔLUFS cold logic).
* Compressor, limiter, or transient shaping (Routed to Fabian: cold rules on Crest/Flux/envelope).
* Acoustic room synthesis or harmonic reconstruction (Routed to Genesis).

Ownership map: `docs/dsp.md` Part 1. Pipeline order: `docs/agents_flow.md` Phase 2.