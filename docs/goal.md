# Faurge: The Generative Acoustic Reality Engine

> **Development is currently for Linux OS only. Windows and MacOS versions coming soon.**

## Current scope: Live and Workbench

Current UI contract: `docs/prompts/ui-build-prompt-core.md` (the index for the split Core files under `docs/prompts/core/`), `docs/prompts/requirements-index.md`, `docs/prompts/ui-build-prompt-live.md`, `docs/prompts/ui-build-prompt-workbench.md`, `docs/prompts/ui-build-prompt-modules-jobs.md`, and FAURGE UI Build Prompt v7. Faurge has two workflows in one app. **Live** remains real-time microphone processing matched to a chosen reference, with latency target under 20 ms; actual latency is measured. **Workbench**, whose user-facing name is `WORKBENCH_MODE_NAME`, currently `Workbench` `[ASSUMPTION]`, adds optional non-destructive file work and pseudo-DAW seams and sophisticated DSP and 3D audio and third-party models and stem separation and mixing and rendering and orchestration when optional modules declare support. Workbench has no 20 ms limit.

Fresh install ships only Live real-time DSPs and models guaranteed light; Workbench and file models aren't bundled. User can install optional verified modules and models. No cloud; no telemetry; no output standardization; no automatic app/module updates.

**Owner network clarification.** After app download real-time needs no network. Workbench needs network only to download explicitly chosen models and tools and modules and agents and components and packages and runtimes and libraries and model and weight and data and assets and accelerator and accelerator-driver and accelerator-runtime and renderer and Fabian and service and engine and plugin and shared-library and OS-component and version and schema and source and repo and artifact and mirror and catalog and checksum and signature and license and attribution and provenance and permission and sandbox and trust and verification and disk and cache and checkpoint and temp and output and renderer and resource and protocol and compatibility and migration and recovery and source and target and format and container and sample-rate and bit-depth and channels and output-directory and model-directory and module-directory and tool-directory and package and package-version and release and host and scratch and recommended and required and optional and missing and rendering and destination `[ASSUMPTION]`, when requirements aren't already available and explicitly permitted and verified and licensed and compatible and safe; missing downloadable requirements are downloaded and installed along with model and tool and module. No network for Fabian, renderer, real-time audio, rendering and inference and conversion and export and output and cloud and training. Separate explicitly user-approved update checks and update and remote source and license retrieval and catalog use remain optional v7, not minimum and not automatic. Offline jobs can't cause Live dropout; Live always wins.

Where older historical notes below say Faurge has only Live, Genesis/Ursula/Fabian details, no network, no GPU, one bake, or WAV-only references, current v7 scope and repository contract wins only where it explicitly reconciles those statements; unrelated internal details remain historical and aren't evidence of new Workbench backend capabilities.

## Overview
Faurge is a high-performance, agentic AI suite designed to transform raw audio signals into idealized acoustic states. Built on a "Split-Brain" architecture, Faurge bridges the gap between complex neural reasoning and low-latency digital signal processing (DSP). It functions as a software-defined vocal tract and acoustic environment, capable of correcting hardware deficiencies, neutralizing room acoustics, and synthesizing professional-grade audio textures.

---

## Deployment and Execution: The "Bake and Sleep" Model
Faurge operates natively on Linux (via PipeWire) as a highly efficient, resource-aware system utility. It is designed with a strict "Zero-Idle Overhead" philosophy to accommodate high-demand applications like gaming and 3D rendering. **The AI agents never process live audio.**

1. **Initialization**: Faurge hooks into the system audio server, establishing a virtual patch bay between physical hardware and software applications using standard, headless C++ DSP plugins.
2. **The Shadow Space (Asynchronous Capture)**: When triggered, Faurge captures a brief, 5-second buffer of the live audio into a non-audible parallel environment and wakes the AI agents.
3. **The Bake**: The agents analyze the buffer, calculate the optimal DSP parameters, and compile static Impulse Responses (IRs). They "bake" these solutions into the active PipeWire plugins, and immediately terminate to free all resources.
4. **Execution**: The dumb, lightweight C++ plugins apply the baked acoustic transformation to the live audio stream in real-time with `<1%` CPU footprint.

---

## Architecture: The Tensor Network
Faurge Abandons semantic communication between agents in favor of high-dimensional latent space embeddings and concrete acoustic physics. The system is a deterministic orchestrator (Fabian: no network, no training, fixed rules) directing two specialist agents (Ursula and Genesis) in a unified mathematical pipeline:

* **Fabian (The Orchestrator)**: A conventional Python orchestrator (`core/bake_orchestrator.py`) that manages the audio-to-audio matching pipeline. No network, no training: fixed rules on metrics. Fabian extracts the 529D physical snapshot plus the 10D RMS envelope from input and reference audio, routes signals through specialist C++ plugins, drives gain/compression/limiting/transients himself, coordinates the one-shot AI agents (Ursula & Genesis), and runs the reflection loop until metric distance converges (CLAP similarity joins with Genesis).
* **Genesis (The DDSP Engine, pipeline MVP)** [Trained lit2 slice offline 2026-10-23]: A Differentiable DSP (DDSP) model that owns the entire linear chain - microphone magnitude response, phase/character, and room acoustics - in one synthesized mono IR. An IR is a fancy EQ with phase, so the bulk of the input→reference gap closes here. The trained genesis is lit2 (`docs/lit2_staged.md`): a one-shot inverter of pair eye features (physical LTAS/envelope/ceps/lag blocks on clip AND aim, no CLAP) returning 19 knobs that the fixed synth box compiles into one mono IR. She runs FIRST. Shipped offline in `agents/genesis.py` and `core/bake_orchestrator.py` and `scripts/faurge_bake.py` (weights: `models/genesis/lit2-s4/`); known zone - (clip, own processed twin) in domain, cross-clip references out of domain (−6…−17% LSD; future cross-clip training rung).
* **Ursula (The Residual EQ Agent)**: A supervised feed-forward network that closes the residual tonal gap left after Genesis's IR - Genesis's errors plus whatever nonlinear is left. Ursula reads one 528D physical snapshot per clip (RMS cut: volume is not matched) and outputs fixed-band EQ gains on the 128-band grid (log-spaced 100 Hz–12 kHz). Residual EQ is her whole jurisdiction: no compression, no gain, no dynamics, no clean-up of what Genesis already fixed. [Paused 2026-09-28 pending Genesis: literacy done (0.069 dB / 61.80%), bilingual blocked on dots/bells interference; resumes as the residual model on residual-scale damage.] Full training story in `docs/ursula_training_plan.md`, system snapshot in `docs/grid_system.md`.

---

## Training Data and Methodology
Faurge’s intelligence is derived from a multi-modal, synthetic training strategy:

* **Ursula's supervised grid training** [Paused 2026-09-28, resumes as residual model]: Ursula learns EQ correction as direct regression on synthetic data: DAPS pristine vocals degraded with known EQ damage, exact/analytic labels on the fixed grid, same input ruler throughout. Completed: 31-band walk-up through bilingual (0.289 dB / 71.24%); 128-band literacy (0.069 dB / 61.80%, RMS cut to 528D); 128-band bilingual blocked (dots/bells interference - bells at ceiling, dots crater however learned). On resume the curriculum re-scales to residual damage (small bells plus Genesis-error shapes) on Genesis-processed audio.
* **Genesis's DDSP Pairing**: Genesis learns to translate the orchestrator's feature triple (CLAP pair and Tier-2 and chain-delta features) into physical acoustic space, outputting DDSP parameters for one mono IR covering the FULL linear chain (mic magnitude and phase and room). MVP slice first: mic modeling (short IRs ≤2048 samples, synthetic MicIRP×DAPS pairs, unlimited data); room transfer later. Loss on the proposed audio vs ideal: CLAP cosine plus Multi-Scale Spectral Loss (phase-aware - the 528D ruler is phase-blind and cannot judge an IR).
* **Orchestrator Logic**: Fabian is implemented as a conventional Python orchestrator that scores similarity on physical metric distance and routes specialists on hardcoded thresholds. No training required. (CLAP similarity joins the score with Genesis.)

---

## Primary Use Cases

### 1. Asynchronous Gaming Audio Optimization
Faurge isolates and records specific application audio (e.g., footstep frequencies) during heavy loads. Once the bake finishes and the agents terminate, Faurge applies the custom DSP profile to the active game state without sacrificing frame rates.

### 2. Acoustic Seeding and Comfort Noise Generation
For hardware that records heavily gated or "dead" audio, Genesis mathematically synthesizes an "Acoustic Bed" (e.g., warm studio air, subtle room tone) beneath the vocal track. This eliminates listener fatigue and mimics the environmental texture of high-end condenser microphones.

### 3. Professional Broadcast from Uncontrolled Environments
Faurge mathematically "deletes" the sound of a resonant bedroom, replacing the acoustics with a synthesized "Workbench" environment in real-time.

### 4. Hardware Compensation and Vocal Reshaping
The system analyzes the frequency response of budget microphones and generates a custom inverse-filter. Utilizing DDSP harmonic reconstruction, Faurge naturally drops inharmonic distortion and rebuilds the vocal tract with silky precision.
