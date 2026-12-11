# Faurge Development Roadmap: The Four Phases

> **Development is currently for Linux OS only. Windows and MacOS versions coming soon.**

**Current scope update:** Faurge v7 UI contract adds Workbench and optional modules and resource-governed jobs; current prompts in `docs/prompts/` and proposed decisions in `docs/decisions/` take precedence over conflicting historical detail. **Live first.** Fresh install ships Live only; Workbench and models are optional. Offline jobs can't cause Live dropout. No auto-update and no telemetry and no output standardization. Format and memory and no-network and trust and session and job and latency conflicts are reconciled in Faurge UI Build Prompt v7; old repo checklist items below are historical unless current v7 explicitly preserves them.

This document outlines the historical chronological execution plan for building Faurge. Original repo goals mention strict 4GB VRAM constraints and Live-only phasing; current v7 makes hardware and resource limits module-reported and Live-reserved rather than assuming every optional model fits. We build physical plumbing and testing and observability before enabling model work; Workbench and modules don't block Live.

---

## Phase 1: The Shell (Infrastructure & Plumbing)

Before any AI wakes up, the system must establish bulletproof routing, hardware monitoring, and guaranteed dry-bypass fallbacks.

### Core Architecture & Config
- ~~**`requirements.txt` & `requirements-dev.txt`**: Strict separation of runtime dependencies and development tools.~~
- ~~**`core/settings.py` & `core/defaults.py`**: Global configuration loaded via env vars, enforcing absolute limits (e.g., `VRAM_LIMIT_GB=3.6`, `MAX_LATENCY_MS=20`).~~
- ~~**`core/schemas/settings_schema_v1.json`**: JSON Schema to validate settings, paired with `.env.example` for secure deployment.~~
- ~~**`core/logging.py`**: Structured, rotating logs for metrics and system states.~~

### Hardware & Audio Routing
- ~~**`core/watchdog.py` & `systemd/faurge-watchdog.service`**: The VRAM monitoring daemon running as a persistent, auto-restarting systemd service. Gracefully degrades on GPU-less systems.~~
- ~~**`core/hardware_detect.py`**: Probes for NVIDIA/AMD GPUs at startup. If none are found, forces Faurge into **CPU-only mode**, disabling VRAM monitoring and switching all tensor inference to CPU/OpenVINO.~~
- ~~**`core/shadow_capture.py`**: The asynchronous 5-second buffer recorder. Captures live audio into the Shadow Space for downstream agent analysis.~~
- ~~**`scripts/setup_pipewire.sh` & `scripts/reset_pipewire.sh`**: Establishes (and safely tears down) the virtual patch bay, hardwiring the live dry-bypass path.~~
- ~~**`scripts/setup_realtime_kernel.sh`**: Helper to configure low-latency kernels, `rtprio`, and PipeWire realtime permissions.~~

### Validation Gates & Health
- ~~**`scripts/validate_environment.py`**: Hard fails on missing dependencies, unsupported GPU drivers, or inadequate disk space.~~
- ~~**`scripts/pipewire_compat_check.py`**: Checks installed PipeWire/JACK versions against a known-stable compatibility matrix.~~
- ~~**`tests/test_pipewire_routing.py`**: Sends a known tone through the dry bypass to mathematically verify hardware-level passthrough.~~
- ~~**`core/health_endpoints.py`**: Exposes HTTP endpoints (`/health`, `/ready`, `/metrics`) to verify watchdog and audio server status.~~

---

## Phase 2: The Workbench (Data, Environment Prep & VRAM Accounting)

This phase enforces a strict VRAM budget audit before any model weights are written, and establishes the immutable synthetic datasets for training the state-aware networks.

### Memory & Budget Enforcement
- ~~**`core/vram_policy.py` & `scripts/vram_budget.py`**: Loads models, runs a short inference loop to profile memory fragmentation, and halts the build if peak VRAM exceeds the safety margin (≥ 3.9GB). In CPU-only mode, the VRAM audit is skipped and RAM budget limits are enforced instead.~~
- ~~**`core/memory_tracker.py`**: Detailed peak/per-layer memory profiling to debug budget overruns. Supports both VRAM (pynvml) and system RAM tracking.~~
- ~~**`tests/test_vram_budget.py`**: Validates the budget logic using mock models, including the CPU-only fallback path.~~

### Plugin C++ Plugins (The Fast Path)
These are high-performance, low-latency utilities that handle physical reconstruction and triage before the AI agents are triggered.
- ~~**`plugins/declipper/`**: Algorithmic Cubic/Spline interpolation for waveform reconstruction. Already integrated with Phase 1 dry-bypass logic.~~
- ~~**`plugins/denoiser/`**: Integration of `DeepFilterNet 3` (C++/Rust) for real-time background noise and reverb suppression.~~
- ~~**`plugins/exciter/`**: Dual-band DSP harmonic synthesis for bandwidth extension (High-end saturation and Low-end sub-octave tracking).~~

### Cloud Dataset Preparation & Portable Plugins (Kaggle)
Instead of local generation, the synthetic training data is created in the cloud. We utilize "Portable" versions of the Plugins to ensure parity between training and inference environments.
- ~~**Portable Plugins**: Extracting core C++ DSP logic from `plugins/` into standalone snippets for execution inside Kaggle notebook cells.~~
- **Headless Degradation**: Using headless C++ plugins on Kaggle to "destroy" pristine audio with randomized effects (heavy compression, phase shifting, noise) to create realistic "Before" states.
- **Target Preparation**: Running high-quality source datasets (VCTK/LJSpeech) through **Resemble-Enhance** to establish the "Idealized" target audio for Ursula.

### Cloud Model Acquisition & Freezing (Kaggle Environment)
- **`kaggle/03_freeze_and_export_backbones.ipynb`**: Downloads the massive CLAP text/audio encoders to Kaggle. Strips out unnecessary training layers, freezes the weights, and packages them into a compressed `.tar.gz` archive for low-bandwidth local downloading.

### Local Artifact Ingestion
- **`scripts/ingest_cloud_artifacts.py`**: A local script designed to cleanly unpack the frozen models downloaded from Kaggle into the local `models/` directory, verifying their SHA256 hashes before allowing Phase 3 to run.

### Architecture Decision: Ursula Cluster Conditioning
- **`core/cluster_assigner.py`**: New module for nearest-centroid cluster assignment. Assigns a (K+1)-D one-hot (K=8 clusters and 1 unknown) to any 67D metrics vector.
- **Ursula input dimension**: 134D → 143D (added 9D cluster one-hot). The extra channel lets the policy learn cluster-specific restoration strategies (e.g., bass voices vs. soprano voices need different EQ curves).
- **Unknown cluster fallback**: If a source audio's metrics are too far from all centroids (>threshold), the unknown bit is set. During training, 10% of batches are masked to unknown, teaching a conservative fallback.
- **Phase 1 (clustering)**: Now also exports `cluster_centroids.json` (mean 67D profile per cluster and 95th percentile within-cluster threshold) for inference-time assignment.
- **Kaggle notebooks**: Phases 3–6 updated to pass cluster labels through the pipeline.

---

## Phase 3: The Cognitive Layer (Sequential Cloud Training)

We build and train the AI agents in the cloud using a strictly sequential dependency model. The goal is to teach the models to minimize the distance between input audio and reference targets.

### Agent Blueprints (Local & Cloud Shared)
- **`config/hyperparameters.yaml`**: The single source of truth for learning rates and network dimensions.
- **`agents/ursula.py`, `agents/genesis.py`**: The core AI logic. These files are pushed to Kaggle for training and execute locally during inference as strict one-shot feed-forward networks.

### Stage 1: Ursula Training (The Physical Foundation)
Ursula is trained to bridge the physical gap (Frequency/Loudness) using a dataset of degraded vs. pristine audio pairs.
- **Data Flow**: `(Input Metrics, Reference Metrics, Cluster One-Hot) -> Ursula -> DSP Parameters`.
- **Input Dimension**: 143D (67D M_deg and 67D M_ref and 9D cluster one-hot, where the one-hot encodes 8 voice clusters and 1 unknown).
- **Cluster Conditioning**: During training, 10% of observations have their cluster masked to "unknown", teaching Ursula a safe fallback for unseen voice types.
- **Target**: Minimize MSE between the physical metrics of the processed audio and the reference.
- **Output**: A frozen, deterministic policy network exported as `ursula_v1.onnx`.

### Stage 2: Genesis Training (The Acoustic Finisher)
Genesis is trained to reconstruct harmonics and match acoustic environments using latent CLAP embeddings.
- **Data Flow**: `(Current CLAP, Reference CLAP) -> Genesis -> DDSP Parameters -> IR`.
- **Target**: Maximize Cosine Similarity between the CLAP embedding of the convolved audio and the reference.
- **Objective**: Use a lightweight DDSP parametric model to synthesize high-fidelity Impulse Responses.
- **Output**: A frozen DDSP model exported as `genesis_v1.onnx`.

### Cloud Training Orchestration (Kaggle Environment)
- **`kaggle/04_train_ursula.ipynb`**: Implementation of the Stage 1 training loop using RL (SAC) to learn the DSP mapping.
- **`kaggle/05_train_genesis.ipynb`**: Implementation of the Stage 2 training loop using spectral loss and CLAP similarity.
- **`kaggle/06_quantize_and_export.ipynb`**: Post-training quantization (fp16/int8) and ONNX export.

---

## Phase 4: The Live Loop (Local Orchestration & Execution)

The final phase glues the trained networks (downloaded from Kaggle) to the local PipeWire infrastructure. The Orchestrator manages all state and memory, ensuring the AI models act purely as fast, stateless actuators.

### Core Execution & Safety
- **`faurge.py` & `systemd/faurge-main.service`**: The root execution daemon.
- **`core/bake_orchestrator.py`**: The Fabian Orchestrator. Extracts metrics/CLAP, runs `ClusterAssigner` to label the source audio's voice cluster, manages the reflection loop, routes audio to agents (including the 9D cluster one-hot alongside the 67D dual metrics for Ursula), and performs the similarity check until convergence.
- **`core/audio_processor.py` & `core/state_manager.py`**: Encapsulates real-time processing, buffer math, and smooth 10ms cross-fade logic for hot-swapping baked IRs in PipeWire.
- **`core/signal_handlers.py` & `core/kill_switch.py`**: Ensures graceful teardowns and provides an instant hardware bypass.

### Monitoring & Rollout
- **`web_api/app.py`**: API-key secured server exposing status metrics and bypass controls.
- **`core/baker.py` & `scripts/backup_rollback_policy.sh`**: Writes final C++ plugin configurations and IRs to disk and manages automated rollback snapshots.

### Local Validation Gates
- **`tests/test_live_loop.py`**: End-to-end simulations validating the reflection loop, bypass fallback under massive GPU spikes, and asserting <20ms latency under load.
- **`tests/test_vram_unload.py`**: Asserts GPU memory returns to baseline after a complete local bake cycle.

---

## Cross-Phase Project Governance

- **CI/CD (`.github/workflows/ci.yml`)**: Matrix testing (GPU and CPU-only), caching, and simulated VRAM-budget checks on every push.
- **CPU-Only Deployment**: All agents and the bake pipeline must function without a GPU. CI includes a dedicated CPU-only matrix leg to catch regressions.
- **Developer Experience**: Black formatting, Ruff linting, and Mypy type safety via pre-commit hooks.
- **VRAM Lifecycle**: `tests/test_vram_unload.py` asserts GPU memory returns to baseline after a complete bake cycle. Skipped in CPU-only mode.

---

## Mandatory Phase Gates

| Gate | Condition |
|------|-----------|
| Phase 1 → 2 | `test_pipewire_routing.py` cleanly exits; hardware dry bypass is confirmed. |
| Phase 2 → 3 | VRAM budget audited locally. Plugin plugins built. Cloud data pipeline staged. Frozen backbones downloaded. |
| Phase 3 → 4 | Kaggle training completes. Quantized models downloaded and pass local SHA256 verification. |
| Live Bake | Immutable bake manifest committed. `test_vram_unload.py` confirms clean teardown. |