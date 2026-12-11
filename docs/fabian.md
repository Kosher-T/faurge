# Fabian: The Orchestrator (`core/bake_orchestrator.py`)

**Contract precedence:** the current FAURGE UI Build Prompt v7, including `docs/prompts/ui-build-prompt-core.md` (the index for the split Core files under `docs/prompts/core/`) and `docs/prompts/requirements-index.md`, `docs/prompts/ui-build-prompt-live.md`, `docs/prompts/ui-build-prompt-workbench.md`, and `docs/prompts/ui-build-prompt-modules-jobs.md`, wins where this repository document conflicts with its architecture. Details here remain valid only when they do not contradict that prompt. Fabian's deterministic orchestration contract doesn't override Genesis's full-linear-chain mono-impulse-response scope, Ursula's paused status, per-class memory requirements, or the rule that Live and optional Workbench jobs share resource policy without letting offline work endanger Live. Fabian itself has no network access; separately sandboxed module downloads and module-manager operations aren't Fabian network access.

## Part 1: Overview
Fabian is the command and control center of the Faurge system. Unlike Ursula and Genesis, **Fabian is not an AI agent**. He is a deterministic Python orchestrator that manages data flow, hardware state, monitoring, shadow-space analysis, specialist plugins, per-class memory, notifications, layout commands, and the logical execution of the reflection loop. He uses no network access and no model training.

Fabian's primary responsibility is to bridge the gap between "Bad Mic Audio" and "Reference Audio" by extracting metrics, classifying input classes, recalling saved per-class fixes, managing enabled tools and agents, and applying changes only within granted authority. Genesis accepts audio-to-audio input/reference pairs and outputs parameters for one mono impulse response covering the full linear chain: microphone, phase, and room. Ursula is a paused residual EQ slot pending Genesis; her future role is undecided. Other tools, including third-party agent slots, run only when declared and enabled. Fabian proposes or performs layout changes through one layout command interface. No agent speaks with user; no chat UI. Fabian itself does not process live audio.

Fabian can discover enabled Workbench tools, propose recipes, schedule and reorder and prioritize jobs, inspect outputs, make per-file and per-region edits, and manage layout and notifications only where tool/agent manifests declare support and user/Fabian autonomy and resource policy permit. Fabian can't install and update and remove and download modules, fetch licenses, grant permissions, invent outputs, exceed resource hard caps, weaken Live priority, run untrusted code, or start held-back work. No agent processes live audio. Offline agents and tools process files only under declared contracts. Live and Workbench share resource scheduling; Live always wins; offline jobs can't cause a Live dropout.

Other repository routing notes in this document are repo-specific details, not evidence of UI capabilities. No network access or model training is added.

---

## Part 2: Engineering Specification

### 1. Functional Role
Fabian acts as a **Stateful Session and Memory Manager**, not a stateless service. He maintains current "bake" session state, calculates deltas between processed audio and target reference, persists saved configurations per class, retains recall history and IR versions, and tracks confidence thresholds and per-class authority preferences. Current prompt architecture requires per-class memory; session reset does not erase it. The repository note's 200 MB CPU runtime envelope applies only to Fabian-side inference accounting and does not override process architecture or agent resource requirements. One network at a time remains the repository-specific resource rule recorded here.

### 2. Stereo Processing Strategy (Hybrid Execution)
To keep the AI agents (Ursula and Genesis) simple, efficient, and trained entirely on mono datasets, Fabian handles stereo audio inputs at the orchestration layer. Instead of running everything in dual-mono (which causes stereo image drift and phase issues) or everything in pure mono (which ignores room and channel imbalances), Fabian uses a **Hybrid Execution Model**:

1. **Independent Channel Treatment (Dual-Mono Inference)**:
   For plugins that correct static frequency and level imbalances:
   * **De-clipper, Denoiser & Spectral Exciter (Triage)**: Run independently on Left and Right channels to repair asymmetric clipping, localized noise, and channel-specific high-frequency roll-off.
   * **Parametric EQ**: Inferred independently for Left and Right channels to correct off-axis mic responses or asymmetric room reflections.
   * **Gain & Balance**: Inferred independently to naturally center the vocal image and match reference LUFS per channel.

2. **Mono-Downmixed Inference & Shared Application (Stereo-Linked)**:
    For work where independent channels would drift, blur, or cancel:
    * **Compressor & Limiter**: Fabian sets these himself from ΔLUFS, Crest, and the 10D RMS envelope (cold rules, `docs/dsp.md` Part 3) and applies them stereo-linked, preserving the vocal center. No network involved.
    * **Transient Shaper**: Fabian's cold rules from Crest and Flux, applied symmetrically so transient balance never wanders.
    * **Sibilance**: no current Ursula routing. Ursula is paused pending Genesis; if her residual-EQ role is re-enabled, use only her declared manifest. Any dynamic gating parks under Fabian until static cuts prove insufficient.
    * **Harmonic Saturator & Genesis IR [Planned]**: Fabian runs Genesis once on the mono downmix and applies the result identically to both channels: one saturation character, one $IR_{mono}$, no phase split.

This hybrid approach guarantees that Faurge actively repairs physical hardware/room channel asymmetries while maintaining absolute vocal core stability and phase integrity.

### 3. The Logic Engine (Non-Neural)
Fabian's decision-making is driven by hardcoded mathematical thresholds and comparison logic, not a trained model.

* **Metric Extraction:** Fabian builds the 529D Ursula vector per clip (512 log-spaced LTAS and LUFS/Crest/ZCR and Tier-1 8 and band ratios 5 and RMS) plus the 10D RMS envelope his own compression and gain rules read. Extraction runs per channel and on the mono downmix. CLAP embeddings and Tier-2 room metrics join with Genesis (planned); until then Fabian extracts no latent vectors.
* **Specialist Routing:** Fabian evaluates $A_{in}$ metrics against "Purity Thresholds":
    * If `peak_amplitude > 0.98`, call **De-clipper**.
    * If `spectral_flatness > threshold`, call **De-noiser**.
    * If `high_freq_energy < threshold`, call **Exciter**.
* **Input classes and recall:** Fabian classifies input into classes, saves configurations per class, and recalls saved fixes for familiar problems. Classifier, class schema, confidence thresholds, and recall matching details are not specified here. Do not assume a K=8+1 scheme or any other clustering layout; repo-specific experiments elsewhere don't override current orchestration contract.
* **Similarity Scoring:** Fabian measures distance between the proposed and reference metric snapshots (LTAS shape and LUFS family, per `docs/agents_flow.md` Phase 5). The CLAP half of that comparison arrives with Genesis.

---

## Part 3: The Reflection Workflow

Fabian manages the loop by feeding current processed audio back to enabled tools in shadow space before any live change:

1. **Initial Pass:**
    * Fabian sends required clean metric/input data per channel to enabled tools. Ursula is paused pending Genesis; no current Ursula inference is assumed.
    * Fabian computes gain, compressor, limiter, and transient settings from the same metrics via cold rules and renders them in the bake.
    * Genesis receives input audio and reference audio. Current repo notes use $(E_{dsp}, E_{ref})$; required audio-to-audio matching comes from current orchestration contract.
2. **Evaluation:**
    * Fabian renders currently enabled outputs plus his own levels/dynamics; Genesis contributes IR when enabled. Fabian analyzes result $A_{prop}$.
3. **Looping (The Comparison):**
    * If similarity check fails, Fabian doesn't send original $A_{in}$ again. It re-queries enabled components from updated proposal state:
    * **EQ:** Ursula, if re-enabled, refines from new proposal metrics; target form $(M_{prop}, M_{ref})$, current repo form $M_{prop}$ alone. She receives metric data, not user-facing chat. No paused Ursula capability is assumed.
    * **Gain/compression:** Fabian recomputes from fresh ΔLUFS and fresh envelope. No network access or network model is involved in Fabian's own cold rules.
    * **Acoustics:** Genesis refines/creates IR only within Genesis's accepted input/output contract and Fabian authority. Original repo note called this [Planned]; current UI contract requires offline baking and confirmed swap, not unconditional live iteration.

---

## Part 4: Resource Management
Fabian enforces one-network-at-a-time inference inside the 200 MB CPU runtime envelope when backend and resource reports permit:
1. **Ursula slot** $\rightarrow$ paused pending Genesis; no current inference. Original repo note says per-channel inference trunk under 1 MB at current width, but no capability is inferred from that note.
2. **Genesis** $\rightarrow$ infer on mono $\rightarrow$ output parameters for one mono impulse response $\rightarrow$ done [Planned per original repo status; current UI contract requires baked output and engine-confirmed swap]. Genesis output covers microphone, phase, and room in full linear chain. No tail-decay or other parameter is claimed reliable; per-parameter confidence, not-predicted, unavailable, stale, provenance, and domain warnings are displayed when backend supplies/declares them.
3. Fabian's own DSP (gain, compressor, limiter, transient) renders straight in the bake: fixed rules, no weights to load.
4. Other tools/agents, including third-party slots, run only when registered, enabled, compatible, and authorized. Agents bake offline; no agent processes live audio. Unknown capabilities fail safely.
5. UI is separate process, never in audio path or required for engine processing.

Fabian itself needs no GPU. Genesis and native engine hardware requirements are separate; the original repo note saying no GPU in pipeline isn't promoted over current architecture. Offline baking output enters live stream only after required engine-confirmed swap. Live native processing itself isn't implemented by Fabian.