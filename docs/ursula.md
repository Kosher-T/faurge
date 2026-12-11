# Agent 2: Ursula (The DSP Plugin & Actuator)

## Part 1: Overview
Ursula is the physical reconstruction actuator of the Faurge pipeline. She operates strictly in the domain of standard digital signal processing (DSP)—EQ, compression, and gain staging.

She is completely blind to English text and CLAP vectors. She does not know what a "cheap microphone" is; she only knows the mathematical difference between two frequency spectra.

Critically, Ursula operates as a **One-Shot Actuator**. During each pass of the reflection loop, she receives physical metrics from Fabian, performs a single forward pass through her neural network to output optimal DSP parameters, and immediately unloads from VRAM.

---

## Part 2: Engineering Specification

### 1. Core Architecture
Ursula's brain is a highly optimized **Policy Network**.
* **Training Phase:** Trained in the cloud using Reinforcement Learning to understand the relationship between DSP parameters and physical audio metrics (LTAS, LUFS).
* **Execution Phase:** Operates as a frozen, deterministic feed-forward network on the local machine.

### 2. The Inputs (Dual Metrics + Cluster Conditioning)
Ursula receives two 67D metric vectors plus a cluster identity vector from Fabian:

* **Input A (The Current State):** The physical metrics of the *current* processed audio buffer ($M_{prop}$ or $M_{in}$) — 67D.
* **Input B (The Target State):** The physical metrics of the **Reference Audio** ($M_{ref}$) — 67D.
* **Input C (Cluster Identity):** One-hot vector denoting which voice cluster the source audio belongs to — **(K + 1)D**, where K=8. The extra dimension signals an "unknown" cluster when the source cannot be confidently assigned.

**Metrics included (Input A & B):**
* **LTAS (Long-Term Average Spectrum):** $\mathbb{R}^{64}$ (The frequency fingerprint).
* **LUFS:** $\mathbb{R}$ (Integrated loudness).
* **Dynamic Range:** $\mathbb{R}^2$ (Peak-to-RMS ratio).

**Total input dimension:** $67 + 67 + (K + 1) = 135 + K = \mathbf{143}$ (for K=8).

**Cluster assignment** is performed by Fabian as a separate step after metric extraction: nearest-centroid matching against saved cluster centroids from Phase 1. See `core/cluster_assigner.py`.

### 3. Processing Mechanics (Comparative Actuation)
1. Ursula compares the Current State to the Target State.
2. Because she was trained to understand how specific "knobs" (like EQ gains or compressor ratios) move these metrics, she calculates the exact parameter adjustments required to bridge the physical gap.
3. In the reflection loop, Ursula sees the *new* metrics of the audio she just processed, allowing her to refine the DSP state (e.g., "The last pass still had too much 500Hz, applying more attenuation").

---

## Part 3: Cloud Training Data Pipeline (RL Gym Environment)

Ursula is trained via Reinforcement Learning in a Gymnasium environment that simulates the live DSP chain. She learns by exploring DSP parameters and receiving rewards based on how close the processed audio's metrics land to the reference.

### A. The RL Loop
1. **Episode Start:** Environment loads a (degraded_audio, reference_audio) pair.
2. **Observation:** Ursula receives (M_degraded, M_ref, cluster_onehot) — 143D total (67 + 67 + 9). The 9D one-hot encodes which of the K=8 voice clusters the pair belongs to (or "unknown" at index 8).
3. **Action:** Ursula proposes DSP parameters (EQ gains, compression threshold/ratio, makeup gain).
4. **Step:** The environment applies those parameters to degraded audio via headless C++ plugins.
5. **Reward:** Extract metrics from the result. Reward = -MSE(M_result, M_ref) — penalizing distance to target.
6. **Next Observation:** The new metrics become M_current for the next step. The cluster one-hot is carried forward unchanged.
7. **Termination:** When MSE drops below threshold or max steps reached.

### B. Training Data Generation (Kaggle)
The Gym environment is constructed from:
- **Pristine source pool:** VCTK, LJSpeech, DAPS — sterilized and segmented into 5s clips
- **Reference pool:** Same clips run through Resemble-Enhance for idealized fidelity
- **Degradation suite:** Headless C++ plugins applying random EQ, noise, clipping, filtering
- **Metrics extractor:** Portable code computing LTAS (64D), LUFS (1D), Dynamic Range (2D)

### C. Serialization (Optional, for Off-Policy)
Pre-generated experience replay buffers can be stored as Parquet:
- Each row: `{deg_audio_path, ref_audio_path, M_deg, M_ref, cluster_id, action, reward, next_M}`
- ~19 GB budget per Kaggle run, chainable via checkpoint system

The result is a Gymnasium environment registered as `UrsulaDSPEnv-v0`, ready for SAC/PPO training in the cloud training notebook.
Ursula outputs a structured set of parameters for the Faurge DSP chain:

```json
{
  "eq_band_1_freq": 120.0,
  "eq_band_1_gain": -4.5,
  "eq_band_2_freq": 500.0,
  "eq_band_2_gain": -2.1,
  "comp_threshold": -18.5,
  "comp_ratio": 4.0,
  "deesser_threshold": -22.0,
  "makeup_gain": 2.5
}
```

These parameters are applied by Fabian before the audio is passed to Genesis for acoustic matching.