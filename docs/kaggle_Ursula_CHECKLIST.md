# Ursula Development Checklist — Kaggle Pipeline

> Sequential phases. Each item must be crossed off before the next begins.
> Checkmarks ~~like this~~ mean done.
>
> **Pipeline pivot (2026-09):** Phases 1/4/5 below describe the retired
> RL approach (67D metrics, K=8 clusters, 143D→227D policy, SAC Gym env,
> ONNX export). Ursula now trains **supervised**: 529D input → 31 fixed-band
> EQ gains, staged curriculum, val-only + FIR-loop gates, PyTorch
> checkpoints. The retired blocks are kept for history and marked as such;
> the live method lives in `docs/ursula_training_plan.md` (diary) and
> `docs/grid_system.md` (system snapshot). Phase 0 (plugins) is unaffected.

---

## Phase 0: Foundation — DSP Plugins (Prod + Portable)

Create **two versions** of each plugin:

| Version | Location | Lang | Purpose |
|---------|----------|------|---------|
| Prod | `dsp/<name>/` | C++17 | CLI executable, <10ms latency on PipeWire |
| Portable | `plugins_port/<name>/` | Python | Headless port for Kaggle Ursula training |

Same algorithm, dual implementation. Prod built via CMake (per `plugins/` pattern). Portable mirrors the same logic in pure Python.

### Prod C++ Plugins

Each plugin follows the `plugins/` pattern: standalone CLI executable, CMake 3.10+, C++17, libsndfile for WAV I/O, namespace `faurge::`.

#### ~~EQ — 31-Band Parametric EQ (`dsp/eq/`)~~

- [x] ~~**Directory structure**~~:
  ```
  dsp/eq/
  ├── CMakeLists.txt
  ├── include/faurge/
  │   ├── eq_types.hpp          # EqConfig, EqResult, FilterBand structs
  │   ├── eq.hpp                # Equalizer class (process, processFile)
  │   ├── biquad.hpp            # Biquad filter per band (LP/HP/BP/notch/peak/lowshelf/highshelf)
  │   └── eq_metrics.hpp        # Metrics + JSON reporting
  ├── src/
  │   ├── main.cpp              # CLI: faurge-eq input.wav output.wav [--json]
  │   ├── eq.cpp                # Orchestrator: 31 cascaded biquads, WAV I/O
  │   ├── biquad.cpp            # Biquad coefficient calculation
  │   └── eq_metrics.cpp        # Frequency response, phase shift metrics
  └── test/
      ├── test_sweep.cpp        # Sine sweep confirms per-band gain at center freq
      ├── test_notch.cpp        # Notch at 1kHz = null only at 1kHz
      ├── test_skew.cpp         # Stereo skew produces measurable L/R difference
      └── test_dynamic.cpp      # Dynamic depth=0 matches static; depth=1 varies with envelope
  ```
- [x] ~~**`CMakeLists.txt`** — `project(faurge-eq)`, link `sndfile`, `enable_testing()`~~
- [x] ~~**Config/Result** — `EqConfig { bands[31] }`, `EqResult { success, processing_time_ms, ... }`~~
- [x] ~~**`Biquad`** — Coefficient engine for all 7 filter types; `setFilter(lp/hp/bp/notch/peak/lowshelf/highshelf)`; `process(vector<float>&)`~~
- [x] ~~**`Equalizer::process(audio, sr, config)`** — Cascade 31 bands, handle stereo~~
- [x] ~~**`main.cpp`** — `argv[1]` input, `argv[2]` output, optional `--json`, `--verbose`~~
- [x] ~~Tests: sweep, notch, stereo skew, dynamic depth~~

#### ~~Compressor — Dynamic Range Compressor (`dsp/compressor/`)~~

- [x] ~~**Directory structure**~~:
  ```
  dsp/compressor/
  ├── CMakeLists.txt
  ├── include/faurge/
  │   ├── comp_types.hpp        # CompConfig, CompResult, DetectorType
  │   ├── compressor.hpp        # Compressor class (process, processFile)
  │   ├── envelope.hpp          # Envelope follower (RMS/peak, RC attack/release)
  │   ├── gain_computer.hpp     # Static curve + knee smoothing + hold
  │   └── comp_metrics.hpp      # GR reduction, RMS change, JSON
  ├── src/
  │   ├── main.cpp              # CLI: faurge-compress [all 14 params]
  │   ├── compressor.cpp        # Orchestrator + WAV I/O + sidechain biquads + lookahead ring buffer
  │   ├── envelope.cpp          # Attack/release RC smoothing (2.2× factor)
  │   ├── gain_computer.cpp     # Threshold/ratio/knee curve, hold timer
  │   └── comp_metrics.cpp      # JSON + box-drawing report
  └── test/
      ├── test_passthrough.cpp  # ratio=1, threshold above peak, wet=0
      ├── test_pumping.cpp      # Extreme pumping + hold suppression
      ├── test_lookahead.cpp    # 10ms lookahead shifts GR envelope earlier
      ├── test_detector.cpp     # RMS vs peak, feed_forward vs feed_back
      ├── test_sidechain.cpp    # HP/LP sidechain filtering
      └── test_stereo_link.cpp  # Linked vs independent channels
  ```
- [x] ~~**`Compressor::process(audio, sr, threshold, ratio, attack, release, knee, lookahead, hold, wet_dry, stereo_link, sidechain_hp, sidechain_lp, saturate_drive, output_trim, detector_type)`**~~
- [x] ~~Tests: passthrough, pumping, lookahead, detector, sidechain, stereo link~~

#### Esser — Dynamic Sibilance Processor (`dsp/esser/`)

- [x] ~~**Directory structure**~~:
  ```
  dsp/esser/
  ├── CMakeLists.txt
  ├── include/faurge/
  │   ├── esser_types.hpp       # EsserConfig, EsserResult
  │   ├── esser.hpp             # Esser class
  │   ├── sibilance_detector.hpp # Bandpass + threshold gate
  │   └── esser_metrics.hpp
  ├── src/
  │   ├── main.cpp              # CLI: faurge-esser
  │   ├── esser.cpp             # Orchestrator + WAV I/O
  │   ├── sibilance_detector.cpp
  │   └── esser_metrics.cpp
  └── test/
      ├── test_gated.cpp        # White noise with gated 7kHz tone
      ├── test_ratio_one.cpp    # ratio=1 → no change
      └── test_vs_eq.cpp        # Dynamic gate vs static EQ comparison
  ```
- [x] ~~**`Esser::process(audio, sr, center_freq, threshold, ratio, bandwidth, attack, release)`**~~
- [x] ~~Tests: gated, ratio=1, vs EQ~~

#### ~~Limiter — Peak Limiter (`dsp/limiter/`)~~

- [x] ~~**Directory structure**~~:
  ```
  dsp/limiter/
  ├── CMakeLists.txt
  ├── include/faurge/
  │   ├── lim_types.hpp         # LimiterConfig, LimiterResult, ClipMode enum
  │   ├── limiter.hpp           # Limiter class
  │   ├── peak_predictor.hpp    # Lookahead ring buffer + peak max-scan
  │   ├── oversampler.hpp       # 2x/4x/8x up/down with butterworth LPFs
  │   ├── biquad.hpp            # Biquad coefficient design + processing
  │   └── limiter_metrics.hpp   # JSON + box-drawing report
  ├── src/
  │   ├── main.cpp              # CLI: faurge-limit
  │   ├── limiter.cpp           # Orchestrator + WAV I/O + stereo link
  │   ├── peak_predictor.cpp    # Ring buffer delay + O(N) peak max-scan
  │   ├── oversampler.cpp       # 2x/4x oversampling wrapper
  │   ├── biquad.cpp            # LPF design + biquad processing
  │   └── limiter_metrics.cpp   # JSON + box-drawing output
  └── test/
      ├── test_soft_limit.cpp   # High ceiling + soft → near-invisible, tanh shaping
      ├── test_hard_limit.cpp   # Low ceiling + hard → measurable gain reduction
      ├── test_ceiling.cpp      # Output peak never exceeds ceiling (100 random trials)
      ├── test_lookahead.cpp    # Lookahead shifts GR envelope earlier
      └── test_stereo_link.cpp  # Linked vs independent channels
  ```
- [x] ~~**`Limiter::process(audio, sr, ceiling, release, lookahead, clip_mode, stereo_link, oversampling)`** — brickwall ceiling, instant attack, RC release, peak predictor with lookahead ring buffer, hard/soft clip modes, 2x/4x oversampling via butterworth LPFs, stereo link~~
- [x] ~~Tests: soft limit, hard limit, ceiling compliance (100 random seeds), lookahead timing, stereo link (3 subtests)~~

#### ~~Saturator — Harmonic Saturator (`dsp/saturator/`)~~

- [x] ~~**Directory structure**~~:
  ```
  dsp/saturator/
  ├── CMakeLists.txt
  ├── include/faurge/
  │   ├── sat_types.hpp         # SatConfig, SatResult, SatType
  │   ├── saturator.hpp         # Saturator class (process, processFile)
  │   ├── waveshaper.hpp        # Tube/tape/diode/asymmetric curves
  │   ├── biquad.hpp            # Biquad LPF + HPF design
  │   └── sat_metrics.hpp       # THD proxy, DC offset, JSON
  ├── src/
  │   ├── main.cpp              # CLI: faurge-saturate
  │   ├── saturator.cpp         # Orchestrator + WAV I/O + 2x oversampling
  │   ├── waveshaper.cpp        # Transfer function per type
  │   ├── biquad.cpp            # designHp + designLp + process
  │   └── sat_metrics.cpp       # JSON + box-drawing report
  └── test/
      ├── test_drive_zero.cpp   # drive=0 → unchanged, mix=0 → bit-identical
      ├── test_types.cpp        # 4 types differ, asymmetric DC, symmetric no-DC, polarity
      └── test_hpf.cpp          # HPF pass/attenuate/clamp edge case
  ```
- [x] ~~**`Saturator::process(audio, sr, drive, mix, type, hpf, lpf, oversampling, output_trim)`** — 4 waveshapers (tube/tape/diode/asymmetric), HPF/LPF in wet path only, 2x oversampling with butterworth AA filters, dry/wet mix, output trim~~
- [x] ~~Tests: drive=0 (3 subtests), type comparison + DC/polarity (4 subtests), HPF pass/attenuate/clamp (4 subtests)~~

#### ~~Transient — Transient Shaper (`dsp/transient/`)~~

- [x] ~~**Directory structure**~~:
  ```
  dsp/transient/
  ├── CMakeLists.txt
  ├── include/faurge/
  │   ├── transient_types.hpp   # TransientConfig, TransientResult
  │   ├── transient.hpp         # TransientShaper class
  │   ├── transient_splitter.hpp # Attack/sustain separation
  │   └── transient_metrics.hpp # Peak-to-RMS ratio
  ├── src/
  │   ├── main.cpp              # CLI: faurge-transient
  │   ├── transient.cpp         # Orchestrator + WAV I/O
  │   ├── transient_splitter.cpp
  │   └── transient_metrics.cpp
  └── test/
      ├── test_passthrough.cpp  # gain=0, mix=0 → unchanged
      ├── test_attack.cpp       # Positive attack gain increases peak-to-RMS
      └── test_silence.cpp      # Silence in → silence out
  ```
- [x] ~~**`TransientShaper::process(audio, sr, attack_gain, sustain_gain, attack_time, release_time, sensitivity, mix)`**~~
- [x] ~~Tests: passthrough, attack boost, silence stability~~

#### Gain — Level & Balance (`dsp/gain/`)

- [x] ~~**Directory structure**~~:
  ```
  dsp/gain/
  ├── CMakeLists.txt
  ├── include/faurge/
  │   ├── gain_types.hpp        # GainConfig, GainResult
  │   ├── gain.hpp              # Gain class
  │   └── gain_metrics.hpp      # LUFS, peak change
  ├── src/
  │   ├── main.cpp              # CLI: faurge-gain
  │   ├── gain.cpp              # Multiply + balance matrix
  │   └── gain_metrics.cpp
  └── test/
      ├── test_identity.cpp     # gain=0, balance=0 → bit-identical
      ├── test_balance.cpp      # balance=-1 → all energy in left
      ├── test_clipping.cpp     # Clipping detection tests
      └── test_lufs.cpp         # LUFS measurement tests
  ```
- [x] ~~**`Gain::process(audio, gain_db, stereo_balance)`** — gain_db [-12,+12] dB, stereo_balance [-1,1], linear balance law, BS.1770-4 LUFS~~
- [x] ~~Tests: identity (5), balance (7), clipping (4), LUFS (4) — all passing~~

### Portable Python Plugins (Kaggle)

- [x] ~~**`plugins_port/eq/eq.py`** — 31-band parametric EQ~~
  - [x] ~~`process(audio, sr, bands=None, **config) -> (np.ndarray, dict)` where `bands` is a list of up to 31 band dicts~~
  - [x] ~~`process_file(input_path, output_path=None, bands=None, **config) -> (np.ndarray, dict)`~~
  - [x] ~~`quality_report(original, processed, sr) -> dict`~~
  - [x] ~~`read_wav(path) -> (np.ndarray, int)`~~
  - [x] ~~`write_wav(path, audio, sr)`~~
  - [x] ~~Test: sine sweep through each band confirms correct gain at center frequency~~
  - [x] ~~Test: filter_type=notch at 1kHz leaves everything untouched except a null at 1kHz~~
  - [x] ~~Test: stereo_skew=+6 on band 1 produces measurable L/R difference only in that band's range~~
  - [x] ~~Test: dynamic_depth=0 behaves identically to static EQ; dynamic_depth=1 varies gain with input envelope~~

- [x] ~~**`plugins_port/compressor/compressor.py`** — Dynamic range compressor~~
  - [x] ~~`process(audio, sr, **config) -> (np.ndarray, dict)`~~
  - [x] ~~`process_file(input_path, output_path=None, **config) -> (np.ndarray, dict)`~~
  - [x] ~~`quality_report(original, processed, sr) -> dict`~~
  - [x] ~~`read_wav(path) -> (np.ndarray, int)`~~
  - [x] ~~`write_wav(path, audio, sr)`~~
  - [x] ~~Test: ratio=1 → audio unchanged~~
  - [x] ~~Test: extreme ratio + low threshold → audible gain pumping~~
  - [x] ~~Test: lookahead=10ms shifts gain reduction envelope earlier by ~10ms vs lookahead=0~~
  - [x] ~~Test: detector_type=RMS vs peak show different gain reduction profiles on percussive material~~

- [x] ~~**`plugins_port/esser/esser.py`** — Dynamic sibilance processor~~
  - [x] ~~`process(audio, sr, **config) -> (np.ndarray, dict)`~~
  - [x] ~~`process_file(input_path, output_path=None, **config) -> (np.ndarray, dict)`~~
  - [x] ~~`quality_report(original, processed, sr) -> dict`~~
  - [x] ~~`read_wav(path) -> (np.ndarray, int)`~~
  - [x] ~~`write_wav(path, audio, sr)`~~
  - [x] ~~Test: white noise with gated 7kHz tone — esser attenuates only when tone is present~~
  - [x] ~~Test: ratio=1 → no change regardless of content~~
  - [x] ~~Test: static EQ can NOT replicate esser's threshold-gated behavior~~

- [x] ~~**`plugins_port/limiter/limiter.py`** — Peak limiter~~
  - [x] ~~`process(audio, sr, **config) -> (np.ndarray, dict)`~~
  - [x] ~~`process_file(input_path, output_path=None, **config) -> (np.ndarray, dict)`~~
  - [x] ~~`quality_report(original, processed, sr) -> dict`~~
  - [x] ~~`read_wav(path) -> (np.ndarray, int)`~~
  - [x] ~~`write_wav(path, audio, sr)`~~
  - [x] ~~Test: high ceiling + soft mode → near-invisible limiting~~
  - [x] ~~Test: low ceiling + hard mode → measurable gain reduction~~
  - [x] ~~Test: output peak never exceeds ceiling_db (100 random trials)~~

- [x] ~~**`plugins_port/saturator/saturator.py`** — Harmonic saturator~~
  - [x] ~~`process(audio, sr, **config) -> (np.ndarray, dict)`~~
  - [x] ~~`process_file(input_path, output_path=None, **config) -> (np.ndarray, dict)`~~
  - [x] ~~`quality_report(original, processed, sr) -> dict`~~
  - [x] ~~`read_wav(path) -> (np.ndarray, int)`~~
  - [x] ~~`write_wav(path, audio, sr)`~~
  - [x] ~~Test: drive=0 → consistent output (deterministic)~~
  - [x] ~~Test: tube vs diode produce different harmonic spectra on sine sweep~~
  - [x] ~~Test: highpass_freq=200 removes bass before saturation, preventing muddy harmonics~~

- [x] ~~**`plugins_port/transient/transient.py`** — Transient shaper~~
  - [x] ~~`process(audio, sr, **config) -> (np.ndarray, dict)`~~
  - [x] ~~`process_file(input_path, output_path=None, **config) -> (np.ndarray, dict)`~~
  - [x] ~~`quality_report(original, processed, sr) -> dict`~~
  - [x] ~~`read_wav(path) -> (np.ndarray, int)`~~
  - [x] ~~`write_wav(path, audio, sr)`~~
  - [x] ~~Test: attack_gain=0, sustain_gain=0, mix=0 → audio unchanged~~
  - [x] ~~Test: positive attack_gain on percussive audio increases peak-to-RMS ratio~~
  - [x] ~~Test: silence in → silence out (no runaway oscillation)~~

- [x] ~~**`plugins_port/gain/gain.py`** — Level & balance~~
  - [x] ~~`process(audio, sr=None, **config) -> (np.ndarray, dict)`~~
  - [x] ~~`process_file(input_path, output_path=None, **config) -> (np.ndarray, dict)`~~
  - [x] ~~`quality_report(original, processed, sr) -> dict`~~
  - [x] ~~`read_wav(path) -> (np.ndarray, int)`~~
  - [x] ~~`write_wav(path, audio, sr)`~~
  - [x] ~~Test: gain_db=0, balance=0 → bit-identical to input~~
  - [x] ~~Test: balance=-1 → all energy in left channel only~~

---

## ~~Phase 1: Cluster Analysis & Identity Floor~~ (RETIRED — clusters cut)

> Voice clustering (K=8+1) is cut from every input: cross-clip training may
> remove the need for it, and it returns only if that changes
> (`docs/agents_flow.md` Phase 3). The artifacts below are historical. No
> `ClusterAssigner`, no one-hot, no identity floors in the current pipeline.

- [x] ~~**`kaggle/ursula/01_cluster_speakers.ipynb`**~~ (historical)
  - [x] ~~Mount pristine datasets (VCTK, LJSpeech, DAPS)~~
  - [x] ~~For each speaker, collect all available clips~~
  - [x] ~~Extract 67D metrics (LTAS 64 + LUFS 1 + Dyn 2) — use the portable metrics extractor~~
  - [x] ~~Average metrics per speaker → speaker profile vector (67D)~~
  - [x] ~~Compute pairwise MSE between all speaker profiles~~
  - [x] ~~Run k-means clustering on speaker profiles (k=4, 6, 8 — evaluate silhouette score)~~
  - [x] ~~Assign each speaker a cluster label~~
  - [x] ~~Visualize: t-SNE or PCA of speaker profiles colored by cluster~~
  - [x] ~~Output: `clusters.json` — `{speaker_id: {cluster: int, profile_67d: [...], gender: str}}`~~
  - [x] ~~Output: `cluster_centroids.json` — `{cluster_0: {centroid_67d: [...], threshold: float}, ...}` where centroid is the mean 67D profile and threshold is the 95th percentile of within-cluster pairwise MSE distances (used by `ClusterAssigner` at inference time)~~

- [x] ~~For each cluster, collect ALL good recordings of all speakers in that cluster~~
 **Compute identity floors per cluster**
  - [x] ~~For each cluster, collect ALL good recordings of all speakers in that cluster~~
  - [x] ~~Compute all pairwise 67D MSEs: `MSE(M(speaker_A_clip_i), M(speaker_B_clip_j))` for A≠B~~
  - [x] ~~Average → **within-cluster identity floor** (1 value per cluster)~~
  - [x] ~~Repeat: compute MSE between clusters (speaker_A in cluster 1 vs speaker_B in cluster 2)~~
  - [x] ~~Output: `identity_floors.json` — `{cluster_0: 0.023, cluster_1: 0.018, ..., cross: {cluster_0_cluster_1: 0.045, ...}}`~~
  - [x] ~~Save both artifacts to Kaggle dataset → `ursula_cluster_data/`~~

- [x] ~~**Validation**~~
  - [x] ~~Smoke test: cluster assignments make intuitive sense (bass voices together, tenors together, etc.)~~
  - [x] ~~Sanity: within-cluster floors are lower than cross-cluster floors~~
  - [x] ~~Sanity: all floors are positive and stable across random subsamples~~
  - [x] ~~Sanity: cluster centroids are well-separated (centroid-to-centroid MSE > within-cluster MSE)~~
  - [x] ~~Sanity: assignment threshold is positive and less than inter-centroid distances~~

---

## Curriculum Training Flow (current)

Ursula learns in stages inside one run directory (`kaggle/ursula/<run>/`,
cells 1–8). Each stage trains on cumulative data; the best of each stage
seeds the next; a missed stage gate stops the chain. Full diary per run in
`docs/ursula_training_plan.md`.

| Run | Stages | Data | Gates |
|-----|--------|------|-------|
| `grid31_1spike` | 1 bell, 14K | same-clip degraded-only | ✅ PASSED (0.074 dB / 81.9%) |
| `grid31_2spike` | 2 bells natural, 24K | same | ✅ PASSED (0.240 dB / 72.6% under retired bar) |
| `grid31_2spike_staged` | S1 wide → S2 adjacent → S3 overlap, 2K→8K→24K | same | ✅ PASSED (0.256 dB / 63.1%) |
| `grid31_2spike_v2` | same stages, HOT-weighted loss | COMPLETE-wired staged data (ablation) | ✅ PASSED (0.256 dB / 63.9%) |
| `grid31_5spike` | 5 bells natural, 40K | same | ❌ FAILED gain-side (stacking broke ±24 range) |
| variable count + cross-clip pairs | next | reference input joins | open |

**How to run each run:**
1. Configure `cell_1.py` (seed 42, stage floors, HOT_W, bars: gain 0.5 val-only, FIR loop 60)
2. Run cells 2–4 (audio, 529D extraction check, degradation + analytic grid labels)
3. Run cell_5 (dataset: COMPLETE skip / PARTIAL shard resume / fresh gen; fingerprint; S1-fit normalizer; closed-loop keys)
4. Run cell_6 (chained training with stage gates → forgetting matrix → gain eval → single-pass FIR loop)
5. Run cell_7 (autopsy A–F) and cell_8 (diagnostics T1–T5)
6. Export `best_model.pt` + `normalizer.json` → Kaggle dataset (next run's init/COMPLETE)

**Note:** generation is ~98% of wall-clock; Kaggle sessions die, so every
run resumes or skips (Principle 10, training plan). Never regenerate what a
wired file already holds.

---

## ~~Phase 2: Training Data — Degradation Pipeline (v2)~~ (form retired)

> The v2 WAV-pairs + JSONL + 7-plugin pipeline below is retired. Current form:
> per-run `cell_5.py` generates EQ-bell degradations on 10 DAPS clips with
> analytic 31-band grid labels, per-clip `shard_{i}.npz` resume, config
> fingerprint, and `data.npz` carrying `F_params/G_params/clip_idx/stage`
> for the closed loop. Same storage instinct (paths/params, not audio), new
> shape. Details in `docs/ursula_training_plan.md` Principle 10.

**Storage-efficient approach**: Store paths to pristine audio in a JSONL file, not the audio itself.
Each pair saves only the degraded WAV + params.

- [x] ~~**`kaggle/ursula/02_generate_degraded_pairs/`** — 4 cell files~~
  - [x] ~~**Pass 1: Clip discovery** (run once, reused across all curriculum stages)~~
    - [x] ~~Load `clusters.json`, `identity_floors.json`~~
    - [x] ~~Scan VCTK (max 120 clips/speaker), LJSpeech (max 4000 clips), DAPS (all clips)~~
    - [x] ~~Write `chosen_pristine.jsonl`: `{pair_id, path, speaker_id, cluster_id}` per line~~
    - [x] ~~`~20,550` clips total → ~2.5 MB JSONL file~~

  - [x] ~~**Pass 2: Degrade and save**~~
    - [x] ~~Set `MAX_CLIPS` in cell_2.py (see Curriculum Training Flow above)~~
    - [x] ~~For each entry in JSONL up to MAX_CLIPS (with checkpoint resume):~~
      1. ~~Load pristine audio from path~~
      2. ~~Generate random degradation params~~
      3. ~~Apply 7-plugin degradation pipeline (EQ → Compressor → Esser → Saturator → Limiter → Transient → Gain)~~
      4. ~~Save degraded WAV + `params.json` (includes `cluster_id_pristine` from JSONL)~~
    - [x] ~~Metric extraction deferred to Phase 3 (both pristine and degraded)~~
    - [x] ~~Checkpoint every 100 pairs to `checkpoint.json`~~
    - [x] ~~Budget cap: 18 GB~~

  - [x] ~~**Degradation parameter generators**:~~
    - [x] ~~**EQ**: 1–6 random bands (freq, gain, Q, type, dynamic; stereo_skew=0)~~
    - [x] ~~**Compressor**: 13 params (stereo_link=0)~~
    - [x] ~~**Esser**: 6 params~~
    - [x] ~~**Saturator**: 7 params~~
    - [x] ~~**Limiter**: 6 params (stereo_link=0)~~
    - [x] ~~**Transient Shaper**: 6 params~~
    - [x] ~~**Gain**: 2 params (stereo_balance=0)~~

  - [x] ~~**Dataset structure** (v2):~~
    ```
    /kaggle/working/ursula_dataset/
    ├── metadata.json              # Global: cluster floors, assignments, clip stats
    ├── chosen_pristine.jsonl      # Paths to pristine audio + metadata (written once)
    ├── pairs/
    │   ├── 00000001/
    │   │   ├── 00000001.wav       # degraded audio only (int16, 48kHz)
    │   │   └── params.json        # degradation params + cluster_id_pristine
    │   ├── ...
    ├── degradation_params.json    # All params keyed by pair_id
    └── checkpoint.json            # Resume state
    ```

  - [x] ~~**Export to Kaggle Dataset**: `ursula_raw_pairs/` (versioned)~~

---

## Phase 3: Metrics Extraction (form retired — 67D → 529D)

> The 67D pair-tensor flow below is retired. Current form: per-run `cell_3.py`
> verifies `extract_metrics_529d` (512 log-spaced LTAS 100 Hz–12 kHz +
> LUFS/Crest/ZCR + Tier-1 8 + band ratios 5 + RMS = 529D), per-dim min-max
> from the clean corpus (`normalizer.json` travels with each model), Hz dims
> `log1p`-ed first. No reference half until cross-clip training. Layout in
> `metrics.md`; the LUFS slot is currently an unweighted stub (documented
> there, real BS.1770 backlogged).

- [x] ~~**`kaggle/ursula/03_extract_metrics/`** — 3 cell files~~ (historical)
  - [x] ~~Input: `ursula_raw_pairs/` dataset (degraded WAVs) + pristine paths from `chosen_pristine.jsonl`~~
  - [x] ~~For each pair:~~
    - [x] ~~Load `degraded.wav`~~
    - [x] ~~Compute M_degraded: LTAS (64) + LUFS (1) + Crest (1) + ZCR (1) = 67D~~
    - [x] ~~Load pristine audio from path in JSONL~~
    - [x] ~~Compute M_pristine: same 67D~~
    - [x] ~~Assign `cluster_id_degraded` via nearest centroid~~
  - [x] ~~Save as metrics dataset:~~
    ```
    /kaggle/working/ursula_metrics/
    ├── metadata.json          # Same cluster info, identity floors, plus per-pair cluster_id
    ├── pairs/
    │   ├── 00000001.pt       # Tensor: [M_degraded (67), M_reference (67)]
    │   ├── 00000002.pt
    │   └── ...
    └── paths.csv              # pair_id, degraded_path, reference_path, cluster_id
    ```
  - [x] ~~Each `.pt` file is a 2×67 tensor: row 0 = M_degraded, row 1 = M_reference~~
  - [x] ~~Each pair's `cluster_id` is stored in `metadata.json` (keyed by pair_id) AND `paths.csv` for Gym env lookup~~

---

## ~~Phase 4: Ursula's Architecture~~ (RETIRED — 143D→227D policy)

> The 143D-input / 227D-output SAC policy below is retired (no clusters, no
> compressor/esser/saturator/transient/gain outputs — jurisdictions split:
> Ursula does EQ, Fabian does levels, Genesis does rooms). Current arch:
> 529 → 512 → 512 → 31 fixed-band gains, LayerNorm + ReLU + dropout, whole-
> model transfer between runs. `agents/ursula.py` still carries the old shape
> and is marked stale. Live spec in `docs/grid_system.md` §§2–5.

- [x] ~~**`kaggle/ursula/04_define_ursula.ipynb`** — Design and prototype the policy network~~ (historical)
  - [x] ~~Architecture (from `docs/ursula.md`):~~
    - [x] ~~Input: 143D (concatenated M_degraded (67) || M_reference (67) || cluster_onehot (9))~~
    - [x] ~~Cluster one-hot: 8 cluster positions + 1 unknown position~~
    - [x] ~~Hidden: LayerNorm → 512 → ReLU → 512 → ReLU → 256 → ReLU~~
    - [x] ~~Output: 227D (tanh-activated, scaled to each parameter's real range)~~
  - [x] ~~Output range mapping:~~
      - ~~EQ band freq: [20, 20000] Hz (log-scaled) — ×31 bands~~
      - ~~EQ band gain: [-24, +24] dB — ×31 bands~~
      - ~~EQ band Q: [0.1, 10] — ×31 bands~~
      - ~~EQ band filter_type: 7-way softmax — ×31 bands~~
      - ~~EQ band stereo_skew: [-6, +6] dB — ×31 bands~~
      - ~~EQ band dynamic_depth: [0, 1] — ×31 bands~~
      - ~~Comp threshold: [-60, 0] dB~~
      - ~~Comp ratio: [1, 20]~~
      - ~~Comp attack: [0.1, 100] ms~~
      - ~~Comp release: [10, 1000] ms~~
      - ~~Comp knee: [0, 12] dB~~
      - ~~Comp lookahead: [0, 10] ms~~
      - ~~Comp hold: [0, 200] ms~~
      - ~~Comp wet_dry: [0, 1]~~
      - ~~Comp stereo_link: [0, 1]~~
      - ~~Comp sidechain_hp: [20, 500] Hz~~
      - ~~Comp sidechain_lp: [500, 20000] Hz~~
      - ~~Comp saturate_drive: [0, 12] dB~~
      - ~~Comp output_trim: [-12, +12] dB~~
      - ~~Comp detector_type: 4-way softmax~~
      - ~~Esser center: [4000, 10000] Hz~~
      - ~~Esser threshold: [-60, 0] dB~~
      - ~~Esser ratio: [0.25, 20]~~
      - ~~Esser bandwidth: [500, 4000] Hz~~
      - ~~Esser attack: [0.1, 50] ms~~
      - ~~Esser release: [10, 500] ms~~
      - ~~Limiter ceiling: [-12, 0] dB~~
      - ~~Limiter release: [1, 500] ms~~
      - ~~Limiter lookahead: [0, 10] ms~~
      - ~~Limiter clip_mode: 2-way softmax (soft/hard)~~
      - ~~Limiter stereo_link: [0, 1]~~
      - ~~Limiter oversampling: 4-way~~
      - ~~Saturator drive: [0, 24] dB~~
      - ~~Saturator mix: [0, 1]~~
      - ~~Saturator type: 4-way softmax (tube/tape/diode/asymmetric)~~
      - ~~Saturator hpf: [20, 500] Hz~~
      - ~~Saturator lpf: [2000, 20000] Hz~~
      - ~~Saturator oversampling: 4-way~~
      - ~~Saturator output_trim: [-12, +12] dB~~
      - ~~Transient attack_gain: [-24, +24] dB~~
      - ~~Transient sustain_gain: [-24, +24] dB~~
      - ~~Transient attack_time: [0.1, 50] ms~~
      - ~~Transient release_time: [10, 500] ms~~
      - ~~Transient sensitivity: [-30, 0] dB~~
      - ~~Transient mix: [0, 1]~~
      - ~~Gain gain_db: [-12, +12] dB~~
      - ~~Gain stereo_balance: [-1, 1]~~
  - [x] ~~Implement forward pass (accepts 143D input: metrics + cluster one-hot)~~
  - [x] ~~Test: feed random 143D input, verify output is valid (all params in range)~~
  - [x] ~~Test: feed identical metrics (M_degraded = M_reference), check output is near-identity (gain=0, ratio=1, saturation drive=0, etc.)~~
  - [x] ~~Test: feed extreme difference (M_degraded very dark, M_reference very bright), check EQ bands shift toward bright~~
  - [x] ~~Test: same 134D metrics with different cluster one-hots produce different output (cluster conditioning is active)~~
  - [x] ~~Test: unknown cluster (one-hot[8]=1) produces valid output (fallback behavior)~~
  - [x] ~~Export architecture as standalone Python module: `agents/ursula.py`~~
  - [x] ~~Create PyTorch `nn.Module`: `UrsulaPolicy`~~
  - [x] ~~Also define the SAC actor/critic wrappers (for the training notebook):~~
    - [x] ~~`UrsulaSACActor` (policy + log_std)~~
    - [x] ~~`UrsulaSACCritic` (twin Q-networks)~~

---

## ~~Phase 5: RL Gym Environment~~ (RETIRED — no RL)

> No Gym env, no SAC, no replay buffer, no reward shaping. Ursula trains by
> direct regression on analytic labels; the "environment" is the closed-loop
> FIR repair measurement in `cell_6.py`, and the reward is the loop gate.
> Everything below is historical.

- [x] ~~**`kaggle/ursula/05_build_gym_env/`** — 4 cell files~~ (historical)
  - [x] ~~Environment class: `UrsulaDSPEnv(gym.Env)`~~
  - [x] ~~**`__init__`**:~~
    - [x] ~~Load `ursula_raw_pairs/` (audio paths) and `ursula_metrics/` (metric tensors)~~
    - [x] ~~Load `identity_floors.json` for reward clamping~~
    - [x] ~~Load `cluster_centroids.json` (not used directly by env, but cluster_id for each pair is loaded)~~
    - [x] ~~observation_space: `Box(-inf, inf, (143,))` — concatenated (M_current (67), M_ref (67), cluster_onehot (9))~~
    - [x] ~~action_space: `Box(-1, 1, (227,))` — normalized params~~
    - [x] ~~Internal: current audio buffer, sample rate, pair index, cluster_id → one-hot mapping~~
  - [x] ~~**`reset()`**:~~
    - [x] ~~Sample a new (degraded_path, reference_path) pair~~
    - [x] ~~Look up `cluster_id` from pre-loaded metadata~~
    - [x] ~~Build cluster one-hot: `np.zeros(9); onehot[cluster_id] = 1.0`~~
    - [x] ~~Load degraded audio into internal buffer~~
    - [x] ~~Load M_degraded and M_reference from `.pt` file~~
    - [x] ~~Return observation: `concat(M_degraded, M_reference, cluster_onehot)` → 143D~~
  - [x] ~~**`step(action)`**:~~
    - [x] ~~Unnormalize action: tanh output [-1, 1] → real param ranges (softmax for categoricals)~~
    - [x] ~~Apply plugins sequentially to internal audio buffer:~~
      1. ~~`eq.process(audio, sr, **eq_params)`~~
      2. ~~`compressor.process(audio, sr, **comp_params)`~~
      3. ~~`esser.process(audio, sr, **esser_params)`~~
      4. ~~`saturator.process(audio, sr, **sat_params)`~~
      5. ~~`limiter.process(audio, sr, **limiter_params)`~~
      6. ~~`transient.process(audio, sr, **transient_params)`~~
      7. ~~`gain.process(audio, **gain_params)`~~
    - [x] ~~Compute metrics of processed audio: M_result~~
    - [x] ~~Compute MSE: `mean((M_result - M_ref) ** 2)`~~
    - [x] ~~Apply soft clamp: `reward = -soft_clamp(MSE - identity_floor, k)`~~
    - [x] ~~Set M_current = M_result~~
    - [x] ~~Check termination: `MSE < threshold` or `steps >= max_steps` (max_steps=50)~~
    - [x] ~~Return: `(concat(M_current, M_ref, cluster_onehot), reward, terminated, truncated, info)`~~
  - [x] ~~**Smoke test**: Run 5 random rollouts, verify:~~
    - [x] ~~Environment loads without errors~~
    - [x] ~~Actions produce plausible audio (no NaN, no silence-burst)~~
    - [x] ~~Rewards are negative and increase as random actions improve~~
    - [x] ~~Reset works, observation shapes are correct~~

---

## Phase 6: Supervised Grid Training (The Main Event, current)

- [x] ~~Per-run cells 1–8 (`kaggle/ursula/<run>/`): the flow every run follows~~
  - [x] ~~**Setup (cell_1):** seed 42 everywhere; stage floors derived from the grid; HOT_W loss weight; bars (gain 0.5 val-only, FIR loop 60); wired COMPLETE/PARTIAL paths; pretrained whole-model init~~
  - [x] ~~**Data (cell_5):** COMPLETE skip / PARTIAL shard resume / fresh gen; config fingerprint on every file; per-clip shards; normalizer fit on stage-1 data, frozen after; consolidated `data.npz` with `F_params/G_params/clip_idx/stage`~~
  - [x] ~~**Chained training (cell_6):** cumulative stages, best-of-stage seeds next, fresh optimizer + restarted cosine per stage, whole-model fine-tune; stage gates stop the chain; per-stage checkpoints~~
  - [x] ~~**Forgetting matrix (cell_6):** every checkpoint × every stage val; >0.05 dB off-diagonal drift flags forgetting~~
  - [x] ~~**Gain eval (cell_6):** per-band MAE pooled val-only + per-stage split + hot-bin (|label|≥8) report~~
  - [x] ~~**Loop eval (cell_6):** single-pass FIR on 200 stratified held-out re-syntheses (bar 60, ceiling-measured); biquad peak-pick diagnostic alongside~~
  - [x] ~~**Autopsy (cell_7):** per-band ranking, |label| bins, sample heat, grid edges, stage split, signed bias (shrinkage read)~~
  - [x] ~~**Diagnostics (cell_8):** T1 true-label ceiling, T2 deaf-bud audit, T3 residual histogram, T4 clipping audit, T5 render lab (taps × edge on true labels)~~

> The RL training loop below (SAC, replay buffer, cluster masking, ONNX) is
> retired with Phase 5. Kept for history.

  - [x] ~~**Evaluation (per run, cell_6):** gain bar then loop bar; forgetting matrix; verdict printed~~
  - [x] ~~**Export (per run):** `best_model.pt` + `normalizer.json` + config stamp → Kaggle dataset (named `ur-<run>`); next run wires it as init + COMPLETE~~
  - [ ] Variable-count + cross-clip runs (reference input joins, 1058D pairs)
  - [ ] Product-side export (bake format; specified when Fabian's chain needs it)

---

## Phase 7: Local Ingestion & Integration Test (current form)

- [ ] **`scripts/ingest_ursula.py`**
  - [ ] Download `ur-<run>/` from Kaggle (`best_model.pt` + `normalizer.json`)
  - [ ] Verify SHA256 hash matches notebook output
  - [ ] Place weights + normalizer in `models/`
  - [ ] Smoke test: local PyTorch inference (529D → 31) matches the notebook's eval predictions on a fixture clip

- [ ] ~~`core/cluster_assigner.py`~~ (RETIRED with Phase 1 — no clusters, no one-hot)

- [ ] **`tests/test_ursula_inference.py`**
  - [ ] Load model, feed synthetic 529D input, verify output range (31 gains within ±24 dB)
  - [ ] Run model on real degraded audio pipeline, verify deterministic output
  - [ ] Assert inference completes under 50ms on CPU (one-shot forward pass)
  - [ ] Test: normalizer travels with the model (min/range/hz indices present and applied)

- [ ] `CHECKLIST.md` — Mark Phase 3 Ursula items as complete
- [ ] `CHECKLIST.md` — Verify Phase 3 → 4 gate: Kaggle training completes, models downloaded, SHA256 verified

---

## Quick Reference: File Map

| Step | Notebook / Script | Output Dataset |
|------|-------------------|----------------|
| Phase 1 | retired (clusters cut) | — |
| Phase 2–3 | per-run `cell_2–5.py` (audio, 529D, grid labels, dataset) | `data.npz` + shards (in-run; COMPLETE for next) |
| Phase 4–5 | retired (RL policy + Gym env) | — |
| Phase 6 | per-run `cell_6–8.py` (train, eval, autopsy, diagnostics) | `ur-<run>/` (`best_model.pt` + `normalizer.json`) |
| Phase 7 | `scripts/ingest_ursula.py` | `models/` (weights + normalizer) |
