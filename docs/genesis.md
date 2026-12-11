# Agent 3: Genesis (The Generative Acoustic Engine)

## Part 1: Overview & Philosophy

### Core Philosophy: The Alchemist
Genesis is the acoustic architect, harmonic reconstructor, and spatial/environmental engine of the Ursula–Genesis agent dyad (directed by Fabian's deterministic orchestration). While Ursula handles linear tonal correction (EQ only) and Fabian drives levels and dynamics from fixed rules, Genesis handles the complex, non-linear matching of room acoustics, vocal texture, and physical environments.

Genesis is a **One-Shot Actuator**. When commanded by the Fabian orchestrator, she receives the latent fingerprints (CLAP embeddings) of both the current audio and the target reference, and mathematically synthesizes an Impulse Response (IR) to bridge the gap.

### Jurisdiction (re-cut 2026-09-28: Genesis is the pipeline MVP)
Genesis owns the ENTIRE linear chain — microphone magnitude response, phase/character, and room acoustics — in one synthesized IR. She runs FIRST and closes the bulk of the input→reference gap; Ursula fills only the residual. The old split (Ursula owns all magnitude, Genesis phase-only) is retired: magnitude and phase of one linear chain estimated in two models invites double-correction of the same bump, so one model owns the whole chain.
* **She DOES:** full-chain IR synthesis (mic magnitude + phase, reverb, space transfer, room simulation), harmonic synthesis for depleted high end (best-effort: nonlinear damage has no exact inverse; judged by ear-equivalent metrics, see `docs/dsp.md` Part 4), and diegetic/stylistic environmental projection.
* **She DOES NOT do:** residual EQ fine structure (Ursula's grid, on Genesis-processed audio), gain/compression/limiting/transients (Fabian's cold rules), or declipping/denoising (triage specialists). Magnitude belongs to Genesis even when Ursula could have EQ'd it: Ursula owns the residual around Genesis's IR, never the chain itself.

### Where Genesis is TODAY (trained slice, 2026-10-23)

The trained system is **lit2** (rungs: `docs/genesis.md` history below; current
record `docs/lit2_staged.md`). It is a one-shot inverter of pair eye features,
not a CLAP consumer: given the eye pipeline's physical blocks on a
(input window, aimed window) pair, it returns 19 knob values — tone ×6,
echo ×8, predelay, drive, mix, tail level, tail T60 — that the fixed synth box
(`kaggle/genesis/lit2_staged/00_paste.py`, same contract as
`tools/genesis_synth.py`) compiles into one mono IR.

* Trained: `kaggle/genesis/lit2_staged/` staged relay, stages 1–4, packed as
  `models/genesis/lit2-s4/` by `scripts/pack_genesis_scaler.py`
  (held knob MAE 0.1223 vs 0.2902 constant; unseen-IR 0.1749).
* Shipped offline (docs/agents_flow.md Phase 4 partial): `agents/genesis.py`
  (model box), `core/bake_orchestrator.py` (fabian bake), and
  `scripts/faurge_bake.py` (files-in/out CLI); self-test
  `scripts/bake_selftest.py`.
* Measured zone: pairs where the aim is a processed twin of the input behave
  exactly as trained (probe parity 0.0001). Cross-clip aims — a different
  voice or take as the reference — are OUTSIDE the inversion's training rule
  ((clip, its own rendered target) pairs only): they render plausible IRs that
  move the shape AWAY from the reference (LSD gap −6% to −17% on three local
  voice pairs). Closing that needs a cross-clip training rung
  ((clip_a, conv(clip_b, ir)) pairs) plus a residual tail eye for T60; the
  previous cross-voice poisoning postmortems (below) are the same finding, one
  level down.

---

## Part 2: Engineering Specification

### 1. Core Architecture (DDSP Synthesizer)
Genesis is built on a **DDSP (Differentiable Digital Signal Processing)** architecture. Unlike standard generative models, Genesis outputs *parameters* for a mathematical synthesizer rather than raw audio waveforms.

**The IR Generator:**
Genesis predicts 17 numbers in [0, 1] (6 tone knobs, 8 early echoes, start delay, exciter drive/mix — the full contract lives in `docs/genesis_synth_contract.md`, plain words, no ML jargon; **the trained lit2 box predicts 19**: tail level and tail T60 joined the contract at rung 2, see `docs/lit2_staged.md` and the current-state note above), which a fixed deterministic box compiles into the time-domain Impulse Response (`ir.wav`). One mono IR, convolved identically into left and right by Fabian so no phase split opens between channels. This approach is highly efficient, keeping high-fidelity spatial matching inside the 200 MB CPU runtime envelope. The net never outputs waveforms — only knobs; the box guarantees every knob setting is a physically plausible chain.

### 2. The Inputs — What Eyes She Needs
Genesis runs first, on the RAW input (no Ursula preprocessing — there is no Ursula output yet). Four eyes, each covering what the others can't see:

* **Input A (Texture, both sides):** 512D CLAP embeddings of input audio ($E_{dsp}$) and reference ($E_{ref}$). CLAP hears "boomy bedroom" vs "dead booth" the way ears do. Cost flag: LAION-Audio-630K embeddings on Kaggle are the heaviest input dependency — embeddings must be precomputed once per clip and cached (never re-extracted per epoch), or the data pipeline chokes on them.
  * **Fixed windows, always (probe verdict 2026-09-28):** variable-length audio gets chunked/cropped variably run to run (proven: identical input returned different-shaped hidden states across runs, same-clip cosine 0.90). Genesis takes the first 10 s window, always — which matches prod (Fabian's shadow buffer is 5 s). Probe (`kaggle/genesis/clap_probe.py`, `clap-htsat-unfused`, months-old weights load fine in 2 s on CUDA): 512D norm 1.0, deterministic on fixed windows (same-clip ×5 gap 0.000000, GPU and CPU), clean-vs-lowpassed gap 0.0325 vs zero noise. Fast (0.1 s per 184 s audio). All 73 dropout modules confirmed off; seeds fixed.
* **Input B (Room numbers):** Tier-2 physical metrics of both sides: RT60, DRR, C50, EDT, IACC, pre-delay, tail slope, phase linearity (`docs/agents_flow.md` Phase 1 table). Explicit geometry no embedding has to guess.
* **Input C (Magnitude detail):** the 528D Ursula vector of both sides (shared ruler, already extracted). LTAS 512 carries the fine magnitude shape; the 16 scalars carry brightness/noise/harmonic character. Magnitude-only — necessary, not sufficient.
* **Input D (Chain delta — the MVP eye):** features of the DIFFERENCE between sides, where the linear chain lives directly:
  - *Spectral-envelope delta:* 1/3-octave-smoothed log spectra, input vs reference, subtracted. Smoothing kills phoneme content (which lives in fine structure) and keeps the chain (which lives in broad shape) — the cheap version of what killed the pairing run.
  - *Cepstral distance:* low-quefrency cepstral coefficients of both sides plus their distance. Cepstrum separates source (voice) from filter (mic/room) by construction — the classic mic-chain feature.
  - *Group-delay stats:* mean/spread of group delay plus Tier-2 phase linearity. The only phase eyes in the set; LTAS and CLAP are both phase-blind.

Design rule: no eye may duplicate another (CLAP texture, Tier-2 geometry, 528D magnitude detail, chain-delta difference). If two eyes ever carry the same information, cut one — redundant inputs are how models learn to lean instead of read (see the pairing postmortem).

### 3. Processing Mechanics (One-Shot Execution)
1. Genesis receives $E_{dsp}$ and $E_{ref}$ from Fabian.
2. Her neural network calculates the exact harmonic amplitudes, frequency-dependent decay (T60), and early reflection patterns required to move the current audio's acoustic signature toward the reference.
3. The DDSP synthesizer compiles these parameters into a pristine `ir.wav` file.
4. In the reflection loop, Genesis sees the CLAP embedding of the newly convolved audio ($E_{prop}$), allowing her to refine the IR (e.g., "The last IR was too boomy, reducing low-end decay").

---

## Part 3: The Genesis Curriculum (IR-Capable Tasks)

Each task generates training data as: $X = (E_{dsp}, E_{ref})$, $Y = \text{target IR}$.

### Task 1: Acoustic Space Transfer (Room Swaps)
**Goal:** Map the acoustic reflections, pre-delay, and decay tail of a specific physical room onto a dry audio signal.
* **The Math:** Genesis generates an IR that simulates the geometry and material absorption of a target space (e.g., a wooden concert hall, a tiled bathroom, or a carpeted vocal booth).
* **Data Generation:**
    1. Take pristine vocal $V$, apply DSP simulation $\rightarrow A_{dsp} \rightarrow E_{dsp}$.
    2. Take $V$ through Resemble-Enhance $\rightarrow A_{ref}$, convolve with target IR (MIT dataset) $\rightarrow A_{ideal} \rightarrow E_{ref}$.
    3. Pair: $(E_{dsp}, E_{ref}) \rightarrow$ target IR.

### Task 2: Microphone Modeling & Timbral Profiling (MVP slice — build this first)
**Goal:** Apply the FULL chain character of high-end or specialized microphones to generic audio: magnitude response, phase shifts, proximity curves, capsule character. The old "magnitude stays Ursula's" constraint is retired with the jurisdiction re-cut — the short IR carries the whole mic, and Ursula later cleans the residual around it.
* **The Math:** Genesis generates a short IR (2048 samples or less) that acts as a complete character match for hardware capsules and transformers, magnitude AND phase by construction. Why first: short IRs are the easiest synthesis target, mic data (MicIRP × DAPS) synthesizes without limit, and mic matching is the product's core promise — room transfer (Task 1, 2-second tails) comes after.
* **Data Generation:**
    1. Take microphone IR from MicIRP dataset as target IR.
    2. Create pair via same DSP pipeline using DAPS pristine vocals (the current corpus).
    3. Pair: $(E_{dsp}, E_{ref}) \rightarrow$ microphone IR.

### Task 3: Harmonic Synthesis for Dead High End
**Goal:** Replace harmonics above ~8 kHz that clipping or cheap capsules destroyed. No exact inverse exists, so the target is plausible synthesis judged by ear-equivalent metrics (LTAS HF shape, ZCR, spectral flatness), never sample accuracy.
* **The Math:** Genesis drives the saturator (§dsp.md Part 4: drive, mix, type, pre/post filtering) from the CLAP pair plus Tier-2 metrics, stereo-linked so both channels share one distortion character.
* **Data Generation:**
    1. Take DAPS pristine vocal $V$, lowpass/degrade the top octave to make $A_{dsp}$.
    2. Pair $(E_{dsp}, E_{ref})$ with the full-bandwidth $V$ as the target character.
    3. Loss on ear-equivalent HF metrics between saturated output and $V$, plus the standard CLAP + multi-scale spectral terms.

### Task 4: Diegetic Environmental Projection (Stylistic Convolution)
**Goal:** Place the audio within specific, stylized physical objects or LTI transmission systems.
* **The Math:** Genesis outputs an IR that heavily filters the audio while adding the specific metallic/plastic resonance of the target container.
* **Data Generation:**
    1. Construct a synthetic IR (bandpass + short resonant tail) or source from IR libraries.
    2. Create pair via same DSP pipeline.
    3. Pair: $(E_{dsp}, E_{ref}) \rightarrow$ diegetic IR.

---

## Part 4: Cloud Training Methodology (The Acoustic Sandbox)

Genesis is trained in the cloud to understand the relationship between CLAP embedding distances and acoustic transformations.

### 1. Training Data Format
Each sample is a triple:
* **X:** `(E_dsp, E_ref)`, CLAP embeddings of the DSP'd audio and the idealized reference.
* **Y:** The target `IR` waveform that, when convolved with $A_{dsp}$, produces audio matching $E_{ref}$.

### Literacy-1 (scaffolded 2026-09-28, `kaggle/genesis/literacy1/`, NO gates)
One IR (dull cheap-mic preset, 17 knobs chosen by hand), 3 raw + 3 ref 5 s
DAPS clips → 9 cross pairs, all sharing the exact knob labels. Eyes: CLAP
pair (cached) + 528D pair + envelope-delta 32 + ceps 27 + group-delay 4 =
2143D in; tiny 128-wide net; knob-MSE; ~300 epochs. Proves the path
(features→knobs→synth→sound), not the mapping. Synth box:
`tools/genesis_synth.py` (flat knobs = identity to 5e-14, verified).
Run 1 (2026-09-28): knob MAE 0.0003 (tone to 0.01 dB) — path proven. Lesson:
resynthesis comparison must align first (xcorr lag): knob errors of 1e-4
shift the IR by samples, and raw sample-wise deviation explodes (0.578 on a
2-sample shift). Aligned compare added to cell_6 (verified: late/early/exact
all resolve to ≤8e-6). Caveat recorded: all 9 pairs shared one label, so a
constant output scores — run 1 proves plumbing, not reading.
Run 2 (`kaggle/genesis/run2/`, scaffolded): two presets far apart
(dull cheap-mic + bright open-back), 18 train pairs + 2 held-out pairs from
disjoint voices, train-only normalizer, same net/loss. Cell_6 prints the
mean-label constant baseline alongside — rejoicing takes held-out far below
constant on knobs AND audio. Run 2 inherits the literacy weights
(PRETRAINED_MODEL_PATH, strict load, same shapes): dull is rehearsed in
half of every batch, so transfer warms the start without a forgetting
mechanism — per-IR split in cell_6 watches for anchoring.
Run 2 verdict (2026-09-28): NOT rejoicing. Train 0.0000 both IRs (memorized);
held-out knob MAE 0.0334 vs constant 0.0588 (better, same order — features
carry something); held-out resynthesis dull 2.88e-01 (lag −7, WORSE than
constant 2.75e-01) / bright 5.75e-02 (lag −5, beats constant 1.58e-01).
Reading: partial — knob direction transfers halfway, audio doesn't; lags of
5–7 samples say timing knobs misread on unseen voices. More epochs cannot
help (train loss 0.000000 at lr=0 — converged; extra epochs only memorize
harder). Change 2026-09-28: held-out pairs are now the VALIDATION set
(best checkpoint picked on unseen voices, not train). First validation run
STARVED at 2 pairs: early stop at 528 on noise, lags −59/−74, held-out knob
0.0396 — inconclusive, not failed (2 pairs can't select; the memorized model
scored better). Fix: held-out grown to 8 pairs (2 dsp × 2 ref takes from the
same 2 held-out voices — still disjoint, no train voices lost). Selection-
bias caveat stands — split val/test once more voices arrive.
8-pair verdict (2026-09-28): memorization signature CONFIRMED. Train 0.0007;
held-out knob 0.0508 vs constant 0.0588 (near-constant = memorization per our
own bins); lags −47..−115 (1–2.4 ms), varying BY PAIR not by IR. Reading:
cross-voice pairs poison the delta eyes with voice mismatch (envelope, ceps,
CLAP all carry who is speaking louder than what chain they speak through) —
the pairing rung-2 failure again, one level up at the feature level.
Rebuilt same-voice (rung 1, 2026-09-28): per voice 2 dsp + 2 ref windows from
DISJOINT TAKE SETS (first-half takes vs second-half takes — same-take
pairings banned: shared session/channel flatters deltas with no prod
transfer, where input and reference are different recordings; needs ≥2
takes per voice, refuses loudly otherwise). Rerun under the new rule gave
BIT-IDENTICAL numbers (0.0146, same lags) — correct, not stale: at 4–5
takes per voice both selection rules pick the same windows (verified by
sim), so the old run was already take-disjoint in practice. Two conclusions:
corpus voices hold 4–5 takes (rich — headroom for more windows later), and
the rung-1 partial verdict stands double-confirmed. The assert stays as a
permanent guard regardless;
2 IRs × 8 voices × 4 = 64 train, 2 × 2 × 4 = 16 held-out, voices disjoint.
Normalizer train-only, validation = held-out, constant baseline + new
voice-spread diagnostic (same IR across voices — small means voice cancels).
Verdict bins: pass rung 1 + fail cross-voice later = voice mismatch was the
poison; fail here too = eyes broken, redesign features.
Bank-1-staged (`kaggle/genesis/bank1_staged/`, scaffolded 2026-09-28, run2
FROZEN): 43 fitted bank IRs (FRC 7 + Kings 11 + 25 presets, knob-fits via
tools/fit_knobs.py, gate ≤3.0 dB, stages ordered easy→hard by residual) in
6 stages (2, 3, 5, 8, 12, 17 — add 1, 2, 3, 4, 5; anchors only where 10%
rounds ≥1: S4:1, S5:1, S6:2). Same-clip pairs (6 train + 2 held-out clips
× stage IRs = 282 train + 94 held-out). Sequential fine-tune, forgetting
matrix enforced (drift 0.05), no stage gain bars (first of kind). Labels:
fitted_stages.json (15 KB, upload alongside notebook). S1's 2 IRs are
near-flat (residual 0.01–0.02) — machinery shakedown, learning starts S2.
Bank-2-audio (`kaggle/genesis/bank2_audio/`, scaffolded 2026-09-28, revised same day):
audio-side loss fine-tune from the bank-1 frontier (same shapes) — L =
(1 − CLAPcos) + MSS over [512, 1024, 2048], through the differentiable torch
twin (`tools/genesis_synth_torch.py`: scipy-exact PCHIP verified 1e-10,
continuous phase-ramp delay, flat-identity twin-checked at launch). Same 43
IRs, more clips (12+4 over 16 voices: 516 train + 172 held-out), single
joint phase. Fitted knobs exit training (labels were scaffolding); TRUE bank
IRs (.npy, new small dataset) make ideal audio. Best = held-out AUDIO loss.
NaN watch (2026-09-28): first audio-loss attempt returned NaN from epoch 1
with zero localization. Answer is instrumentation, not guessing: cell_5 now
finite-checks all npz arrays at load (data-side poison, e.g. degenerate
group-delay frames, reports counts), runs a named pre-train smoke
(knobs→synth→convolve→ideal→MSS, first non-finite stage prints its name),
and trips loudly on the first non-finite training loss instead of burning
hours blind.
Revision: MSS-ONLY training — the CLAP processor's tensor→numpy boundary
cannot carry gradients on any device (hard wall found at first train attempt,
not a bug), so CLAP cosine is diagnostic only. Torch-mel reimplementation
(bit-exact log-mel in torch → get_audio_features(input_features=...)) is the
follow-up IF MSS plateaus with texture errors remaining.
Bank-1 verdict (2026-09-28): FORGETTING TRIPPED as designed — anchors failed.
Per-stage bests descend cleanly (S1 0.000003 → S6 0.009518; S5/S6 plateau on
the hardest, noisiest fits), but every frontier forgets the old: final row
S1 0.032 / S2 0.044 / S3 0.056 / S4 0.063 / S5 0.082 vs S6 0.0095; S3/S4/S5
drift trips 0.05. Frontier eval: only S6 clears constant (0.0095/0.0123 vs
0.0855, ~7×); S1–S3 LOSE to constant (S1: 0.032 vs 0.000321 — mean of two
near-flat labels is nearly perfect, forgotten model 100× worse).
Resynthesis max-devs 0.8–1.0 everywhere, lags all [0] (wrong shapes, not
shifts). Mechanism: 1–2 anchor IRs per late stage cannot hold 5–17 old ones;
each stage memorizes its own set (S5/S6 plateaus also smell label noise —
worst fits 2.89 dB — and possible capacity strain at 12–17 IRs). Corpus
bonus: 20 voices exist (6 train + 2 held used — 12 spare for scaling).
Next (the promised measured response): rehearsal rises — per-stage training
goes cumulative (282 pairs total, trivial), forgetting matrix stays as
monitor. If cumulative holds all stages, rehearsal was the whole story; if
S5/S6 still plateau, it's capacity or label noise → width or audio-loss.
Rerun wired 2026-09-28 (cell_5 trains cumulative S1 12 → S6 282).
Cumulative verdict (2026-09-28): FORGETTING CURED — final row S1 0.0001 /
S2 0.000007 / S3 0.0019 / S4 0.00002 / S5 0.0005 / S6 0.0013, every stage
within drift. Rehearsal was the whole story. New split: S4–S6 BEAT constant
9–20× on held-out (0.0073/0.0058/0.0043 vs 0.064/0.088/0.086); S1–S3 LOSE
to constant (easy near-flat IRs — mean-label is nearly perfect there, model
overfits noise around it). But resynthesis still far everywhere (max-devs
0.28–1.0, lags [0] = wrong shapes): small knob errors concentrate on
high-leverage tone knobs (0.06 knob-err ≈ 1.4 dB shape-err), which knob-MSE
prices equally with harmless echo-knob errors. Next fork: audio-side loss
(or leverage-weighted knob loss) — aim gradient at what the sound punishes.
Rerun (15000/300, 2026-09-28): forgetting still clean (final row ≤0.0023
everywhere); S4–S6 beat constant 10–20×, S1–S3 lose/tie — same split.
Cliffs explained: S2/S3/S4 cliff (40× after 100+ flat epochs) while S6,
the only stage exceeding one batch/epoch (282 pairs vs BATCH_SIZE 256),
descends smoothly with no cliff. Deterministic full-batch saddle escapes,
proven memorization events: S2's cliff lands held-out LOSING to constant
(0.0183 vs 0.0085), S3's barely beating it (0.0194 vs 0.0229). Fool's gold,
twice. Corollary: real minibatches (batch < stage size) may regularize —
worth trying before anything structural.
Batch-32 rerun (2026-09-28): HELD-OUT 2–3× BETTER across S4–S6 (0.0025 /
0.0028 / 0.0033 vs 0.0073 / 0.0058 / 0.0043; constant beaten 10–31×).
Forgetting clean and tighter. Cliffs persist (S4/S5) but LAND WELL this
time — so cliffs aren't inherently fool's gold: on tiny data (S2/S3) they're
memorization events, on real data (S4/S5) genuine learning events. Refined
rule: judge every cliff by held-out, never by shape. Resynthesis medians
improved (0.03–0.21 vs 0.13–0.53) but max-devs still 0.1–0.67, far from
1e-3 — knob-equality remains the binding constraint (audio-loss fork).
Rung-1 verdict (2026-09-28): PARTIAL — voice mismatch confirmed as major
poison, mapping still short. Train 0.0020 both; voice spread train
0.0003-0.0004 (voice cancels where learned); held knob 0.0146 vs constant
0.0588 (4× — better than cross-voice 0.0508, not «); held spread
0.010-0.015 (30–40× train — unseen voices still steer predictions);
resynthesis devs 0.03–0.15, lags −2..−14 (10× better than cross-voice
−47..−115, still far from ~1e-3). Reading: same-voice cancellation works
where trained but doesn't extend to new voices — 8 train voices don't cover
voice variation, and knob-MSE treats all knobs equal while audio punishes
timing knobs hardest. Next: audio-side loss fine-tune from this model
(optimizes resynthesis directly — the designed run-3 step), plus more
takes per voice if the corpus holds them.

#### THE RULER WAS BROKEN — read every prior "resynthesis far" verdict with this (audited 2026-10-06)

Two measurement defects surfaced while building the staged walk-up. Both are
about the INSTRUMENT, not the model, and both change how the verdicts above
should be read.

1. **The sample-wise ruler has a hard floor, and it is not 1e-3.** Feeding the
   *fitted* knobs — the best 17 knobs this box can do for each IR, straight out
   of `tools/fit_knobs.py` — through `align_dev` against the TRUE wave gives a
   **median max-dev of 0.891** across all 43 bank IRs (range 0.003–1.328). The
   error sits at samples 0–4: the box's fixed 1023-tap linear-phase body
   (21 ms) cannot reproduce a sharp-attack measured IR, so no model ever can.
   Every verdict above that read raw dev against ~1e-3 ("max-devs 0.28–1.0
   everywhere", "wrong shapes, not shifts") was reading an unreachable bar.
   Only the OneKnob family (smooth, long, box-shaped filters) and FRC HD-558
   (floor 0.070) reproduce sample-wise at all.

2. **For weak targets, doing nothing beats the box.** Define the audio *prize*
   = MSS(identity audio) − MSS(fitted-knob audio). Positive means the box's
   best knobs are a closer match than no IR at all. Measured **NEGATIVE** for
   the OneKnob family (Filter/Louder/Pressure/Wetter), Phase Maximizer and FRC
   HD-595 Flat — the box's own 21 ms body smearing costs more than those
   targets' coloration, so an audio loss would *correctly* train them toward
   identity. They are unlearnable **by this objective, by measurement**. Most
   likely why bank-1 stages 1–4 looked stubborn against an audio objective: the
   objective was right, the targets were wrong for it.

Consequences, now enforced in code: the achievable floor `MSS(fitted knobs)` is
computed per stage per split and printed beside the no-op bar; the sample-wise
floor is printed and treated as context, never a gate; and an IR with a
negative prize is refused at build time (cell_3 pre-flight, one clip, ~0.2 s)
rather than after the extractor and the CLAP pass.

#### OPEN THREAD #1 CLOSED — the stage-1 NaN was a synth bug, not a data or setup problem (2026-10-06)

Stage 1 died at **epoch 357**, loss 0.8815 → 0.8640 on its way down, knobs
healthy and finite. Reproduced locally on CPU torch (it died at epoch 131
there) and localized with `torch.autograd.set_detect_anomaly`. **TWO
independent defects in the box, both about boundedness:**

1. **Unbounded tone curve.** The curve is a cubic through 6 points spanning
   100 Hz–9 kHz but is sampled from 20 Hz to 20 kHz, so outside the knob range
   it is an edge-cubic extrapolation — and that is unbounded. Measured over
   4,064 knob sets it reached **|167 dB| from a ±12 dB knob setting**, which
   already violated the contract's own "smooth, downhill everywhere" rule. The
   numpy twin survived by sampling the curve once; the torch twin runs a
   SECOND interpolation pass over the curve (`dense_f` → `resp_f`, whose grid
   runs to 24 kHz) and overshot 167 dB to 1e37 = `+inf`.

2. **Singular reciprocal in the BACKWARD.** Where a secant is exactly 0 — any
   two adjacent tone values equal, *including the all-flat case* — `whmean` is
   ±inf. The forward is fine (`1/inf = 0` is the correct tangent). The
   derivative of the reciprocal is `-1/whmean²`, and autograd multiplies that
   by the zero arriving from the *unselected* `torch.where` branch: `0 * inf =
   NaN`. The old comment there claimed "fp inf, never nan" — true of the
   forward, and the backward was never checked. A second instance sat one level
   up, where opposite-signed secants cancel `whmean` to ~0.

Fixed in BOTH twins: curve hard-clamped to `CURVE_CLAMP_DB = 18.0` dB (1.5× the
±12 dB knob range), `resp_f` clamped into the curve's domain, and both
reciprocals floored (`_MK_FLOOR`, `_WH_FLOOR`, sign-preserving so a 0 floor does
not pin the sign). **The clamp is measured non-binding**: re-fitting under caps
of 18/36/60/120 dB gives identical results, and the stage IR's fit is bit-for-bit
as good as before the fix — dev floor **0.337** and residual **2.44 dB**, both
exactly the pre-fix numbers, with the existing fitted labels still optimal
(0.5059 vs 0.5063 refit). No label regeneration needed.

Result: 3,000 epochs clean, loss 1.85 → 0.619 and settled.

**The lesson that cost the most: every existing check was forward-only.** The
numpy `__main__` self-tests check values; the scaffold's twin-check checked
flat identity; a hand-picked gradient probe over four tone shapes also passed —
with all tone values equal the curve is constant and the gradient is *exactly*
zero, so it tested nothing. Only a **64-point tone-corner sweep** catches it:
16 of 64 corners render non-finite on the pre-fix twin, 0 after. Proved by
reverting all four edits and confirming the guard fires. `tools/synth_selftest.py`
is new and sweeps 4,128 knob sets (and skips loudly, rather than passing, when
torch is absent); cell 6's `twin_check` now runs the corner sweep. A guard that
has never been seen to fire is not a guard — wire the negative test.

**STAGED WALK-UP (scaffolded 2026-10-06, `kaggle/genesis/staged/`, ONE notebook,
8 cells, both stages sequential, stage 2 inheriting stage 1's `best_model.pt`):**
cells 2–6 are machinery defined once (corpus + voice/pitch guards, IR + floors,
the four eyes verbatim, pair building, the shared audio-loss trainer); cell 7 is
stage 1, cell 8 is stage 2. The 2143D eyes are never edited between stages —
that is what makes strict=True inheritance work and keeps the data the only
variable.

* **Stage 1 — one voice, one clip, one IR** (1 pair, no held-out). Holds
  everything still so the only claim left is that the audio path trains, and it
  is the cheapest place to kill open thread #1 (bank-2's NaN): one pair, one
  batch/epoch, every pipeline stage behind a named assert. Verdict is "did MSS
  move off the inherited level toward the measured floor", never zero.
* **Stage 2 — three voices (male + female train, unseen female held), 60 clips,
  the SAME IR.** Asks the one question stage 1 structurally cannot: with the
  chain fixed, does the answer move when the voice changes? Verdict is a
  DISPERSION claim — content spread (clip-to-clip wobble inside one voice) is
  the noise floor; voice gap and held-out drift are read against it; the
  held-minus-train MSS gap is adjusted by the fitted-knob gap so the two voices'
  differing difficulty is not charged to the model.
* **Neither stage can prove Genesis maps an IR.** One IR = one label = constant
  output optimal. Both cells' verdict blocks say so. IR variety returns in stage
  3, where the constant finally has something to lose.

Stage target: `The Kings Microphones - King George VI - Natural.irs` — chosen by
the measurements above, not by taste. Mic-domain (MVP jurisdiction), fitted
residual **2.44 dB** (largest real shape signal of any usable IR), **lowest**
sample-wise floor among IRs with positive prize (**0.337**), prize **+0.186**
(no-op 0.723 → achievable 0.537 on the probe). Rejected as targets: the OneKnob
family, Phase Maximizer, FRC HD-595 Flat (negative prize).

Lessons the staged build added, every one guard-tested:
* **`load_middle_5s` returns the SAME five seconds every call.** Asking it 20
  times yields one clip twenty times — stage 2 would have measured
  voice-invariance against a single frozen utterance. Clips now come from the
  full cross-product of takes × offsets, offset count scaled to fill the
  request, plus three guards (cross-product large enough; windows at least one
  clip apart, so overlapping windows cannot masquerade as distinct; resulting
  arrays actually differ).
* **A per-call-reseeded voice picker returned the same voice twice** for stage
  2's two female requests — the held-out split would have silently become a copy
  of train. The picker is now seeded per *tag* and pops without replacement.
* **Do not verify the DAPS gender prefix acoustically.** An earlier version of
  cell 2 estimated median F0 per voice and asserted the prefix agreed with it;
  it aborted the run on voice `m8` reading 394 Hz — the autocorrelation locking
  onto a harmonic, not a mislabelled speaker. The prefix IS the convention ('m'
  male, 'f' female). A guard that cries wolf on a correct corpus is worse than
  no guard, and it costs a run every time a high-pitched male voice shows up.
* **Held-out rows legitimately fall outside a train-only min/max normalizer**
  (two-voice train, unseen third voice). Reported, never clipped — clipping
  would normalize away the exact difference stage 2 exists to measure.
* **An unlearnable IR must die before the expensive cells**, so the prize assert
  runs as a cell_3 pre-flight on one clip instead of first inside cell_5.
* Both synth twins agree on `TONE_TAPS = 1023` and `LATENCY = 511`, so pasting
  them in either order is safe even though `LATENCY` is unsuffixed in both.


### 2. Data Generation Pipeline (Kaggle, `kaggle/genesis/`)
0. **IR bank (BUILT 2026-09-28, local `bank_ir/` — git-ignored, upload to Kaggle as a dataset):** 1,193 files from the local collection, all canonicalized to 48 kHz mono float32 peak-normalized `.npy` + `manifest.json` by `tools/ir_bank.py`. Mix: 743 native 48 kHz, 448 resampled 44.1→48 kHz, 2 from 96 kHz; 925 stereo, 268 quad (downmixed by mean — true-stereo cross channels get smeared, revisit if rooms ever need exactness); 850 float32 + 343 int24 sources. Lengths 0.01–6.67 s (median 1.59 s); 347 files under 0.3 s (gear/preset-sized — the MVP pool); 7 FRC headphone-correction + 11 Kings Microphones files (closest to mic modeling). Format solved: Sony `.irs` = standard WAV body (RIFF + fmt + bext + Sony `junk` chunk + data), usually 24-bit stereo 48 kHz — parsed by chunk walk, never by guessed offsets (`tools/ir_inspect.py` diagnosed it; note its winner skips up to ~300 bytes past the true attack, fine for scouting, never for building).
1. Take a pristine vocal clip $V$ as $A_{dsp}$ directly (Genesis runs FIRST — no Ursula preprocessing exists yet; the old "DSP simulator mimicking Ursula's output" step is retired with the order flip).
2. Run $V$ through Resemble-Enhance for idealized fidelity $\rightarrow A_{ref}$.
3. Pick a target IR from the MIT/MicIRP pool and convolve with $A_{ref} \rightarrow A_{ideal}$ (the "ground truth" audio).
4. Extract CLAP embeddings: $E_{dsp} = \text{CLAP}(A_{dsp})$, $E_{ref} = \text{CLAP}(A_{ideal})$.
5. Pack as: `{dsp_audio, ideal_audio, dsp_clap, ideal_clap, target_ir}` in int16 format.

### 3. Training Loop (per sample)
1. Genesis receives $(E_{dsp}, E_{ref})$ and outputs a predicted IR ($\hat{IR}$).
2. $A_{dsp}$ is convolved with $\hat{IR}$ to produce the proposed audio ($A_{prop}$).
3. Loss is computed on $A_{prop}$ vs $A_{ideal}$: NOT directly on the IR (phase alignment makes direct IR regression intractable).
4. Gradients flow back through the DDSP synthesizer and the differentiable convolution.

### 4. Loss Function
$$L = 1 - \text{CosineSimilarity}(E_{prop}, E_{ref}) + L_{MSS}$$
Where $E_{prop} = \text{CLAP}(A_{prop})$ and $L_{MSS}$ is Multi-Scale Spectral Loss to ensure harmonic integrity.

---

## Part 5: Storage & Output Formatting

### 1. Raw Outputs (`ir`)
Genesis outputs a literal `.wav` file containing the Impulse Response (`ir`) or 1D/2D Tensors representing the Impulse Response curve (16-bit float, 1024–96000 samples depending on reverb length). Fabian then uses a C++ convolver to apply this IR to the live audio stream.

### 2. Dataset Format
Each batch file contains:
* `dsp_audio` (int16 waveform): Ursula's simulated output.
* `ideal_audio` (int16 waveform): reference convolved with target IR.
* `dsp_clap` (float32 512D): CLAP embedding of $A_{dsp}$.
* `ideal_clap` (float32 512D): CLAP embedding of $A_{ideal}$.
* `target_ir` (int16 waveform): ground truth IR.

### 3. Storage Optimization
Training datasets store the target IRs directly alongside CLAP embeddings, avoiding duplicated audio storage.