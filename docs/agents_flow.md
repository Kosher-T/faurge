# Faurge Agentic Execution Flow (The Audio-to-Audio Match)

Current scope update: Faurge has **Live** and **Workbench** modes. This document
covers the Live audio-to-audio pipeline only. Optional offline Workbench tools
+ models and jobs are governed by `docs/prompts/ui-build-prompt-workbench.md`
and `docs/prompts/ui-build-prompt-modules-jobs.md`; no Workbench capability is
implied here. Current UI contract takes precedence over conflicting historical
notes below. No output standardization. Offline work can't cause Live dropout;
Live always wins.

This document describes the Faurge Live pipeline as it is meant to run end to end,
managed by the Fabian Orchestrator (`core/bake_orchestrator.py`). Fabian acts
as the logical integrator; the AI agents (Ursula and Genesis) stay stateless.
The engine bakes offline ("bake and sleep") and hands the finished result to
the live stream.

Unlike previous iterations, Faurge no longer uses text prompting. It is an
**audio-to-audio matching system**.

Reading guide: paragraphs tagged **[Now]** describe what runs today.
Paragraphs tagged **[Planned]** describe the target. Untagged text holds for
both. The training diary (`docs/ursula_training_plan.md`) and the metric
reference (`metrics.md`, `docs/grid_system.md`) carry the numbers; this doc
carries the shape.

The whole runtime fits in **200 MB and runs on CPU**. Ursula's trunk is under
1 MB at current width; nothing in this pipeline needs a GPU.

---

## Phase 1: Inputs & Metrics Extraction
The user provides two audio sources:
1. **Input Audio ($A_{in}$):** The "bad" recording (e.g., poor microphone, noisy room).
2. **Reference Audio ($A_{ref}$):** The target sound (e.g., a professional studio recording of a similar voice).

**[Planned]** Matching runs on (degraded, reference) pairs. **[Now]** Training
and validation run same-clip degraded-only; the reference input joins when
cross-clip training starts. The pair layout below is the target both sides
are converging on.

### Stereo Audio Pre-processing (Hybrid Mode)
If $A_{in}$ and $A_{ref}$ are stereo, Fabian splits them for channel-specific
work plus downmixed mono work:
1. **Channel Splitting**: $A_{in} \rightarrow \{A_{in}^L, A_{in}^R\}$ and
   $A_{ref} \rightarrow \{A_{ref}^L, A_{ref}^R\}$ for independent analysis.
2. **Mono Downmixing**: $A_{in} \rightarrow A_{in}^{mono}$ and
   $A_{ref} \rightarrow A_{ref}^{mono}$ for shared compression and acoustic work.
3. All models train mono. At inference the mono nets run once per channel.

### What Fabian extracts per clip
| Signal | Dims | Contents | Consumer |
|---|---|---|---|
| Ursula vector (529D) | 512 and 17 | LTAS 512 log-spaced (~5 Hz at 100 Hz / ~200 Hz at 10 kHz) and LUFS/Crest/ZCR and Tier-1 spectral 8 and band ratios 5 and RMS | Ursula |
| RMS envelope (10D) | 10 | RMS per 0.5 s window, no overlap, dBFS | Fabian compression/gain (cold logic) |
| CLAP embedding | 512 | Mono downmix only | Genesis **[Planned]** |
| Tier-2 room/mic metrics | 8 | RT60, DRR, C50, EDT, IACC, pre-delay, tail slope, phase linearity | Genesis **[Planned]** |

Normalization is per-dim min-max from the clean corpus (`normalizer.json`
travels with each model). The wider Tier-0 vocabulary (F0, formants, MFCC)
feeds Genesis, not Ursula's input.

---

## Phase 2: Specialist Triage (The Plugins)
Before triggering the AI agents, Fabian checks each channel's metrics for
damage that needs physical reconstruction first.
1. **The Specialists:** Fabian calls C++ DSP plugins when a channel trips a
   threshold:
    * **De-clipper:** high waveform peak saturation (L and R independently).
    * **De-noiser:** high noise floor / low SNR estimate; routes through
      DeepFilterNet (L and R independently).
    * **Exciter:** severe high-frequency roll-off (L and R independently).
2. **Clean State**: The result is a clean stereo signal
   $\{A_{clean}^L, A_{clean}^R\}$ and its downmix $A_{clean}^{mono}$.

---

## Phase 3: Ursula (EQ Matching)
Ursula closes the tonal gap between input and reference. Her jurisdiction is
EQ and nothing else: gain is `ΔLUFS` cold logic, compression comes from
Fabian's 10D-envelope logic, and nonlinear color (saturation, excitation)
belongs to Genesis. One network, one job. Voice clustering (the old K=8+1
labels) is cut from the input: the new training plan may remove the need
for it, and it can return if that changes.
1. **Inference Execution (target)**: Ursula runs once per channel on
   $(M_{clean}, M_{ref})$ and outputs **31 fixed
   band gains**, log-spaced 100 Hz–12 kHz (per-band Q joins later, making
   62 outputs). **[Now]** The net takes degraded-only 529D same-clip input
   and outputs the same 31 gains; the reference input arrives with
   cross-clip training.
2. **Render**: Fabian draws the smooth curve through the 31 gains (PCHIP
   interpolation: through every dot, no overshoot) and realizes it as FIR
   filtering in the bake; where the product needs biquads, the curve is fit
   to the 31-band cascade instead. **[Now]** Single-pass FIR render is the
   primary training gate (a composed 2-pass variant was tried and rejected:
   it damages even perfect starts; see `docs/grid_system.md`). Biquad
   peak-pick is the diagnostic.
3. **Application**: Fabian applies the per-channel corrections (dual mono,
   matching the asymmetric stereo strategy). Result: $A_{dsp}^L, A_{dsp}^R$.
   Training gates live in the diary: per-band gain ≤ 0.5 dB val-only,
   single-pass FIR closed-loop mean ≥ 60% closer (bar re-based against the
   measured true-label ceiling 67.5; the old 70 sat above perfection).

---

## Phase 4: Genesis (Full Linear Chain) - [Partial: trained lit2 slice offline 2026-10-23]
Genesis runs FIRST and closes the bulk of the gap: mic magnitude and phase +
room acoustics in one IR. Ursula follows on the residual (Phase 4b).

**What ships today** (steps 2–4 below, offline; steps 1 and 5+ still planned):
`agents/genesis.py` - a one-shot inverter of pair eye features → 19 knobs →
one mono IR (trained lit2 staged relay, `docs/lit2_staged.md`; weights packed
to `models/genesis/lit2-s4/`). `core/bake_orchestrator.py` - Fabian's offline
bake: load at 48 kHz → loudest-5 s window → declip triage (detection only,
C++ port pending) → genesis pass → mono IR convolved into BOTH channels →
processed.wav and ir.wav and bake.json report. `scripts/faurge_bake.py` CLI wraps
it; `scripts/bake_selftest.py` proves the whole path. Trained zone:
(clip, its own processed twin) pairs reproduce training behavior exactly;
cross-clip references are out of domain and move the shape away (−6…−17% LSD
on local voice pairs) - cross-clip pairs are a future training rung.
1. **Inference Execution**: Fabian downmixes raw $A_{in}$ to mono,
   takes its CLAP embedding plus the Tier-2 physical metrics, the 528D
   Ursula vectors, and the chain-delta features of both sides (the four
   eyes - see `docs/genesis.md` §2), and offers them to Genesis alongside
   $E_{ref}$. CLAP carries texture; Tier-2 carries geometry; 528D carries
   magnitude detail; chain-delta carries the linear difference directly.
2. **IR Synthesis**: Genesis synthesizes one custom mono impulse response
   ($IR_{mono}$) in a single forward pass.
3. **Convolution**: Fabian convolves $A_{dsp}^L$ and $A_{dsp}^R$ with the
   *same* $IR_{mono}$ so no phase split opens between channels. Result:
   $\{A_{prop}^L, A_{prop}^R\}$.

---

## Phase 5: The Reflection Loop
Fabian measures the *Proposed Audio* against the Reference and iterates.
1. **Evaluation**: Downmix $\{A_{prop}^L, A_{prop}^R\} \rightarrow
   A_{prop}^{mono}$; extract metrics and CLAP on mono, plus L/R metrics to
   watch balance converge.
2. **Similarity Check**: Distance between
   $\{M_{prop}^{mono}, E_{prop}^{mono}\}$ and
   $\{M_{ref}^{mono}, E_{ref}^{mono}\}$.
3. **The Loop**: Below threshold, Fabian re-queries per jurisdiction:
    * **EQ**: Ursula refines from the new proposal metrics (target form:
      $(M_{prop}, M_{ref})$; current form: $M_{prop}$ alone).
    * **Gain/compression**: Fabian recomputes from ΔLUFS and the fresh
      envelope. No network involved.
    * **Acoustics [Planned]**: Genesis refines the IR from the new CLAP pair.
4. **Re-Bake**: New parameters render, metrics re-extract, until the loop
   gate passes. The Ursula EQ loop is already validated closed-loop; the
   single-pass grid FIR loop (bar 60) is the current gate.

---

## Phase 6: Stereo Recombination & PipeWire Live Overwrite
Once Fabian accepts both channels:
1. Fabian recombines L and R into one stereo stream.
2. The finished DSP states and IRs push to the active PipeWire stream behind
   a 10 ms crossfade, so the swap lands without clicks.
