# Genesis today, in plain words

Written 30 Oct 2026 for a reader who has been away. No ML background assumed.
Every number here was measured by a script in this repo, not estimated.

## The 60-second version

Faurge is an audio tool. You give it a recording and a reference recording, and
it tries to make the first one sound like it went through the same microphone
and room as the second.

Genesis is the part that does the acoustic part of that job. It does not create
audio. It creates a **filter** (an impulse response, or IR) that is convolved
with your recording. Think of a very short reverb with a colour: it can tilt the
tone, add a few early echoes, and add a tail.

Right now Genesis is good at one thing: inverting a chain it has seen, when the
reference is a processed copy of the same performance. It is bad at its actual
job: when the reference is a *different* recording. The current training rung
exists to fix exactly that.

## What Genesis actually is

Three pieces, only one of which is learned.

1. **The eyes.** Plain Python that measures both clips and turns them into
   numbers. It measures 25 different things (spectral shape, differences
   between the two spectra, cepstra, zero-crossing rate, band ratios, lag).
   The shipped model keeps 12 of those 25 blocks, which comes to 596 numbers
   for one clip pair. No learning happens here.
2. **The brain.** A small neural network: 596 numbers in, two hidden layers of
   128, 19 numbers out, with a sigmoid on the end so every output sits between
   0 and 1. That is 96,571 weights, 380 KB on disk.
3. **The hands.** A fixed synthesiser written in NumPy. It reads the 19 numbers
   and builds the IR. It is the same code in training and at runtime, so the
   model cannot learn a setting the box cannot render.

The 19 numbers are not abstract. They are a mixing desk:

| Knobs | What they set |
|---|---|
| 6 | Tone shelves at 100, 250, 630, 1600, 4000, 9000 Hz, ±12 dB |
| 8 | Early echo taps at 0.5, 1, 2, 4, 8, 16, 32, 64 ms |
| 1 | Pre-delay, 0 to 50 ms |
| 2 | Exciter drive and mix (harmonic colour) |
| 1 | Tail level, off to -60 dB |
| 1 | Tail decay time, 50 ms to 1.6 s |

The resulting IR is short: typically about a tenth of a second of early
response, and up to 1.6 seconds when the tail is turned up. One IR goes into
both stereo channels, so the image cannot split.

This is worth saying because the older design documents describe a CLAP and
DDSP system. **The shipped model uses no CLAP and no DDSP.** It is a plain
feed-forward network reading physical measurements. `docs/genesis.md` Part 1
has a note about this; Part 2 still describes the old plan.

## The model in numbers

| | |
|---|---|
| Packed model | `models/genesis/lit2-s4/` (lit2, stage 4) |
| Training pairs | 5,000 (40 clean clips × 125 synthetic IRs) |
| Held-out pairs | 400 (20 held-out clips × 20 IRs: 10 reserved, 10 seen) |
| Epochs run / best epoch | 411 / 11 |
| Held error | **0.1223** |
| Baseline error (always predict the average) | 0.2902 |
| Error on IRs never seen in training | 0.1749 |
| Error on IRs seen in training | 0.0698 |
| Size | 380 KB of weights, 8.3 MB of training cache |

What "error 0.1223" means: every knob lives on a 0-to-1 scale, so the model is
off by about 12% of the range on average. The constant baseline, which always
predicts the average setting, is off by 29%. So the model is 2.4× better than
that baseline, which is a real result but not a small error.

The unseen/seen split matters. The model is 2.5× worse on IRs it never saw,
which is normal and acceptable. It means it learned a rule, not a list.

## What it can do today

**Invert a chain it knows.** Take a clip, run it through a known synthetic
chain, give Genesis both versions. It recovers the setting. On a controlled
local pair the spectral gap to the reference fell from 12.96 dB to 9.16 dB,
which is 29% of the gap closed. The runtime prediction matches the training
demo to 0.0001, so the shipped box and the trained net are the same thing.

**Run as a file-in, file-out tool.** `scripts/faurge_bake.py --in X --ref Y
--out DIR` loads both at 48 kHz, picks the loudest 5-second window, checks for
clipping, predicts 19 knobs, renders the IR, convolves it, and writes
`processed.wav`, `ir.wav` and `bake.json`. The self-test (`scripts/bake_selftest.py`)
covers the model, a synthetic bake, and the real corpus, and passes.

There is no app window and no live audio yet. The command line is the only way
to use it today.

## What it cannot do yet

**Cross-clip references.** This is the big one. If the reference is a different
recording (another voice, another take), the IR it builds makes the spectral
gap *worse*, not better:

| Pair | Gap before | Gap after |
|---|---|---|
| f1 → m5 (different voice) | 19.61 dB | 22.89 dB |
| f1 script 1 → f1 script 2 (same voice) | 20.77 dB | 23.03 dB |
| m2 → m5 (different voice) | 18.75 dB | 19.94 dB |
| *Controlled pair (same performance, known chain)* | *12.96 dB* | *9.16 dB* |

The italic row is what success looks like, and it is also the only kind of pair
the model trained on.

The reason is simple once stated: every training pair was "this performance,
and this same performance through a known chain". Nothing in training asked the
model to read a chain out of a recording whose content is different. The
same-voice row above is the proof: even when the voice matches, different
content reads as a different chain.

**Long reverb tails.** The tail level knob is learnable. The tail *time* knob
is not: it ends at 0.1609 error against a target spread (standard deviation) of
0.1917, and it never beat the constant baseline in four training stages. The
eyes' decay measurements stop at 200 ms, while these tails run 0.3 to 1.6
seconds. So the model can follow "more tail" but not "longer tail". A
long-window decay eye is the known fix, and it is not built.

**Loudness matching.** The level rides along with the tone fit, but Genesis
does not match loudness. That is Fabian's job by design.

## The cast around it

* **Fabian** (`core/bake_orchestrator.py`) is a plain Python script, not a
  model. He loads audio, picks the window, runs triage, calls Genesis, renders
  and scores. Fixed rules only.
* **Ursula** (`agents/ursula.py`) is the EQ specialist. She is **paused** since
  28 Sep 2026 (her best tonal error was 0.069 dB). Nothing in the current bake
  path uses her.
* **The DSP plugin suite** is seven C++ effects (EQ, compressor, de-esser,
  saturator, limiter, transient shaper, gain) plus three repair tools
  (declipper, denoiser, exciter). They are separate from Genesis and are not
  driven by it yet. Triage can *detect* clipping but does not repair it.
* **PipeWire** is not wired. There is no live path today. Genesis is an
  offline tool that reads files and writes files. The live crossfade is future
  work.
* **The packer** (`scripts/pack_genesis_scaler.py`) turns a Kaggle run's output
  folder into the four files the app loads. It rebuilds the feature scaler from
  the training cache and re-scores every held pair; if its number differs from
  the logged one by more than 0.0005, it refuses to write a model.

## The training environment

Training does not run on this machine. The PyTorch install here is CPU-only, so
a full run would crawl, and the local corpus is 12 clips from 4 voices (44.1 kHz
mono, 2 to 3 minutes each, 3 takes per voice). The full training corpus is the
DAPS dataset on Kaggle, and the model was trained there.

The notebooks live in `kaggle/genesis/`. One notebook equals one experiment,
written as plain `cell_1.py` … `cell_7.py` and built into an `.ipynb` by
`tools/cells_to_ipynb.py`, so the code is reviewable in git and the notebook
cannot drift from it.

`lit2_staged` is the rung that produced the shipped model. It ran in four
stages: 20 IRs, then 35, 65, 125. Each stage reused the previous stage's
weights, its feature cache, and its frozen keep list, and only paid for the new
IRs. That is why stage 4 took 85 minutes total while the training itself took
under a minute. The held error fell at every stage: 0.1709, 0.1636, 0.1367,
0.1223.

The cache is the expensive asset. Extracting features costs about 2 seconds per
pair; training a stage costs 0.2 to 0.6 minutes. That is why every rung carries
its cache forward and why the packer refuses to ship if the cache and the
weights disagree.

Locally there is a CPU-only venv (`local/venv`, Python 3.12.3, torch 2.5.1,
numpy 2.4.6, scipy 1.17.1, soundfile 0.14) used for the bake, the self-test, the
packer, and small smoke runs. There is also a 417 MB library of 1,194 real room
IRs in `bank_ir/`; the older fitting tools use it, the current model does not.

## The rung in flight: lit2_cross

This is the experiment meant to fix the cross-clip failure. It changes one
thing: **which pairs go into training**.

Everything else is frozen on purpose: the synthesiser, the eyes, the 12 kept
feature blocks, the network shape, the loss, the learning rate, the 125 IR
labels from stage 4. If the experiment works, it works because of the pair
composition, not because something else moved.

New pairs are built like this: take a clean clip, take a *different* clip
(other take, same voice or the other voice), convolve the second one with a
known IR, and train the model to recover that IR from the pair. Same-take pairs
are banned, because a shared recording session makes the problem easier than
production. The budget is 720 new training pairs and 240 held pairs, on top of
the 5,000 cached ones. A dry run against the real manifest confirmed 720 and
240 exactly, all 125 IRs touched, every pair distinct.

Three gates were fixed before training, so the result cannot be rationalised
afterwards:

1. **Mapping:** cross-pair error must beat both the no-op filter and the
   per-IR average.
2. **Shape:** on held cross pairs, the audio must land within 2 dB of the floor
   set by the true IR, and it must beat doing nothing.
3. **Drift:** same-clip error must not rise more than 0.03 above 0.1223.

Where it stands: the notebook is written, built, and smoke-tested end to end on
a tiny local roster, including the packer. That run proves the plumbing, not
the science. The only step left is the Kaggle run, which needs a human at the
keyboard because there are no Kaggle credentials on this machine. Stage 2 is
the one that matters; it warm-starts from the shipped stage-4 weights and
writes a folder that the packer can consume.

If it passes, the model gets packed as `models/genesis/lit2-cross/`, the app's
`MODEL_DIR` moves one line, and the four local probes get re-run. If it fails,
the useful finding is that difference-based features cannot read a chain across
different content, and the next rung should enrich the per-clip decay evidence
instead of adding more pair kinds.

## The next stage: lit3_xref (scaffolded, not run)

The next construction change is being scaffolded as `kaggle/genesis/lit3_xref/`
(notebook `lit3_xref.ipynb`, script-style cells, self-contained: synth + eyes
vendored, no repo needed on Kaggle). This sharpens the cross-clip fix; it is a
separate rung, `lit2_cross` is still un-run and untouched. **lit3 itself is
not being changed; `lit3-5` (below) builds on it.**

**This stage (current):** different-sourced audios. Input window and reference
window come from different recordings (never the same source; never A==B; same
voice only if it is another recording). The reference is convolved with ONE IR
drawn from the FULL roster, or with NOTHING at all (no-IR pair, ~10%). The IR
touches the REFERENCE ONLY. Target = the IR's 19 knobs; no-IR target = no
change. Every IR in the roster is used; full-roster coverage asserted.
Synthetic IR roster (125 + 10 reserved, same rules as lit2, own seed), or
s4's `ir_manifest.json` if attached. Keep list = s4's 12 blocks; 596→128→128→19
unchanged. Optional strict warm start from s4. "Make full use of all DAPS
clips": every `.wav` under `PRISTINE`. NOT frozen vs lit2-s4 this rung: pair
composition only. NOT packer-compatible. no-IR sanity printed + stored.

**On Kaggle it ran once** (DAPS-only, no disjoint held, `N_TRAIN_IRS=125`,
5400 IR + 600 no-IR, plain knob-MSE, `EPOCHS=3000`, `STRICT_LOSS` off, no
`nperseg` warnings after the `tail_slope` fix): held knob-MAE **0.0477** vs
const 0.2443, held IR-pairs 0.0521, no-IR 0.0083, **no-IR ~no-op 100%**, 135/135
IRs. **NOT a disjoint-held test.** `N_TRAIN_IRS` in lit3 = 125.

**Next stage (recorded, not built):** IRs on BOTH reference and input audio.

**Attach for Kaggle:** the DAPS dataset (`PRISTINE`; `rglob('*.wav')`, mono,
48 kHz); nothing else; optional s4. `kaggle/genesis/lit3_xref/README.md`.

## Next: lit3-5 (builds on lit3; lit3 is not changed)

Separate rung `kaggle/genesis/lit3-5/` (notebook `lit3-5.ipynb`, 7 cells,
round-trip OK, smoke-tested locally; **not run on Kaggle**). Same pairing +
clip effects + no-IR + knob targets + frozen eyes/synth/keep + 596→128→128→19 +
optional strict warm start + scaler-train-only as lit3, plus:

* **`N_TRAIN_IRS`=250** (more IRs; `PAIRS_PER_IR`, `MAX_TRAIN_SOURCES`,
  `HELD_EVAL_N`, `STAGE`; dataset size grows per stage).
* **HELD CLIPS CAN NEVER APPEAR IN TRAINING, under any pairing.** two disjoint
  pools checked on recording identity; asserted.
* **train = all DAPS + all VCTK** (`.wav`; `DAPS_ROOT`, `VCTK_ROOT`
  `.../wav48/p###/...`; not necessarily every clip); **held-out = exclusively
  LJSpeech** (`HELD_ROOT`, `.../wavs`, `LJ001-0001.wav`, 1 padded window;
  never trained). **short clips padded `numpy.zeros`.** no same-speaker
  restriction; different-sourced A≠B.
* **slightly stricter losses (`STRICT_LOSS`):** objective stays **knob-MSE**;
  NOT spectral/IR-waveform. weighted knob-MSE + no-IR no-op up-weighted +
  `tail_t60` up-weighted + lower patience + `MIN_PAIR_DIST` up. (uniform scale
  wouldn't change argmin; weighting does; not a spectral auxiliary term.)
* **no unseen-IR guarantee** (all IRs train); unseen-voice/clip holdout via
  disjoint LJSpeech. still **not packer-compatible.**
* scipy-safe `tail_slope` shadow (already in lit3).

**Memory (25 GB RAM / 20 GB disk).** Sources hold no audio; scan uses
`soundfile.info`; audio is read + sliced + zero-padded + released per pair;
only ~12k×610 float32 eye vectors + minor arrays accumulate. No corpus copy.
If still OOM, lower `PAIRS_PER_IR`, `N_TRAIN_IRS`, `WINDOWS_PER_TAKE`,
`MAX_TRAIN_SOURCES`, `HELD_EVAL_N`. (Corpus size no longer drives RAM; pairs
count does.)

**Attach for Kaggle:** DAPS + VCTK + LJSpeech; nothing else; optional s4.
`kaggle/genesis/lit3-5/README.md`. Outputs `STAGE_OUT`. **Next stage still
recorded:** IRs on both reference and input.

## Where everything lives

| Path | What it is |
|---|---|
| `models/genesis/lit2-s4/` | The shipped model: weights, keep list, scaler, meta |
| `agents/genesis.py` | Loads the model, builds the eyes, predicts knobs, renders the IR |
| `core/bake_orchestrator.py` | Fabian's offline bake |
| `scripts/faurge_bake.py` | The command-line bake |
| `scripts/bake_selftest.py` | End-to-end proof that the bake path lives |
| `scripts/pack_genesis_scaler.py` | Kaggle folder → packed model |
| `kaggle/genesis/lit2_staged/` | The four-stage relay that produced the shipped model |
| `kaggle/genesis/lit2_cross/` | The cross-clip rung, waiting on its Kaggle run |
| `docs/lit2_staged.md` | Numbers and lessons from the shipped rung |
| `docs/lit2_cross.md` | Design, gates, checklist, run recipe for the current rung |
| `docs/genesis.md` | Long design document; read Part 1 only, Part 2 is the old plan |

Recent work is not committed. That is deliberate: staging is left to you.

## Commands that work today

```
# bake a pair of files
./local/venv/bin/python scripts/faurge_bake.py \
  --in  ~/Music/audio-clips/f1_script1_cleanraw.wav \
  --ref ~/Music/audio-clips/m5_script1_cleanraw.wav \
  --out ~/.cache/faurge/bake
# this particular pair is the known cross-voice failure: the report will say
# 19.61 dB before, 22.89 dB after. bake_selftest's controlled pair is the
# positive case.

# prove the whole path still works
./local/venv/bin/python scripts/bake_selftest.py

# turn a Kaggle stage folder into a packed model
./local/venv/bin/python scripts/pack_genesis_scaler.py \
  --stage-dir ~/Downloads/<stage folder> --out-dir models/genesis/<name>
```

The venv matters: the system Python has no torch, so `python3` alone will fail
on anything that loads the model or the packer.

## Words used in this repo

* **IR (impulse response):** the filter. Convolve a recording with it and the
  recording takes on that mic/room colour. An IR is an EQ with phase and time.
* **Knob:** one of the 19 numbers the network outputs. All knobs are 0 to 1;
  the synthesiser maps them to real units.
* **Eye:** a feature extractor. "Eyes" see the audio, "hands" build the IR.
* **Rung:** one experiment in a ladder of experiments. `lit2_staged` and
  `lit2_cross` are rungs.
* **Stage:** one step inside a rung. The staged relay had stages 1 to 4,
  growing the IR set each time; `lit2_cross` has stage 1 (anchors only) and
  stage 2 (anchors plus cross pairs).
* **Held:** data the model never trained on. The only number worth trusting.
* **unseen IR:** a held IR whose label the model never saw. Harder than a
  held clip with a known IR.
* **MAE:** mean absolute error. Here, the average distance between predicted
  and true knob values, on the 0-to-1 scale.
* **LSD:** log-spectral distance in dB. A shape-only comparison of two audio
  windows, level removed. Lower is closer.
* **Bake:** one run of the offline pipeline on a pair of files.
* **Cache:** the extracted features, saved so a later stage does not pay the
  2 seconds per pair again.
* **Pack:** turn a training folder into the four files the app loads, after
  re-checking that the numbers still hold.

## Is staged training worth anything, or is it just so a human can watch?

Short answer: there is a real point, but not the one usually assumed. The
staged relay is not there just for human oversight. It is an engineering and
evidence device. It is not proven that a staged relay ends up with a *better
final model* than training once on everything. That comparison was never run.

"Staged training" here means two things. The `lit2_staged` relay is a chain of
four stages that grows the synthetic IR set (20 → 35 → 65 → 125) and
warm-starts each stage from the previous stage's best weights, reusing its
cached features and frozen keep list. The `lit2_cross` split is two stages,
but that is a *control*, not a curriculum: stage 1 trains on anchors only to
prove the warm start reproduces stage 4 before cross pairs are mixed in; stage
1 does not feed stage 2.

The training cell in `kaggle/genesis/lit2_staged/cell_6.py` says its own
point: "Stage N starts from stage N-1's best weights... and only has to learn
what the NEW IRs add." The eyes are frozen so the input width is identical and
inherited weights still mean something; the normalizer is recomputed from that
stage's full training set; held data never touches it. And it tracks numbers
per stage because "does it get easier or harder?" is the question the rung
exists to answer; a silent collapse is the failure to catch. Nothing waits on
a human to read it.

What it buys, no human required:

- **Checkpointed work.** Extraction is ~2 s/pair; stage N pays only for its
  new IRs, cache carries forward. Total extraction equals one-shot, but no
  stage can lose earlier work and a dead session costs one stage. On Kaggle
  with session limits this is how a ~3-hour job fits.
- **Bounded failure.** If a stage breaks you have the previous stage's weights
  + cache + keep list and rerun one stage. A one-shot run has nothing to fall
  back to. The relay is "the thing that can silently break," hence the asserts.
- **Automatic per-stage checks.** Eyes match, width matches or it re-initialises
  loudly, warm start is strict, scaler recomputes from train only, gate 1
  re-runs, metrics accumulate, packer re-scores everything at 0.0005.
- **A scaling curve as evidence.** The same fixed held set (400 pairs) is
  measured at every data size, so you can tell "more IRs helped" from "this set
  was easy"; one-shot gives one number.
- **A null control.** Stage 1 (anchors only) separates "did anything change?"
  from environment/code bugs before the treatment. Attribution, not curriculum.

What it does not buy:

- **A proven better final model.** No one trained a cold model on identical
  data and compared. "More IRs help" is data scaling, not staging. Warm start
  from 65 IRs *might* settle into a worse basin than random init on 125. Or
  not. No evidence. Best epoch staying at 11–19 also weakens the "warm start
  saves optimization" story. Staged model at 125 == cold-125 would mean staging
  was for diagnostics only.
- **Cheaper compute.** Staging costs slightly *more* total training (four runs
  vs one) and four times the gate runs. It does not save extraction.
- **Simplicity.** More code paths: STAGE_IN, cache merge, strict warm start,
  per-stage scaler, metrics accumulation. More artifacts.

What this repo's data actually shows (fixed 400-pair held set, `docs/lit2_staged.md`):

| stage | train IRs | pairs | epochs to best | held error |
|---|---|---|---|---|
| 1 | 20 | 800 | 19 | 0.1709 |
| 2 | 35 | 1400 | 11 | 0.1636 |
| 3 | 65 | 2600 | 12 | 0.1367 |
| 4 | 125 | 5000 | 11 | 0.1223 |

Every stage improved; error fell 28% stage 1→4; the constant baseline barely
moved (0.2841→0.2902) so the lead widened 1.6×→2.4×; gate 1 thinned
99.2%→94.3% at 125 IRs. And the notebook's own printed expectation was that
error would *rise* with more IRs; it did the opposite. Coverage beat
difficulty. Real evidence of a better curve; not a controlled test of staging
versus one-shot.

**The cheap control that would settle it.** On cached features (no
re-extraction; training is seconds-to-a-minute on CPU), same 400 held rows,
same seed/LR/batch/patience/scaler, vary only staging:
- **Relay:** cold stage 1 on first 20 IRs, warm-start on first 35/65/125.
- **Cold-125:** random init on the full 5,000-pair cache, identical budget.
- (Optional: cold models on nested 20/35/65 to separate data scaling from warm
  start.)
Three outcomes: cold-125 == relay → staging was for diagnostics; cold-125
worse → warm start/curriculum helps; cold-125 better → staging costs quality.
The repo currently does not know which.

Bottom line: staging here is mostly an engineering and evidence device. It buys
checkpointed extraction, contained failures, automatic checks, a fixed-test
scaling curve, and a "did anything change?" control. It is not required to
run, and it is not claimed to be required for the final score. The part that
would justify it for model quality, warm start plus curriculum beating
one-shot training on identical data, is exactly the part never measured.

## If you read only three things

1. This file, for the state.
2. `docs/lit2_cross.md`, for what is being tested right now and why.
3. `docs/lit2_staged.md`, for how the shipped model got its numbers.

The one sentence to keep: Genesis learned to undo a chain it was shown, on the
same performance, and the current rung is the first training attempt to teach
it to read a chain from a different performance.
