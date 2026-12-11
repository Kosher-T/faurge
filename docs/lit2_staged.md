# LIT2 staged relay — eyes-and-hands on a growing IR set

Notebook: `kaggle/genesis/lit2_staged/lit2_staged.ipynb` (8 cells)
Local runner: `local/lit2/run_staged.py <stage> [cpv] [hcpv] [epochs]`
Controls: `STAGE` and `STAGE_IN` (previous stage's output folder). Nothing else.

## Status: GREEN — stage 4/4, relay complete

Stage 4 (125 train IRs, 5000 pairs): held knob MAE **0.1223** vs constant
**0.2902** (**2.4x**), unseen-IR **0.1749** vs seen-IR **0.0698**, gate 1
94.3% LOO with 4/125 ambiguous against a budget of 12. Every stage improved on
the previous one while epochs-to-best stayed at 11-19, which is the pattern the
relay exists to produce.

## Stage trend

| stage | train IRs | pairs | epochs | best@ | held MAE | unseen-IR | seen-IR | warm |
|---|---|---|---|---|---|---|---|---|
| 1 | 20 | 800 | 419 | 19 | 0.1709 | 0.2623 | 0.0795 | no |
| 2 | 35 | 1400 | 411 | 11 | 0.1636 | 0.2529 | 0.0742 | yes |
| 3 | 65 | 2600 | 412 | 12 | 0.1367 | 0.2035 | 0.0698 | yes |
| 4 | 125 | 5000 | 411 | 11 | 0.1223 | 0.1749 | 0.0698 | yes |

Held MAE fell at every stage. The notebook's own note said knob MAE should
rise as IRs multiply because the mapping gets harder; the data says the
opposite in this range. More IR variance gave the mapping more support, and
held error dropped 28% from stage 1 to stage 4 while seen error bottomed out
at 0.0698. The correct reading is that the apparent "difficulty" of more IRs
was outweighed by coverage.

The gap line is `seen/unseen`: 0.29, 0.29, 0.34, 0.40. It rises because
unseen keeps falling while seen is flat, so as a ratio of errors the model is
now 2.5x worse on unseen IRs (was 3.4x). Not a regression.

Constant baseline drifted only slightly across stages (0.2841 → 0.2902) since
the label mean stayed put while counts grew; the model's margin over it widened
from 1.6x to 2.4x.

## Gate 1 thins at 125 IRs, as expected

LOO identity: 99.2% (stage 1) → 99.1% → 97.4% → 94.3%. Stage 4's four
systematic misreads are all near-neighbours in knob space:

- `s4_33` → `s4_50` (margin −0.180)
- `s3_27` → `s4_03` (margin −0.077)
- `s2_07` → `s4_50` (margin −0.054)
- `s4_57` → `s2_09` (margin −0.006)

The closest knob-space pair across all 135 IRs is 0.350, against a 0.15 floor,
so labels are still distinct. The budget scales with count (12 at 125), and 4
used. Density 125 is where the first real label collisions appear; if the next
rung pushes IR count further, this gate is the one that will speak first.

## Tails: level rides along, T60 does not

Per-knob held MAE against each axis's own target std:

| knob | s1 | s2 | s3 | s4 | std |
|---|---|---|---|---|---|
| tail_lvl | 0.2003 | 0.1970 | 0.1706 | 0.1462 | 0.3411 |
| tail_t60 | 0.1648 | 0.1565 | 0.1672 | 0.1609 | 0.1917 |

`tail_lvl` improves every stage and ends at 0.43x its std, the same rate as the
tone axes. `tail_t60` never leaves the constant baseline in four stages. This
matches the structural finding from the probe: the kept feature blocks see tail
energy (ceps/mfcc/ltas move strongly between −20 dB and −6 dB of the tail), but
no block measures decay time. The frozen decay profiler's windows end at 200 ms
(RT60 fit 10-150 ms, EDT 5-50 ms, C50 0-50 vs 50-200 ms) while these tails run
0.3-1.6 s; loud tails also break its onset detector. `tail_t60` is decorative
until a long-window decay eye exists.

## Cost

| stage | new pairs | wall clock | per pair | cache at end |
|---|---|---|---|---|
| 1 | 1200 | 40 min | 2.0 s | not logged |
| 2 | 600 | 18.5 min | 1.85 s | 2.7 MB |
| 3 | 1200 | 44.6 min | 2.23 s | 4.6 MB |
| 4 | 2400 | 77.9 min | 1.95 s | 8.3 MB |

Training itself: 0.2-0.6 min per stage, 400 epochs, early stop around 410 every
time. Extraction is the whole cost, which is why the cache is the point. The
held set was fully cached from stage 1 onward (400 pairs, fixed sample of 10
reserved plus 10 seen IRs), so stage transitions only pay for new training
pairs.

Stage 4 total, including probes and gates: 85.5 min.

## Determinism and guards

- The stage-1 rerun reproduced every number exactly, including gate ratios and
  per-knob errors. Seeds are fixed in the manifest.
- `STAGE_IN` resolution: a mount root without the cache at its top level now
  resolves one level down (used for stages 2-4) and fails loudly when absent.
  The silent alternative was a full re-extraction.
- Cache/layout mismatch asserts, merge-on-load, and loud cold-start paths are
  in cell_4.
- Gate 2 was audited once (12 blocks kept of 29 candidates, 596 dims) and
  frozen for stages 2-4. Its diagnostic ratios move with the IR set; `hf_d`,
  cut at stage 1, is now the fourth strongest at 5.00x. The freeze is
  deliberate: re-auditing mid-relay would break the warm-start comparison.

## Resynthesis

Unseen-IR max-dev (numpy twin): mean 0.750 (s2) → 0.654 (s3) → 0.592 (s4),
worst 1.18 → 0.995 → 0.920. A wrong IR scores about 1.0, so the relay is
closing about 40% of the distance toward an exact render, from labels alone.

## What this proves, and what it does not

Proven: a 19-knob mapping is learnable from eyes on synthetic rooms; cropping
the IR set does not break it; unseen-IR error keeps falling as IR count grows
from 20 to 125; the staged relay (cache + frozen audit + warm start) carries
the model across four data doublings without relearning from scratch.

Not proven here: real measured chains (rung 3 — `tools/ir_bank.py` and
`fit_knobs.py` are ready), cross-recording transfer, and any audio path. Input
stays a dry clip; output stays 19 numbers. `tail_t60` remains decorative until
the eyes gain a long-window decay feature.

## Hear it

`local/lit2/demo.py` runs the full chain offline: dry clip -> eyes -> model ->
19 knobs -> synthesized IR -> wet audio, plus a ground-truth comparison. It
needs only a stage output folder. Download `lit2_staged_s4` from the Kaggle
notebook's Output tab, then:

    python local/lit2/demo.py --stage-dir ~/Downloads/lit2_staged_s4 \
        --wav ~/Music/audio-clips/f1_script1_cleanraw.wav --ir held_03

`--list-irs` prints the roster. Use a `held_*` IR for the unseen-room case, a
train name (`room`, `slap`, `s4_33` for the ambiguous pair) for the memorised
case. The demo rebuilds the train-only feature scaler from `eye_cache.npz`
(asserted against the stage's pair count), loads `keep_frozen.json` offsets,
and writes `dry.wav`, `gt_<ir>.wav`, `pred_<ir>.wav`, both IRs, `knobs.json`,
and a three-panel spectrogram. The local smoke checkpoint in
`~/.cache/faurge/lit2_staged_local/` is a four-epoch plumbing model, not this
result; run the demo against the downloaded stage folder.

## Logs

`gen-lit2-staged(1).log` stage 1, `(2).log` deterministic rerun of stage 1,
`gen-lit2-staged-s2.log`, `-s3.log`, `-s4.log` in `~/Downloads`.

## In the app (2026-10-23)

The stage is packed into the app by `scripts/pack_genesis_scaler.py`
(stage folder → `models/genesis/lit2-s4/`: `best_model.pt`, `keep_frozen.json`,
`scaler.npz`, `meta.json` with the eye constants, keep order, offsets and
metrics; the packer re-scores all 400 held pairs and refuses to emit if it
deviates from the logged numbers beyond 5e-4 — local: held 0.1223, unseen
0.1749, byte-faithful). `kaggle/genesis/lit2_staged/cell_6.py` now also saves
the scaler into the stage itself, so future stages self-package.

Runtime pieces (offline, no PipeWire yet):
* `agents/genesis.py` — `GenesisAgent`: loads the packed stage, rebuilds the
  eyes by exec'ing the kaggle cells (single source of truth), predicts 19
  knobs, synthesizes the IR, convolves (full-conv slice at the box's LATENCY,
  same as training).
* `core/bake_orchestrator.py` — Fabian's offline bake: loudest-5 s window,
  declip triage (detection only; the C++ port is pending wiring), genesis
  pass, mono IR into both channels, shape-LSD report, `processed.wav` +
  `ir.wav` + `bake.json`.
* `scripts/faurge_bake.py` — CLI; `scripts/bake_selftest.py` — end-to-end
  proof (model, bake, corpus parity ≤0.02 — actual 0.0001 against the demo).

Measured zone on local clips (this record's rule again: pair shift left the
input window entirely): the controlled pair (f1 window vs its own convolution
through a held-stage IR) reproduces the demo knob prediction at 0.0001 MAE,
and three REAL cross-clip reference pairs (f1→m5, f1_s1→f1_s2, m2→m5) all see
the shape gap WORSEN (LSD dB 19.61→22.89, 20.77→23.03, 18.75→19.94; only the
in-domain pair improved, 12.96→9.16 dB, gap closed +29%). Cross-clip refs are
outside the inversion's training rule — closing that is a future cross-clip
training rung on (clip_a, conv(clip_b)) pairs.
