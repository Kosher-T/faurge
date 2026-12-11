# Handoff - Full State at Conversation Close (2026-09-28)

**Current scope update (2026-12-11):** Faurge v7 UI contract adds Workbench +
optional modules and jobs. Current prompts `docs/prompts/ui-build-prompt-core.md`,
`docs/prompts/ui-build-prompt-live.md`, `docs/prompts/ui-build-prompt-workbench.md`,
`docs/prompts/ui-build-prompt-modules-jobs.md`, current Fabian contract +
`docs/decisions/v7-*` entries take precedence over historical conflicts.
Original historical snapshot follows. No output standardization.

Read this first in a fresh session. Detailed diaries: `ursula_training_plan.md`
(Ursula run-by-run), `grid_system.md` (Ursula system snapshot), `genesis.md`
(Genesis design and verdicts). This file is the one-page map.

## The product (historical Live snapshot; current scope)

Raw vocal in → fixed vocal out. Genesis FIRST (full linear chain as one IR:
mic magnitude and phase and room), Ursula SECOND (residual EQ only). Fabian
orchestrates and volume rules (no learning). 48 kHz throughout, 5 s clips.
These Live details describe historical and current Live development, not a
claim that Workbench and optional modules are built.

## Kaggle input paths (the ones we actually use - verified, don't re-derive)

Root is `Path('/kaggle/input')`; the rest are relative to it.

| What | Path |
|---|---|
| DAPS pristine vocals | `notebooks/itorousa/daps-pristine` |
| CLAP (`clap-htsat-unfused`) | `notebooks/itorousa/bart-and-clap/faurge_models/clap-htsat-unfused` |
| Fitted knob labels | `notebooks/itorousa/fitted-stages/fitted_stages.json` |
| TRUE bank IRs (canonical .npy) | `notebooks/itorousa/impulse-responses-unpacked/IRS/bank_ir` |
| Genesis bank-1 frontier (init) | `notebooks/itorousa/genesis-bank1/best_model.pt` |

Bank IR dir holds **canonical `.npy` only** (48 kHz mono float32
peak-normalized, as built by `tools/ir_bank.py`) - 1,193 files locally.
Raw `.irs` will NOT load with `np.load`; if that dataset ever ships the raw
files, cell 3 names the fix instead of dying obscurely.

**When cells are merged into ONE notebook, rename-check the ports.** Merging
per-run scaffolds leaves stale references: cell 4's smoke test still said
`train_clips` (the per-run name) after the runs became
`S1_TRAIN_CLIPS`/`S2_TRAIN_CLIPS`, and died with a `NameError` three cells into
the run. A naive name audit MISSED it - the audit had walked function
*parameters* into the module-level bound set, and cell 5's
`build_pairs(tag, train_clips, held_clips)` masked the stale reference. The
audit now resolves real scope chains (`/tmp/opencode/audit.py` logic: module
bindings without descending into bodies, then per-scope walks that inherit the
enclosing scope and add their own args). Run it after ANY restructure - a
notebook cell cannot be executed end-to-end locally, so a scope-correct audit
is the only defense against this class of crash.

**Paths may arrive as plain STRINGS** - a notebook preamble cell usually sets
them that way, and everything downstream calls `.rglob()` / `.exists()` / `/`.
A `str` there surfaces as `'str' object has no attribute 'rglob'` three cells
later. cell_1 now honours a pre-set value and coerces with `Path()`, then prints
each path with its `exists()` so a wrong preamble is visible in the log. Same
class of bug bank-2-audio already carries a guard for.

**DAPS gender is the filename prefix and nothing else:** `m*` = male,
`f*` = female. Do not verify it acoustically - an F0-based guard aborted a run
on voice `m8` (394 Hz read = the estimator on a harmonic, not a mislabelled
speaker).

## Ursula track - PAUSED (resumes as residual model)

- **Ruler:** 528D (512 log-spaced LTAS and 16; RMS cut - volume is not matched).
- **Answer language:** 128 fixed bands, 100 Hz–12 kHz, ±24 dB map.
- **Render:** taper FIR locked (+14.0 over clamp). HOT_W=3. Bars: gain 0.5, loop 60.
- **Lineage:** tuple era → 2spike staged ✅ (0.256/63.90) → 3spike ❌ (59.78)
  → 3dot ✅ big (0.134/79.71, ceiling 95.31) → 3mix bilingual ✅ (0.289/71.24,
  dots 73.01/bells 69.48) → pairing ❌ retired twice (concat S1 0.696 fresh-layer;
  delta S5, T7 spread 0.806 - 5 s LTAS is content-dominated, references can't work).
- **128-grid:** literacy ✅ FINAL (0.069 dB / 61.80% / ceiling 78.80, 15000 epochs
  to lr=0). Bilingual ❌ 3× (dots crater 41.27 → 38.93 → −10.54, bells ~75 always;
  imbalance dead, forgetting dead - interference stands). Bells-only proposed next.
- **Scaffolds (frozen):** `kaggle/ursula/grid128_3dot_literacy/` (holds trunk
  best_model.pt, 600,224 params), `kaggle/ursula/grid128_3mix_bilingual/`.
- **Resume trigger:** Genesis exists and leaves a residual; retrain on
  residual-scale damage (small bells and Genesis-error shapes).

## Genesis track - ACTIVE (this is where work resumes)

- **Jurisdiction (re-cut, in `goal.md` and `genesis.md`):** full linear chain, MVP.
- **Eyes (in `genesis.md` §2):** CLAP pair (cached, fixed 10 s windows - variable
  lengths chunk nondeterministically) and Tier-2 and 528D pair and chain-delta
  (envelope/ceps/group-delay). No eye duplicates another.
- **Synth contract (in `genesis_synth_contract.md`):** 17 knobs 0..1 (6 tone,
  8 echoes, predelay, drive, mix). Numpy twin: `tools/genesis_synth.py`
  (flat = identity to 5e-14). Torch twin: `tools/genesis_synth_torch.py`
  (`*_t` names - coexists with numpy twin; scipy-exact PCHIP 1e-10;
  FFT denominator == irfft length (1022-vs-1023 blob lesson); flat bar 5e-3
  because −60 dB echoes read 0.001 by design).
- **IR bank:** local `bank_ir/` (1193 files, 417 MB, gitignored - upload as
  Kaggle dataset). Format solved: Sony `.irs` = WAV and fmt and bext and junk and data,
  24-bit (`tools/ir_bank.py`; parser `tools/ir_inspect.py`).
- **Knob fits:** `tools/fit_knobs.py` (two-stage, tone-first; level unobservable
  by design; self-test passes). 43 stage IRs fitted (gate ≤3.0 dB) in
  `kaggle/genesis/bank1_staged/fitted_stages.json`.
- **Runs:** literacy-1 ✅ path proven (knob MAE 0.0003; align-before-compare lesson:
  xcorr lag, 2-sample shift read 0.578 raw). Run-2: memorization signature,
  same-voice rung-1 PARTIAL (held-out 0.0146 vs constant 0.0588; take-disjoint
  enforced). Bank-1-staged: forgetting tripped → CURED by cumulative rehearsal;
  batch 32 helped held-out 2–3×; cliffs = memorization on tiny data, learning
  on real data (judge by held-out, never shape); resynthesis still far
  (knob-equality: 0.06 knob-err ≈ 1.4 dB shape-err).
- **Bank-2-audio (superseded as the entry point by the staged notebook):**
  MSS-ONLY audio loss fine-tune from bank-1 frontier (CLAP term can't train:
  processor tensor→numpy boundary carries no grad on any device - hard wall,
  CLAP is diagnostic witness only). 43 IRs × 16 clips (516 and 172 pairs), TRUE
  bank `.npy` ideals, best-on-held-out. Guards added along the way: synth-presence
  probes, twin-check (flat identity), finite-checks at load, pre-train smoke
  (names the failing stage), NaN tripwire, `resume.pt` (model+optim+sched every
  100 epochs; best_model.pt stays weights-only), string-path coercion, recursive
  model resolver.
- **Synth box is now BOUNDED (2026-10-06).** `CURVE_CLAMP_DB = 18.0` in both
  twins and sign-preserving reciprocal floors in `_hermite_pchip`. Verified
  non-binding: stage IR dev floor 0.337 / residual 2.44 dB, unchanged, existing
  fitted labels still optimal. **Run `python3 tools/synth_selftest.py` after any
  edit to `tools/genesis_synth*.py` - and note it SKIPS (loudly) without torch,
  which is not a pass.**
- **STAGED NOTEBOOK - first run complete, see `docs/staged_run_1.md`:**
  Infrastructure all green (twin-check, corner sweep, smoke, finite loss, disjoint
  split, no NaN). Training truth is nuanced:
  * Stage 1: fresh train (bank-1 frontier NOT at the expected path - that is a
    gap, should be loud-not-silent). Verdict: plumbing confirmed, NO learning
    signal - numpy-eval MSS 0.2168 vs no-op 0.1493 and floor 0.0855 means the
    model's chain is worse than doing nothing. Constant output is optimal at 1
    sample, so its label is smoke-test-only.
  * Stage 2: actually ran, 40/20 split, held voice f1 unseen. Model MSS
    train 0.4102 / held 0.2308 - between floor (0.1582) and no-op. Dispersion
    verdict **VOICE-LEAKING**: voice gap between train voices 0.43× content
    (fine) but held drift on unseen f1 is 2.56× content - the answer depends on
    who speaks. With one IR this is expected-but-real.
  * **TWO findings MUST be resolved before a second run:**
    (a) torch-MSS (training) plateaued at 0.5516 while numpy-MSS (cell_7
        eval) read 0.2168 on the same weights - a 2.5× gap. Training is
        effectively optimizing through the torch twin; cell_7 reads through the
        numpy twin. One of these is not the product convolver. Untangle.
    (b) Stage 1's "inherited weights" was fresh-train because the frontier
        path was wrong - it did NOT fail loud.
  Both are written up in `docs/staged_run_1.md` with the numbers table.
- **RULER FIX (2026-10-06, full detail in `genesis.md` §"THE RULER WAS BROKEN"):**
  the sample-wise `align_dev` floor is **0.891 median across the 43 IRs** with
  PERFECT fitted knobs - not the ~1e-3 earlier verdicts read it against (the
  box's fixed 21 ms body cannot reproduce a sharp-attack measured IR). And the
  audio *prize* is NEGATIVE for the OneKnob family / Phase Maximizer / FRC
  HD-595 Flat: identity beats the fitted chain there, so those IRs are
  unlearnable by an audio loss. Read every prior "resynthesis far" verdict
  against the floor, not against 1e-3.

## Open threads (in order)

0. **Run the staged notebook** (`kaggle/genesis/staged/`, 8 cells). Stage 1 is
   expected to train now - its NaN is FIXED (see below).
1. **Bank-2 NaN - CLOSED 2026-10-06.** It was never data or setup: the synth
   box was unbounded. Two defects, both in the twins: the tone curve's
   edge-cubic extrapolation reached |167 dB| from ±12 dB of knobs (torch then
   overshot that to +inf through a second interpolation pass), and
   `_hermite_pchip`'s `1.0/whmean` has derivative -1/whmean² which autograd
   multiplies by a zero from an unselected `torch.where` → 0*inf = NaN. Fixed
   with `CURVE_CLAMP_DB = 18` (measured non-binding) plus sign-preserving
   reciprocal floors. 3,000 epochs now clean. The killer detail: EVERY existing
   check was forward-only, so a 64-point tone-corner sweep was needed to catch
   it (16/64 corners non-finite pre-fix). New `tools/synth_selftest.py`;
   cell 6's twin_check runs the corner sweep. Full writeup in `genesis.md`.
2. **Torch-mel follow-up** - only if MSS plateaus with texture errors left.
3. **Ursula bells-only 128** - after Genesis leaves a residual (or independently).
4. **Non-uniform ess/boom 128 grid** - approved direction, unscaffolded.
5. **Room transfer (Genesis Task 1)** - after mic MVP lands.

## Conventions that must survive (learned expensively)

- Labels exact by construction; constant baseline printed alongside (memorization
  can never hide); normalizers fit on train only; honest splits from run 2 on.
- Tripwires over bars for first-of-kind; bars only against measured ceilings.
- One variable per run; reruns wire COMPLETE/loose-dirs, never regen blindly.
- Notebook cells must fail fast with the fix named (guards), never bare tracebacks.
- `best_model.pt` = weights-only always (eval contract); `resume.pt` = full state.
