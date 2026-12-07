# lit3_xref — different-sourced audios + IR on reference only

Self-contained Kaggle notebook `lit3_xref.ipynb`, built from `cell_*.py` +
vendored `00_paste.py` (synth) + `cell_3.py` (eyes) via
`tools/cells_to_ipynb.py`. No repo files needed on Kaggle.

## This stage (current)

* Every pair is **different-sourced**: input window `A` and reference window
  `B` come from different recordings. Never the same source, never `A==B`. Same
  voice only if it is another recording.
* Reference `B` is convolved with **one IR from the FULL roster**, or with
  **nothing at all** (no-IR pair, `NO_IR_FRACTION`, default 0.10).
* **The IR touches the reference only.** (Next stage, recorded not built: IRs
  on **both** reference and input audio.)
* Target = the IR's 19 knobs; no-IR target = no change (`NEUTRAL`).
* **Every IR is used**; full-roster coverage asserted. Roster = 125 + 10
  reserved synthetic IRs (lit2's rules, own seed `IR_SEED=20261203`), OR s4's
  `ir_manifest.json` if attached. `PAIRS_PER_IR=40`, `noir` extra.
* **All DAPS clips:** every `.wav` under `PRISTINE`; mono-mix, resample 48 kHz;
  up to `WINDOWS_PER_TAKE=4` spread 5 s windows per recording past a 3 s
  lead-in. Voice name = file stem before `_script`.
* Frozen vs lit2-s4: synth contract, eye pipeline, kept blocks (s4's 12,
  embedded), 596→128→128→19 + sigmoid, knob-MSE. **Not** frozen this rung:
  pair composition.
* Optional **strict warm start** from s4 (`WARM_START=True`, `WARM_FROM`).
  Default off because pair distribution changed. `LR_COLD=3e-4`, `LR=1.5e-4`.
* Scaler recomputed from TRAIN only. Cache key `voiceA|take|lat|X|voiceB|take|lat|ir`.
* scipy-safe `tail_slope` shadow in cell_4 (newer scipy / Kaggle py3.13).

## Run on Kaggle

1. **Attach the DAPS corpus** dataset. Find it with Add Input. Set `PRISTINE`
   to the folder root that (recursively) contains the `.wav` files. The default
   is `/kaggle/input/notebooks/itorousa/daps-pristine`; change if your slug
   differs. **Only hard requirement.**
2. Optional: **attach s4 packed stage output** (`lit2_staged_s4`, or
   `models/genesis/lit2-s4` with `best_model.pt`, `keep_frozen.json`,
   `scaler.npz`, `meta.json`; `ir_manifest.json` for s4's 125+10 roster). Set
   `STAGE_IN=<folder>`, `WARM_START=True`. Not required otherwise.
3. Run all cells. Needs Kaggle's stock Python with `torch`, `numpy`, `scipy`,
   `soundfile`. CPU works; CUDA used if present. GPU not required.
4. **Nothing else to attach.**

**Tuning knobs:** `PRISTINE`, `STAGE_IN`, `STAGE_OUT`, `STAGE`, `WARM_START`,
`WARM_FROM`, `KEEP`, `N_TRAIN_IRS`, `N_HELD_IRS`, `IR_SEED`, `PAIRS_PER_IR`,
`NO_IR_FRACTION`, `NO_IR_NAME`, `WINDOWS_PER_TAKE`, `LEAD_IN_SEC`,
`HELD_EVAL_N`, `HIDDEN_DIM`, `BATCH_SIZE`, `LR`, `LR_COLD`, `EPOCHS`,
`PATIENCE`, `RNG_SEED`.

**Speed:** extraction ~2 s/pair; ~5,400 + no-IR; Kaggle GPU or lower budgets.
**Outputs** in `STAGE_OUT`: `best_model.pt`, `keep_frozen.json`, `scaler.npz`,
`eye_cache.npz`, `ir_manifest.json`, `cumulative_metrics.json`,
`verdict_xref.json`. **Not claimed packer-compatible.** No unseen-voice/IR
guarantee in this stage.

## Local check

Corpus `/home/itorousa/Music/audio-clips/`. `lit3_xref_local.py` scaled-down.

## Next stage (recorded, not built)

**IRs on BOTH reference and input audio.**

## This rung is NOT being changed; see `kaggle/genesis/lit3-5/` for lit3-5
