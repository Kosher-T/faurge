# lit3-5 — builds on lit3_xref; lit3 is NOT changed

Same as `kaggle/genesis/lit3_xref/lit3_xref.ipynb`, plus the changes below.
Self-contained `lit3-5.ipynb`, 7 cells, `tools/cells_to_ipynb.py`. No repo
needed on Kaggle. **Separate rung; lit3 untouched.**

## Memory management (RAM cap 25 GB; disk 20 GB)

The previous version held every 5 s window for every recording in RAM. With
DAPS + full VCTK + LJSpeech that can exceed 25 GB before any eyes run. Now:

* **Sources hold NO audio.** `collect()` scans with `soundfile.info`, builds a
  lightweight list `(recording, win_idx, n_windows, voice, ...)`. It does not
  read sample data. Full VCTK + DAPS + LJSpeech can sit in the source list;
  only *references* accumulate. 
* **Per-pair transient audio.** `audio_for(source)` reads one recording, slices
  + zero-pads one 5 s window, returns it; the full recording buffer is local
  and released. Convolved output and FFT temporaries are per-pair. Nothing
  keeps audio alive across pairs.
* **Short clips:** `numpy.zeros` padded; single padded window. 
* **Only extracted eye vectors accumulate** (~`(n_pairs + held) × 610` float32).
  With `N_TRAIN_IRS=250` `PAIRS_PER_IR=40` ≈ 11.6k+1.2k train + 400 held →
  ~12k rows: `eye_cache.npz` ~29 MB; `Xtr` float64 ~55 MB; `Xn` float32 ~27 MB
  → `_Xn`. Far under 25 GB; `PAIRS_PER_IR` sizes extraction time, not peak
  RAM (as clips stopped being held). Model 96k params.
* **Streaming, not batch reading.** Pair extraction is already streamed one
  pair at a time; corpus scan is `sf.info`, not `sf.read`.
* **Disk:** outputs are tiny. We do not copy DAPS/VCTK/LJSpeech; they stay
  where attached. No checkpoint accumulation; `eye_cache.npz` + 4 artifacts.
* **No-op in lit3-5.** lit3 untouched.

**If still OOM at 25 GB:** first lower `PAIRS_PER_IR`, `N_TRAIN_IRS`,
`WINDOWS_PER_TAKE`, `MAX_TRAIN_SOURCES`, `HELD_EVAL_N`. RAM wasn't scaling
with corpus size anymore; it scales with number of *extracted pairs*. Residual
unavoidable peaks: per-pair full-recording read + resample, scipy FFT scratch,
CUDA tensors if `device=cuda`. Watch `nvidia-smi` / Kaggle logs.

## Base (inherited from lit3)

## Base (inherited from lit3)

Different-sourced `A`,`B` (different recordings; never same source; never
`A==B`); no same-speaker restriction. Reference convolved with one full-roster
IR or nothing (no-IR ~10%); **IR on reference only**. Target = 19 knobs; no-IR
= no change; every IR used; `N_TRAIN_IRS`, `PAIRS_PER_IR`. Frozen vs lit2-s4:
synth, eyes, 12 kept blocks, 596→128→128→19 + sigmoid; knob-MSE base. Optional
strict warm start. Scaler train-only. scipy-safe `tail_slope`. Not packer-
compatible. (Next stage, recorded not built: IR on input too.)

## lit3-5 adds

1. **HELD CLIPS CAN NEVER APPEAR IN TRAINING, under any pairing.** two disjoint
   pools; disjointness on recording identity; asserted.
2. **train = all DAPS + all VCTK** (`.wav`, rglob; `DAPS_ROOT`, `VCTK_ROOT`
   `.../wav48/p###/p###_001.wav`, speaker `p###`; not necessarily every clip,
   `MAX_TRAIN_SOURCES`).
3. **held-out = exclusively LJSpeech** (`HELD_ROOT`, `.../wavs/LJ001-0001.wav`,
   all in `wavs/`; one 5 s window, padded; never trained).
4. **padding:** short clips `numpy.zeros` to 5 s. lead-in only if long enough.
5. **more IRs:** `N_TRAIN_IRS=250`.
6. **dataset size grows per stage:** raise `PAIRS_PER_IR`, `MAX_TRAIN_SOURCES`,
   `N_TRAIN_IRS`, `HELD_EVAL_N`.
7. **slightly stricter losses (`STRICT_LOSS`):** objective stays **knob-MSE**,
   NOT spectrum/IR waveform. weighted knob-MSE + no-IR no-op up-weighted
   `NOIR_LOSS_WEIGHT=1.5` + `tail_t60` up-weighted `TAIL_T60_WEIGHT=1.25` +
   `KNOB_WEIGHTS` + patience 150→100 + `MIN_PAIR_DIST` 0.15→0.18. uniform
   scaling wouldn't change argmin; weighting does. (not a spectral auxiliary
   term; `STRICT_LOSS=False` reverts.)

## Kaggle inputs (attach; paths)

1. **DAPS** → `DAPS_ROOT`, default `/kaggle/input/notebooks/itorousa/daps-pristine`. `PRISTINE` alias.
2. **VCTK** (cleaned) → `VCTK_ROOT`, default `/kaggle/input/notebooks/itorousa/vctk-pristine/pristine/wav48`. `TRAIN_ROOTS` overrides.
3. **LJSpeech** → `HELD_ROOT`, default `/kaggle/input/notebooks/itorousa/ljspeech-pristine/pristine/wavs`. held-out only.
4. Optional s4 → `STAGE_IN`, `WARM_START`. `STAGE_OUT`.
5. Nothing else. Stock Kaggle Python; CPU ok, CUDA if present.

## Outputs

`best_model.pt`, `keep_frozen.json`, `scaler.npz`, `eye_cache.npz`,
`ir_manifest.json`, `cumulative_metrics.json`, `verdict_xref.json` in
`STAGE_OUT` (`./lit3-5_s1`). **Not packer-compatible.** no unseen-IR guarantee;
unseen-voice holdout via disjoint LJSpeech.

## Local check

You don't have DAPS/VCTK/LJSpeech locally. Build a disjoint split from
`/home/itorousa/Music/audio-clips/` (train/held, different clips) and run the
cells in order with `TRAIN_ROOTS=[train]`, `HELD_ROOT=held`, small budgets.
Plumbing, not science. (`local/venv`.)

## Next stage (recorded, not built)

**IRs on BOTH reference and input audio.**
