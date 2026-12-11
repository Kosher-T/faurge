# Staged Genesis — Run 1 (2026-10-08, genesis-stage1st.log)

First full run of the staged notebook. Verdict in one line: **infrastructure
held up, training truth is shaky, and stage 2 is not yet a valid
voice-invariance test.** Details below so nobody re-derives this from the log.

## Scale of the run

- Stage 1: m8 voice, 1 clip, 1 IR, 1 pair. No held-out by design.
- Stage 2: m5 (train, male) + f5 (train, female) + f1 (held-out, female,
  entirely unseen), 20 clips each = 40 train pairs, 20 held. Same IR as stage 1.
- Corpus split was disjoint (m5/f5/f1 are three different speakers). The
  window layout produced 20 DISTINCT clips per voice (verified by the
  `np.unique` guards and the log line `5 takes × 4 offsets = 20 distinct`).
- Normalizer on train only; held-out has 19.9% feature cells outside the train
  range (expected — an unseen voice legitimately sits outside — and reported,
  not clipped).

## Stage 1 outcome — the part that needs honest reading

- **Fresh train, not seeded.** Log line 81: `no inherited weights
  (/kaggle/input/notebooks/itorousa/genesis-bank1/best_model.pt) — fresh
  train`. The intended bank-1 frontier was not at the hardcoded path, so
  stage 1 learned from scratch.
- Guards all passed: twin-check (flat identity + corner sweep), gradients
  finite across the probe shapes, pre-train smoke all-finite, no NaN ever.
- Torch-train loss fell 1.0842 → 0.5516, early stop at epoch 3377.
- **But the readout is not a pass:**
  - MSS (numpy eval, cell_7): **0.2168**
  - **no-op MSS: 0.1493** — identity IR beats the model's answer
  - achievable floor (fitted knobs): **0.0855**
  - So the model is **worse than doing nothing** and 2.5× the floor. Its
    resynthesis max-dev is 0.780 (2.32× the dev floor of 0.337), lag −1689.
  - Its proposed tone in dB `[-1.86, -0.37, 4.16, -4.87, -4.37, -4.36]` is
    not the fitted `[1.59, 3.67, -1.4, -0.43, 1.33, -4.88]`, and predelay
    drifted to 24.5 ms (from a true 0 ms). The model is not reading the IR.
  - CLAPcos-diag actually *worsened* slightly over training (0.2239 → 0.2553).
    CLAP cannot train (processor boundary) — but it should at least be
    stable if the shape were right.
- Meaning: stage 1 proved the audio path computes and trains, but it **did
  not learn the chain**. With one sample it can overfit the clip without
  learning anything transferable, so its label should be read as "plumbing
  verified, no learning signal in evidence yet." The one-IR stage cannot, by
  design, say anything about chain reading — that's stage 3's job.

## The torch-MSS vs numpy-MSS gap — must be resolved before the next run

This is the single most confusing fact in the log, and it's the reason the
stage-1 verdict needs careful wording:

- The training objective (torch `_mss`) finished at **0.5516**.
- The evaluation objective (numpy `_mss_np`) for the identical weights,
  in cell_7, reads **0.2168**.

Same weights, same data, ~2.5× different objective. The only things that
differ are (a) the loss function implementation (torch `torch.stft` +
`hann_window` vs scipy `stft` + `'hann'`), and (b) the synth: training
rendered through the **torch twin**, the cell_7 readout renders through the
**numpy twin**. Either or both lose the same point.

- If it's the twin: the model found knobs that look right when rendered
  through `genesis_synth_torch` but the production convolver is a C++ reading
  `ir.wav`, i.e. the numpy twin is the one that matters, and the training
  loop was optimizing the wrong twin.
- If it's the STFT detail: window periodicity / hop / padding. torch and
  scipy do not agree to better than ~1e-7 here (they don't even match in what
  a window is), which cannot explain a 2.5× gap.

Action: run one batch through BOTH twins for the same knobs, through the same
MSS, and diff. If the IR bodies differ meaningfully, pick the numpy side for
training (it's the one the product will read), or ship a matching
torch implementation derived from the numpy one.

Until that's settled, every MSS number across this notebook is ambiguous.

## Stage 2 outcome — structure holds, verdict is "voice-leaking"

- All checks passed: disjoint voices, twin-check + corner sweep, gradients
  finite, smoke all-finite, no NaN, inherited cleanly from stage 1's
  checkpoint, held-out feature overlap 19.9% reported.
- Training: train 0.9026 → 0.4102, held-out-voice 0.8699 → **0.3471**, early
  stop at epoch 2318.
- No-op on held-out voice: 0.2556. Achievable floor: 0.1582.
- Model held-out MSS **0.2308** — between floor (0.1582) and no-op
  (0.2556). So the *sound* transfers from 2 train voices to a 3rd voice, but
  it does not reach the floor, and is not at the no-op level either. It is a
  real but imperfect correction.
- Constant-baseline comparison: train-mean knobs held-out MSS **0.2363** vs
  model 0.2308. The model is only marginally better than the constant, as
  expected when there's only one label. This is by design; it is not a pass.
- Dispersion — the actual stage-2 measurement:
  - content spread (clip-to-clip wobble within one voice): **0.00301**
  - voice gap (train m5 vs f5): **0.00131** = **0.43× content** → small,
    i.e. within-gender *timbre* difference between m5 and f5 is not driving
    the answer. Good.
  - **held drift (unseen f1 vs train pool): 0.00771** = **2.56× content,
    5.90× voice gap** → the unseen female voice moves the answer more than
    1.5× the clip-to-clip wobble. This **fails** the stage-2 invariance test.
  - Per-knob tone drift on held: `[1.12, 0.85, 0.44, 0.13, 0.32, 0.19]` dB.
  - Gap excess (model held−train gap minus fitted-knob held−train gap):
    **−11.1%** — the sound actually did *better* on the held voice than the
    reference knobs would have predicted. So the voice penalty is in the
    *knob answer*, not obviously in the *audio*. Since stage 2 only had one
    IR, a knob answer that shifts with voice is already a small but real
    invariance failure.
- **Stage 2 verdict: VOICE-LEAKING.** held_drift is 2.56× content spread —
  a real dependence on who is speaking, which is exactly what the test was
  built to catch. The sound-level result is ambiguous by itself and must be
  re-read after the MSS-twin fix.

## What to do before a second staged run

1. **Reconcile the two MSS definitions** (torch loop vs numpy eval). One
   number, one ruler, and verify them against the same rendered audio.
2. **Seed stage 1 from the real frontier**, not a fresh train. The intended
   path `/kaggle/input/notebooks/itorousa/genesis-bank1/best_model.pt`
   silently didn't exist; the cell says so but did not fail loud. Make it
   fail loud.
3. **Accept stage 1's verdict as plumbing only.** One sample cannot teach a
   chain — it memorizes. If a learning signal is wanted at stage 1, give it
   the stage-2 structure (3 voices × 20 clips, one IR) and let it share the
   same train/held split. Otherwise move the "audio path trains" claim to
   the smoke test and don't read a learning verdict off stage 1.
4. **Keep stage 2 as the voice test.** It did its job: the model's answer is
   not voice-invariant (held drift 2.56× content). That's the honest
   finding, and it is the *correct* thing to say at this rung. Its sound-level
   success is confounded by the twin gap — re-read after fix #1.
5. IR variety is still stage 3. Without it, every verdict is about
   voice-sensitivity, never about whether Genesis can read a chain.

## Reference numbers (measured on run 1 clips, from the log)

| Stage | Train voices | Held | Train no-op | Train floor | Model train | Held no-op | Held floor | Model held | Dispersion |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 (m8) | none | 0.1493 | 0.0855 | 0.2168* | — | — | — | constant optimal; no claim possible |
| 2 | m5, f5 | f1 | 0.3596 | 0.2478 | 0.4102 | 0.2556 | 0.1582 | 0.2308 | voice_gap 0.43× content; held_drift 2.56× content → VOICE-LEAKING |

\* stage-1 model-train MSS per cell_7 (numpy). The torch training objective
plateaued at 0.5516. The gap between the two is finding #1 above.

All numbers are MSS in log-mag L1 units. Floors = MSS of fitted-knob audio; no-op
= identity IR audio; both are run-specific and content-dependent, which is
why they are recomputed per stage per split, never assumed.
