# Grid31: the fixed-band correction system

Ursula's job is mic matching: hear a degraded vocal clip, output an EQ
correction that makes it sound like the reference chain. This doc describes
the current formulation: predict gains on 31 fixed bands, render the
correction as a smooth curve, and everything it took to get here.

## 1. The idea in 30 seconds

Old way: the net guessed free-floating bells, `(freq, gain)` tuples sorted
low to high. Five bells means untangling which bump belongs to which bell,
in what order. That attribution step is ill-posed (two bell sets can make
near-identical shapes) and it broke at five bells.

New way: fix 31 band centers, log-spaced 100 Hz–12 kHz. The net predicts one
gain per band. Overlapping bells just *add* on the grid, so there is nothing
to untangle: no counting, no sorting, no separation rules. The 31 numbers
*are* the correction shape, and the repair renders that shape directly.

## 2. The grid

- 31 centers, log-spaced 100–12,000 Hz → 0.23 oct spacing.
- Worst peak-pick error is half a spacing (±0.115 oct ≈ 3.5% log), inside the
  old 5% bar. The FIR repair path never peak-picks anyway.
- Same 529D input ruler as everything since LTAS-512 (512 log-spaced LTAS +
  17 others). The ruler did not change; only the output did.

## 3. Labels (exact, not learned)

Series peaking biquads sum in dB, so the label is analytic:

```
label[band] = Σ_bells RBJ_peak_dB(center_band, f0_bell, gain_bell, Q=1.0)
```

- Verified linear to 1e-9 (`grid(a)+grid(b) == grid(a,b)`).
- Matches `plugins_port/eq/eq.py` exactly (standard RBJ coefficients:
  same file the trainer and the repair both call).
- Normalized by the plugin's own limits, fixed map: `norm = (dB + 24) / 48`.
  No data-dependent label normalizer to carry.
- Q is fixed at 1.0 in all degradations so far. Per-band Q (+31 outputs =
  the 62D end state) arrives when Q starts varying in the data.

## 4. Data

Same bell sampler as the spike-school days, only the labels changed:

- 10 DAPS clips (5m/5f, middle 5 s @48 kHz mono), vocal range 100 Hz–12 kHz,
  gender oversample (m 70–350 Hz, f 5–10 kHz).
- Gain floor ±[2, 12] dB per bell (Principle 2 corollary: weaker bells are
  unanswerable; |g|<1 dB measured 35% freq error on the old task).
- Phase 1: 5 bells, 1.0-oct separation floor. Same data as 5spike, which
  isolates the variable: same data, new formulation.
- Curriculum restarts at 1 bell for the new system (`grid31_1spike/`, 14K),
  then 2 → 5 → variable count with the floor dropped.
- `data.npz` stores `F_params/G_params/clip_idx` alongside `X_norm/Y` so the
  closed loop can re-synthesize held-out repairs. Shards carry the grid
  labels too; fingerprint keys include `n_bells`, `min_sep_oct`, `grid_n`.

### Loading it back (resume / skip)

Generation is ~98% of wall-clock and Kaggle sessions die, so every step
resumes or skips (canonical pattern: training plan, Principle 10):

- **PARTIAL** points at per-clip shards (`shard_{i}.npz`: `X_shard` raw
  metrics + `freqs`/`gains` bell params + `grid` labels + `clip_idx`).
  Wire a folder or any single shard; the loader globs siblings, reuses
  what verifies, regenerates the rest. Anything generated under different
  settings mismatch-regenerates instead of mixing (config fingerprint).
- **COMPLETE** points at a finished `data.npz` and skips generation.
  A wired-but-missing path warns loudly instead of silently regenerating.
- **The COMPLETE trap (bit us 2026-09-08, fixed the same day):** skipping
  generation also skipped writing the local `data.npz`, so training ran
  fine on loaded arrays and then the closed loop crashed `FileNotFoundError`
  looking for `F_params`. Two-part fix, both in the grid cells: `cell_5`
  mirrors the wired file into `DATA_DIR` (and raises a key-naming error on
  tuple-era files, which lack the params keys); `cell_6` falls back to the
  wired COMPLETE path when the local copy is absent. Rule going forward:
  a COMPLETE session must leave the exact workspace a fresh run would.

## 5. Model + training

- Same trunk as always (529 → HIDDEN → HIDDEN, LayerNorm, ReLU, dropout),
  head `Linear(HIDDEN → 31)`. Warm-started from the passed 2spike run.
- Size log: grid31_1spike @512-wide = **552,001 params = 2.2 MB fp32**
  (271K + 263K trunk, 16K head). That is ~1% of the 200 MB runtime envelope;
  track per run, same line, going forward.
- Current: 512-wide fresh + MSE-train / L1-select (median-shrinkage fix:
  L1 trains the net to predict middles, which starves hot bands). All
  cell_6-local, no regen. Hard-example mining (`TOPK_FRAC`) was tried at 0.5
  on the 2-bell run and went uniformly wrong (val 0.265→0.289, loop
  68.40→67.59, median worse too): the hard cutoff discards half the gradient
  for no gain. Stays off; the switch remains wired for a second look only if
  a future run shows pure-tail failure with a healthy body.
- Seed everything (`RNG_SEED = 42`); val-only numbers are the gate.

## 6. Repair (two renders, know which is which)

The predicted 31 gains must become audio. Two paths, same run:

**FIR (primary gate).** PCHIP spline through the 31 gains on the log2 axis.
Exactly the graphic-display paradigm: passes through every dot, slopes to
neighbors, never overshoots. Realized with `firwin2` (4095 taps),
delay-compensated, applied by convolution. Measures what the *net* controls.
Local measurement: 99.9% closer with true labels, 88% with net-like noise.

**Biquad peak-pick (diagnostic).** Local maxima above 0.5 dB become inverse
bells at Q=1.4 through the real plugin. Measures rendering limits, not net
quality. Residual with true labels: 0.5–1.2 dB.

What does NOT work (measured, do not retry): applying all 31 negated bands
as Q=1 filters. The skirts pile up ~6× (5–18 dB repair error, float overflow
in one trial). That bug scored −140% before the cause was found. Variable-Q
per-peak bells were also tried and lost (57% vs 69%; a 0.23-oct grid is too
coarse to measure bump widths, and overlap corrupts the measurement).

### Single-pass FIR (the repair method; 2-pass tried and rejected)

The gate renders the predicted inverse shape once (PCHIP curve through the
31 gains, firwin2, delay-compensated) and measures % closer. A composed
2-pass variant (re-read the repaired audio, correct the residual) was tried
and rejected 2026-09-10: cell_8 showed it subtracts 9.2 pts even from
true-label perfect starts, 93.5% of its corrections sit below the net's 2 dB
training floor, and big pass-2 corrections hurt more than small ones. It
helped once (+3.6 pts on the passing 2-bell run) exactly when residuals were
large enough to still look like training data: an amplifier, not a method.

T5 render lab (true labels, 48 stratified samples) closed the render
questions 2026-09-10: taps 2047/4095/8191 score identically (≈64%), so
resolution isn't the ceiling; edge 'extrapolate' scores ~20–24% (PCHIP end
slopes explode past the grid faster than the ±30 dB cap can contain), so the
flat clamp stood until the 3-bell rerun, where **taper won by +14.0
(76.98 vs 63.00, every tap count, 2.5x smaller edge damage)** and locked as
THE render for damage and repair. Lesson: the clamp's flat shelf was the
single biggest render leak. Local roundtrip sim (true-label taper damage +
true-label taper repair): residual 60 dB below signal, so matched renderers
invert near-perfectly and dot-data ceilings should land far above bell ones. ### The bar is 60, measured against a 67.5 ceiling

Cell_8's true-label test (repair with perfect predictions, net removed)
scores 67.5%: render approximation plus metric structure leak 32.5 pts on
every sample, and no prediction can recover them. The old 70 bar sat above
perfection and was unpassable in principle. The bar is therefore 60: ~7 pts
of margin under the measured ceiling, still demanding (the staged model
passes at 63.1). Ceilings are data-dependent (easy 1-bell data scored 81.9),
so any future bar moves re-measure first.

## 7. Q, explained

Q is narrowness: center frequency divided by bandwidth. High Q, skinny bell.
In code it is one number (`alpha = sin(w0)/(2Q)`).

The graphic-display paradigm has no Q knob anywhere. Width emerges from dot
spacing and values. That is the "done algorithmically" of displays like
JamesDSP's. Our repair honors that: the curve is primary, bells (if any) are
just one way to draw it.

## 8. Gates

- Per-band gain MAE ≤ 0.5 dB, val-only, pooled over all bands × samples.
- Single-pass FIR closed-loop mean ≥ 60% closer on 200 re-synthesized
  held-out samples (validation-step semantics). Biquad number reported
  alongside, non-gating. (Bar re-based 2026-09-10: true-label ceiling 67.5;
  see above. The retired 70 bar is kept in old run rows for the record.)
- Autopsy (`cell_7`) breaks error by band, by |label| bin, by sample heat
  (tertiles), grid edges. Known watch items: hot bands (|label|≥8 dB) and
  the 679–1095 Hz pileup zone.

## 9. Status and runs so far

| Run | Result | Lesson |
|---|---|---|
| grid31 5-bell, naive 31-filter repair | FAILED, loop −140% | Repair math, not the net: stacked Q=1 corrections pile ~6× |
| Same, peak-pick repair | FAILED, loop +46.85%, gain 0.657 dB | Direction right (99.5% improve), magnitude short |
| Same, Q=1.4/thr=0.5 decode | FAILED, loop 45.86% | Decode tapped out; proxy overpromised (white noise ≠ one-sided shrinkage) |
| Variable-Q decode (local test) | Lost 57% vs 69% | Grid too coarse for width measurement; idea parked, not dead |
| 512-wide + MSE retrain (5-bell) | Gain bar PASSED: val 0.454 dB (was 0.657); hot bands halved 1.29→0.60 dB; shrinkage ~0.3 dB (was ~1.0); gap +0.11 dB, no overfit | MSE fixed exactly what it was meant to. Biquad loop flat at 45.55% proved the loop was measuring the decode ceiling. Model retired: eyes forward on the walk-up (decision, no backward runs). |
| grid31_1spike (14K) | ✅ PASSED: gain 0.074 dB val (99.1% within ±0.5), FIR loop 81.86% (83.5% ≥70%, 100% improved), biquad diagnostic 73.17% (also passes) | Formulation proven end to end. Hot bands 0.30 dB even at |label|≥8, edges 0.07 vs 0.07, gap +0.001. Predictions track within 0.1–0.2 dB. |
| grid31_2spike (24K) | ✅ PASSED (under the retired 70 bar): gain 0.240 dB val (89.8% ±0.5, gap +0.024), FIRp2 loop 72.56% (67.0% ≥70%, 98.5% improved) | First plain-mean run near-missed at 68.40%; declaring the fixed 2-pass method added +3.6 pts and the retrain itself gained 0.025 dB. Biquad diagnostic fell to 62.63% (overlap defeats peak-picking; expected, non-gating). Hot bin 0.67 dB, edges clean, no band above 0.25. (Pass-1 was 68.95: passes the rebased 60 bar too. The +3.6 is now read as amplifier luck on large residuals, not method.) |
| grid31_2spike_staged (24K: 2K wide → +6K adjacent → +16K overlap) | ✅ PASSED (rebased bar): gain 0.256 dB val (87.6% ±0.5, gap +0.020), single-pass FIR loop 63.1% | All three stage gates passed (0.234/0.265/0.256 vs 0.3/0.4/0.5). Stage errors flat (0.22/0.23/0.24): interpolation learned. Cell_8 verdicts: true ceiling 67.5 (net owns 4.4 of 46 pts shortfall), pass 2 rejected (−9.2 from perfect, 93.5% sub-floor), clipping acquitted (0%), edge bands damaged by the render (101/108 Hz, 11.7–12 kHz). |
| grid31_2spike_v2 (same 24K, HOT_W=3) | ✅ PASSED: gain 0.256 dB val (88.1% ±0.5, gap +0.023), single-pass FIR 63.90% (69.0% ≥60%, 99.0% improved) | Stage gates passed; forgetting matrix clean (max drift 0.016). T5: taps flat (2047/4095/8191 ≈64%), extrapolate dead (~20–24%: PCHIP end slopes run wild past the grid), clamp locked. LUFS/RMS correlation 1.0000 exposed the LUFS slot as an unweighted RMS stub (see metrics.md). |
| grid31_2spike_v2 HOT_W=6 (same 24K) | ✅ PASSED: gain 0.277 dB, FIR 62.72% ≥ 60 | Hot bin improved 0.749→0.65 but the body paid (overall 0.256→0.277, median 0.157→0.184; low bins regressed, worst bands moved to 161–306 Hz) and the loop fell 63.90→62.72. Verdict: reweighting trades body for hot with negative product returns (shrinkage is structural hedging, not gradient starvation). Accept ~0.7 hot bin; lock HOT_W=3. |
| grid31_3dot_staged (24K dots, taper-locked) | ✅ PASSED big: gain 0.134 dB (96.7% ±0.5), FIR 79.71% (99.0% ≥60) | Ceiling 95.31 (matched renderers). Stage errors flat 0.12/0.13/0.13, forgetting clean, hot bin 0.457. T5 re-confirmed taper; BQ diagnostic meaningless on dots (−236%, peak-pick misfires on sparse predictions). T6 cratered: bell loop 41.21 vs dot 79.71 (−38.5, dots-trained reads half-blind on bell damage). |
| grid31_3mix_staged (24K dots+bells) | ✅ PASSED: gain 0.289 dB (84.7% ±0.5), FIR 71.24% (dots 73.01 / bells 69.48, all ≥60) | Bilingual proven: bell prediction gap 1.8 pts (73.45 vs 75.21 ceiling; the head reads bells near-perfectly); dots gap 22.4 pts (72.65 vs 95.07) is the surprise, likely zero-band noise rendering into PCHIP wiggles (55% of values sit in [0,1)). Pass 2 HELPED for once (+7.5, 80.5% helped): amplifier theory holds (residuals large again). T5 re-confirmed taper; BQ still broken as a diagnostic on sparse predictions (−76%). |
| grid31_3pair_staged (48K paired, concat) | ❌ FAILED at S1 gate: 0.696 dB vs 0.4 (chain stopped; rung-2 val 3.36–3.38, loop −68.65%) | 1058D concat put a fresh 1058→512 first layer (~544k params, only 279,071 of 822,883 transferred) on 1,600 S1 samples — underdetermined by construction. Even rung-1 S1 regressed vs 3mix (0.696 vs 0.332): the net never learned the subtraction. cell_8 crashed feeding 529D into the 1058D model (diagnostics never ported to paired input; T7 never ran). Lesson: the reference must arrive subtracted, not concatenated. |
| grid128_3mix_bilingual (12K mixed, 128 bands, 528D) | ❌ FAILED 3× — dots crater however learned (41.27 / 38.93 / −10.54); bells ~75 every time | Run 1 (transfer, global-mean): gain 0.182, loop 58.08, dots 41.27 / bells 74.89, T6 bell gap 1.1. Run 2 (transfer, SAMPLE_NORM): gain 0.187, loop 56.94, dots 38.93 / bells 74.95 — balance fix changed nothing, imbalance dead. Run 3 (joint-from-scratch): gain 0.252, loop 32.26, dots −10.54 / bells 75.05 — forgetting dead too (nothing to forget, dots worse). Standing diagnosis: bells dominate trunk formation from epoch 1 (dense labels → dense error); dots survive only as residue of dots-only init (literacy 61.8 → transfer 41 → scratch −10.5 tracks dots-exposure, not architecture). Bells at ceiling in all runs = width sufficient per-language; interference is the disease. T5 fix verified (77.83 = T1 77.80). Track PAUSED 2026-09-28 per the Genesis-first decision (`docs/goal.md`, `docs/genesis.md` re-cut): Genesis owns the full linear chain and runs first; this scaffold resumes as the residual model on residual-scale damage when her place in the workflow is cemented. Standing next when resumed: bells-only 128 (prod speaks bells) — else 768-wide ablation. |
| grid128_3dot_literacy (12K, 128 bands, 528D) | Literacy FINAL: gain 0.069 dB val (median 0.015, 97.5%), loop 61.80% (100% improved), ceiling 78.80 | Prediction BEAT 3dot (0.094 vs 0.134) — the net reads the fine grid cleanly. Density costs render ceiling instead: 78.80 vs 95.31 (−16.5 pts with true labels, so the render, not the net). Loop shortfall splits 21.2 render / 24.0 prediction; pass 2 helped (+7.2, amplifier theory again). Worst bands cluster 100–130 Hz: below ~150 Hz the 128 grid (3.8 Hz step) oversamples the 512 LTAS ruler (~5 Hz bins) — adjacent bands share ruler bins. BQ −1403% (peak-pick meaningless on 128-sparse, expected). Full 15000-epoch budget played to lr=0; best at the tail (0.001439). Loop clears 60 on the mean with gap down to 17.0 pts (was 24.0); pass 2 neutral (−0.4). Render ceiling 78.80 unchanged — density's −16.5 pt tax is permanent render, not training. T2: 0/528 deaf dims, every slot moves 70–89% (metric fully alive; worst LTAS ~44% at 320–660 Hz). Shrinkage nearly gone (F high-bin −0.72/+0.86, was −1.99/+2.42 on 31-grid). T3–T6 blocked again — stale LUFS-vs-RMS line indexed dim 528 after the RMS cut (retired; the stub it hunted can't exist). SKIP_TRAIN_PATH added: rerun eval/diagnostics from best_model.pt with zero training. Scaffold holds the lineage trunk (600,224 params, best_model.pt). Next: bilingual 128. |
| grid31_3pair_staged (48K paired, delta) | ❌ FAILED: chain stopped at S5 (0.578 > 0.5); T7 spread 0.806 — pairing killed | Full run S1–S5: rung 1 excellent (S1 0.401 → S3 0.323, loop 65–70%), rung 2 learns slowly (stage-only 2.67 → 1.25 after 6.4K rung-2 samples) but plateaus far above rung 1. Two kill signals: (1) T7 0.806 dB spread (>0.6 bar, hot bands 1.99) — the net leans on reference content instead of cancelling it; (2) rung-2 val costs ~0.9 dB vs rung 1, worse than no-reference 3mix (0.289). Mechanism: 5s LTAS is content-dominated — same-take other-window references differ by more than the EQ damage (phonemes move bands 10+ dB), so the delta is mostly content-difference and the damage is unrecoverable from it. T6 bell gap 2.4 pts and dots ceiling 95.38 re-confirm bilingualism holds; the reference is the failure, not the damage language. Pairing retired; next is density (128) on the proven 529D single input. |
| grid31_5spike_staged (32K capped, staged) | ❌ FAILED at S1 gate: 0.742 dB vs 0.4 (chain stopped; forgetting vacuous) | 5 bells broke the curriculum's S1: sep audit showed 82.87% below the 1.38 floor (gender-pinned bell 1 + 4 others at 1.38 openly doesn't fit, so best-effort fallback dominated and S1 wasn't wide at all). Hot bin 1.30 on 20% of values; mid bands 679–1285 Hz worst (1.25–1.27). Cap held (max 20.00). Lesson: floors must be feasibility-checked per pin, not just range-checked (sim missed the male-pin case). cell_7/8 crashed `FileNotFoundError` on missing best_model.pt after the early stop (fallback added in the next dir). |
| grid31_3spike_staged (24K, floor ≥4 steps) | ❌ FAILED by 0.22: FIR 59.78 vs 60 (gain OK 0.347 ≤ 0.5; chain stopped at recalibrated S1 tripwire) | Floors held (0.00% below everywhere), cap never tripped (max 17.25). T1: 3-bell ceiling is 60.42 (bar sits 0.42 under perfection; net owns 0.6 of the gap). BQ beat FIR (62.95 vs 59.78): the shape is right, the render is the binding constraint. Rerun with recalibrated tripwire ran the full chain, same verdict (59.78). T5 taper then won +14.0 and locked as THE render. Next: dot-degradation run `grid31_3dot_staged/` (below). |

## 10. Playground

`/tmp/opencode/eqviz/index.html`: one file, no server. Drag the 31 dots,
the mountain follows (same PCHIP math as cell_6; JS verified against scipy
to 1e-15, zero overshoot on spikes/flats/random, edge cases included). Toggle
to plain cubic to see the 1.35 dB overshoot the monotone math avoids. Curve
only, no audio. It demos the render half of this doc.

## 11. File map

- `kaggle/ursula/grid31/`: 5-bell formulation run (cells 1–7).
- `kaggle/ursula/grid31_1spike/`: 1-bell restart (cells 1–7).
- `kaggle/ursula/grid31_2spike/`: 2-bell walk-up, natural spacing (cells 1–7).
- `kaggle/ursula/grid31_5spike/`: 5-bell walk-up, natural spacing, 40K
  (scaffolded from the 2-bell cells; full trunk+head transfer from the
  passed 2-bell run; awaiting first run).
- `kaggle/ursula/grid31_2spike_staged/`: retreat from the 5-bell FAIL —
  back to 2 bells, staged easy→hard (S1 wide 6 steps ≈1.38 oct / 2K →
  S2 adjacent 1 step ≈0.23 oct / +6K → S3 overlap floor 0.0 / +16K;
  cumulative 2K → 8K → 24K). Three chained trainings in one notebook, best
  of each stage seeds the next, normalizer fits on S1 and freezes. Stage
  gates 0.3/0.4/0.5 dB (a miss stops the chain); loop stratified by stage.
  PASSED under the rebased bar (see status table). Cell 8 (loop diagnostics:
  true-label ceiling 67.5, deaf-bud audit, residual histogram, clipping
  audit) ran and convicted the old bar and pass 2.
- `kaggle/ursula/grid31_2spike_v2/`: fix run on the same 24K staged data
  (wire it as COMPLETE: clean ablation, only training changes). HOT-weighted
  MSE (`HOT_W=3`, weight by true-label magnitude) against hot-band shrinkage;
  forgetting matrix (every checkpoint × every stage val, 0.05 flag); signed-
  bias autopsy; cell-8 T5 render lab (taps × edge mode on true labels).
  Scaffolded and statically verified; awaiting first run.
- `kaggle/ursula/grid31_5spike_staged/`: the count that killed tuples,
  retried staged with both lessons (stacking cap ±20 dB + S1→S2→S3).
  3K → 12K → 32K cumulative, HOT_W=3 locked, init from v2 best, normalizer
  refits on S1. ❌ FAILED at the S1 gate (0.742 vs 0.4): the S1 floor was
  infeasible under gender-pinning (audit: 82.87% below floor), so S1 never
  was wide. Kept for lineage and the floor-feasibility lesson.
- `kaggle/ursula/grid31_3spike_staged/`: walk-up step (3 bells, floors
  8/6/4 grid steps, 2K→8K→24K). Cap stays as tripwire. Init v2 best,
  HOT_W=3, normalizer refits on S1. ❌ FAILED 59.78 vs 60 (ceiling 60.42);
  its T5 locked taper (+14.0) as the render.
- `kaggle/ursula/grid31_3dot_staged/`: degradation through the grid dots
  (3 sparse bands ≥4 apart, taper FIR both ways). Init v2 best, HOT_W=3,
  normalizer refits on S1, 2K→8K→24K. ✅ PASSED big (0.134 dB / 79.71%,
  ceiling 95.31); T6 cratered on bells (41.21, −38.5).
- `kaggle/ursula/grid31_3mix_staged/`: bilingual dots+bells (50/50 coin per
  sample, shared centers/gains, exact vs analytic labels). Init 3dot best,
  HOT_W=3, 2K→8K→24K. ✅ PASSED (0.289 dB / 71.24% with both strata ≥60).
  T6 repurposed to bell-stratum split as designed.
- `kaggle/ursula/grid31_3pair_staged/`: reference ladder as 529D DELTA in
  (same 31 out) — RETIRED FAILED (see status table). Rung 1 proved the delta
  port (S3 0.323, loop 65–70%); rung 2 proved unlearnable at this capacity
  (T7 0.806, content dominates 5s LTAS). Do not rerun.
- `kaggle/ursula/grid128_3dot_literacy/`: first 128-band run (528D in, RMS
  cut, 128 out). Same 3-dot recipe as 3dot, single wide stage 12K, fresh
  train, LITERACY_NO_GATE. ✅ FINAL (0.069 dB / 61.80%, ceiling 78.80).
  Holds the lineage trunk (best_model.pt).
- `kaggle/ursula/grid128_3mix_bilingual/`: 3mix recipe on 128 (50/50 coin,
  same centers/gains, exact vs analytic labels). Single wide stage 12K,
  full transfer from literacy best, gated (0.5 + 60 each render), T6
  bell-stratum split. Awaiting first run (fresh 12K gen ~25 min CPU).
- `kaggle/ursula/1spike|2spike|5spike/`: the tuple era (retired formulation,
  kept for lineage: trunk checkpoints, normalizers, autopsy method).
- `plugins_port/eq/eq.py`: the biquad plugin (RBJ; labels, degradations,
  and biquad repair all call this one file).
- `docs/ursula_training_plan.md`: full progression log and design
  principles; this doc is the system snapshot, that one is the diary.
