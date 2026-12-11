# Rung lit2_cross — cross-clip transfer of the lit2 inverter

[Designed 2026-10-23. Scaffolded and smoke-tested 2026-10-27 on a 5-IR local
roster (cells 2–7 plus the packer, both stages) — plumbing green, no training
result yet. Parent rungs: `docs/lit2_staged.md` (same-clip inversion,
shipped). Follows the user call of 2026-10-23: close the cross-clip zone gap
by training, not by fitting.]

## The failure being closed

lit2 trains the inversion rule on (clip, ITS OWN processed twin) pairs only.
On real prod pairs — input clip and reference clip from different recordings —
the chain evidence the eyes report is drowned by voice mismatch. Measured on
the shipped model, offline bake (2026-10-23): in-domain pair +29% LSD gap
closed, three cross-clip pairs −6…−17%. The rung-2/4 postmortems said the same
thing one level down (cross-voice LOO identity collapsed at 0.90 cosine).
This rung MEASURES whether the frozen eye set can be taught to read the chain
anyway, and it either delivers a prod-grade model or kills a family of
assumptions for a redesign to follow.

## What is kept FROZEN (deviation budget zero)

* The 19-knob synth contract and both twins (`00_paste.py`, vendored verbatim).
* The eye pipeline (cell_3, vendored verbatim — 29 candidate blocks).
* The keep list: s4's `keep_frozen.json` is LOADED, audited on the new cross
  pairs, and asserted equal — adding or dropping a block would change the
  input width and break warm start.
* The net shapes, the sigmoid head, the loss (knob MSE), the batch/LR.

New in this rung: the PAIR KIND. `eye_blocks(clip_a, convolve_clip(clip_b, w))`
with clip_a ≠ clip_b — dry and aim from different takes, same voice or not.
Cache keys grow a second clip field.

## Datasets

* IRs: SYNTHESIZED FROM LABELS. The s4 manifest (`ir_manifest.json`) carries
  knob labels per IR; the notebook re-renders each wave through the vendored
  `synthesize` (deterministic). No .npy uploads, no drift between the roster
  and the waves. The manifest's `order`/`held_order` lists are read too: the
  first-10 seen-IR sample must match the one s4 cached.
* Same-clip pairs: REUSED from the s4 stage folder's `eye_cache.npz`
  (key format unchanged). They are the curriculum anchors.
* Cross pairs (NEW): budgeted sampler — per dry clip, one take-disjoint
  SAME-voice aim + two CROSS-voice aims (aims drawn distinct, same side only),
  each crossed with a seeded rotating subset of 6 train IRs. 40 dry clips →
  720 train extractions, plus 20 held clips × 3 aims × 4 IRs = 240 held. No
  same-take pairs: shared session flatters the deltas with no prod transfer,
  and the sampler asserts zero.
* Held: s4's two unseen voices with the s4 reserved IRs — same-clip held
  pairs reused from the s4 cache, cross held pairs built with the same
  sampler. Take-disjoint everywhere (same-take pairs banned: shared session
  flatters the deltas with no prod transfer; Ursula's rule, imported).

## Verdict gates (decided BEFORE training)

1. **Mapping gate (knob space)**: the trained model's knob MAE on held CROSS
   pairs must beat BOTH baselines — the identity IR (0-knob no-op) and the
   per-IR train-label mean constant reported per pair kind. Rung-2 numbers to
   beat: constant 0.2902, lit2 held 0.1223 (same-clip).
2. **Shape gate (audio space, level-neutral)**: conv(dry, pred) vs aim
   LTAS/LSD must beat the no-IR gap AND not exceed the same-chain-different-
   voice floor [conv(clip_a, gt) vs aim] by more than 2 dB. The floor column
   is the honest ceiling of what cross pairs can promise — voice mismatch
   lives in it and must NOT be charged to the model.
3. **Regression guard**: same-clip held MAE after cross fine-tune may not
   drift > 0.03 above the lit2-s4 measured 0.1223 (forgetting watch,
   monitor-only unless it doubles; then rehearsal rebalance).
4. **Boring guard**: cache blocks layout equal to s4's `keep_frozen.json`,
   eyes smoke green on noise, every extract returns finite vectors.

## What success and failure each mean

* PASS → pack through the same `scripts/pack_genesis_scaler.py` path into
  `models/genesis/lit2-cross/`, swap the agent's MODEL_DIR, re-run the four
  local bake probes. Expect the cross-clip zone to flip positive with a
  measured margin.
* FAIL (cross MAE ≥ constant, or shape gate refuses) → the delta-form eyes
  cannot read a chain across content mismatch; the redundancy-heavy per-side
  Tier-2 scalars (rt60/edt/c50/drr/tail — 6 dims on the aim side) are the
  surviving evidence and the next rung enriches them (long-window decay
  profile of the aim, already flagged for tail_t60 support in lit2_staged).

## Checklist

- [x] 00_paste.py + cell_3.py vendored verbatim via tools/vendor_cell.py
      (fresh md5 stamps; lit2_cross builds with the standard fingerprint gate)
- [x] cell_1 config: reads IR labels from the s4 manifest (no seeded-random
      generator), STAGE_IN points at the downloaded stage folder, cache-key
      contract documented (field 0 = dry voice, last field = IR name)
- [x] cell_2 corpus + take lattice (from lit2_staged, penalty-free); IR waves
      re-rendered from the s4 manifest labels
- [x] cell_3 eye pipeline vendored verbatim + level probe (probe is cheap and
      belongs to the extractor; re-run for evidence on the same set)
- [x] cell_4 cross-pair sampler + cache (4-field same-clip keys reused,
      8-field cross keys) + gate 1 on label truths and coverage
- [x] cell_5 keep audit: load s4 keep_frozen.json, assert block equality,
      audit dispersion of kept blocks on cross pairs (report, not re-freeze)
- [x] cell_6 trainer: warm start strict from s4 best_model.pt; pair-kind MAE
      split logged; patience on held CROSS MAE
- [x] cell_7 verdict report: per pair-kind knob MAE table + shape gate +
      pack-compatible artifact set (cumulative_metrics.json with counts the
      pack script asserts)
- [x] notebook built via `tools/cells_to_ipynb.py` (8 cells, vendored
      fingerprints checked, round-trip byte-identical)
- [ ] Kaggle run; download stage out; pack; swap `MODEL_DIR`
      (`core/bake_orchestrator.py:26`) to `models/genesis/lit2-cross`; re-run
      the four local bake probes; close the loop in this doc's Results section

## How the Kaggle run goes

Upload `kaggle/genesis/lit2_cross/lit2_cross.ipynb`. Attach the s4 notebook
output (`lit2_staged_s4`) with Add Input. `STAGE_IN` resolves it from
`/kaggle/input` on its own when exactly one folder there carries
`eye_cache.npz`; attach two versions and cell 1 stops rather than pick one.
The default is STAGE 2; for the stage-1 checkpoint add one cell ABOVE cell 1:

```python
STAGE = 1
```

STAGE 1 writes `./lit2_cross_s1`, STAGE 2 writes `./lit2_cross_s2`; the two
folders can coexist in one session, but stage 2 does not read stage 1 — it
warm-starts from the same s4 folder. Stage 1 earns its run only as a
checkpoint: the epoch prints and cell 7's forgetting watch show the warm start
landing on s4's measured 0.1223 before the mix begins.

Download `lit2_cross_s2` as a whole folder, then:

```
./local/venv/bin/python scripts/pack_genesis_scaler.py \
  --stage-dir ~/Downloads/lit2_cross_s2 --out-dir models/genesis/lit2-cross
```

The packer re-derives the scaler from the train cache and rescored every held
row; a mismatch against the logged aggregates fails at 5e-4. Do not pack
`lit2_cross_s1` — its metrics entry says `cross-1` and it carries no cross
pairs, so a 5e-4 pass there only re-proves the anchors.

## Log semantics (why `held_mae` is not the same-clip number)

`scripts/pack_genesis_scaler.py` rebuilds the scaler from the train cache and
rescored **every** held row before shipping, comparing to `held_mae` and
`unseen_ir_mae` at 5e-4. So the metrics entry logs those two over ALL held rows
(same-clip + cross). The pair-kind split lives beside them:
`held_same_mae`, `held_cross_mae`, `const_same_mae`, `const_cross_mae`.
`unseen_ir_mae`/`seen_ir_mae` are row-weighted, not means of per-IR means —
cross pairs give each IR an uneven row count.
