# Staged data growth — a relay for training on more data each stage

A training pattern for models whose later stages simply add more data, so the
mapping is estimated over a wider input set. Each run is one stage: **you give
it a stage number and the previous stage's output folder, and it trains**. The
data draw, feature extraction, frozen audit, warm start, and metric history all
come from that folder, so nothing is recomputed and nothing is relearned from
scratch.

**Scope.** Use this only when stages add data for variance (coverage,
diversity) and the input→output contract stays fixed. It is the wrong tool when
the label space changes, when new stages relabel old data, when data replaces
rather than adds, or when a curriculum orders the same data by difficulty. It
is also pointless when the whole dataset fits in one run: the relay buys
amortisation and comparability, nothing else.

Reference implementation: the `lit2_staged` notebook and local runner described
at the end.

## The contract

A stage is a pure function of two things:

1. the stage number (`1..N`),
2. the previous stage's output folder (empty for stage 1).

Everything else is derived: which items are in the base set, which are new in
this stage, which are reserved for evaluation, which features are already
cached, which weights to inherit, which audits are frozen. If you find yourself
passing another flag, the thing it controls probably belongs in the stage
folder instead.

Two consequences worth stating explicitly:

- Stage k trains on the same base data plus the draws of stages 1..k. It never
  re-draws them and never re-extracts their features.
- Running the same stage twice with the same input folder produces the same
  numbers. That determinism is load-bearing: it is how you distinguish a real
  change from an accident.

## Three data roles, never mixed

| role | drawn once | trained on | purpose |
|---|---|---|---|
| base | seed fixed | yes, every stage | stable floor; keeps stage diffs comparable |
| stage-new | seed per stage, disjoint from base and other stages | yes, from its stage on | the variance the stage exists to add |
| reserved held-out | seed fixed, never drawn into either of the above | **never** | evaluation that cannot leak |

On top of these, keep a **fixed evaluation sample** of seen items as well, and
cross it with the reserved set. Evaluation then compares "unseen item × unseen
input" against "seen item × same clip", which is what tells you whether the
model reads the signal or memorises the sample. Hold that sample constant
across stages or the trend stops meaning anything.

If the new draws do not actually add variance, the relay will look like it is
working while paying full price per stage. Check the draw, not the loss curve.

## Cache the expensive half

Typical shape: items × inputs → features, where feature extraction costs two
seconds per pair and training costs two minutes total. Then extraction is the
only real cost, and the cache is the reason the relay is affordable.

- Key the cache by (item, input), never by array contents.
- Stage k loads the previous cache, extracts only the missing keys, and writes
  its own file.
- Merge, don't first-found-wins: previous cache as the base, current stage
  overlaid. A crash mid-stage then keeps the partial work instead of discarding
  it, and a re-run only pays for what is still missing.
- Assert the cached feature layout equals the current one. A silent layout
  change turns cached rows into garbage; the assertion is cheaper than the
  half-day of confusion.

Actual numbers from the rung that motivated this doc: 1200 pairs at stage 1
(40 min), 600 new pairs at stage 2 (18.5 min). The second stage is cheap
precisely because the first stage's 800 training rows came from the cache.

## Freeze-once audit

Stage 1 audits the feature set: does each block carry the label signal, does it
survive a level-change probe, does it report the input more strongly than the
item. The surviving set is written to the stage folder and carried forward
untouched.

Every later stage re-uses it. Re-auditing mid-relay would change the input
space between stages, which invalidates the warm start and every stage
comparison after it. If an audit is wrong, fix it and restart the relay from
stage 1; do not patch it between stages.

Keep the audit honest: run the level probe on real data, print every block's
ratio and verdict, and never lower a threshold because a stage failed it. The
frozen file is part of the contract, not a convenience.

## Warm start, and what "working" looks like

Load the previous stage's best weights. Use the same or a lower learning rate.
Set early-stopping patience comfortably above the best epoch you have seen.

Health signals, in order of importance:

1. **Epochs-to-best stays bounded.** Data grows, so the mapping gets harder;
   if the best epoch drifts beyond the patience window, warm start has stopped
   helping.
2. **Held error does not collapse toward the constant baseline.** The baseline
   is the mean label; report it side by side with the model's error.
3. **The stage trend is recorded.** Append each stage's row (stage, item
   count, pairs, epochs, best epoch, held error, unseen-item error, seen-item
   error, warm flag) to one cumulative file. The per-stage pass/fail is less
   informative than the shape of the trend.
4. **Per-axis errors are reported** against each axis's own target std. An axis
   whose error sits at its std is a constant label, however good the aggregate
   looks. This is how you catch a dimension the features cannot see, early
   enough to matter.

## Failure modes this pattern has already hit

- **Missing stage input looks exactly like stage 1.** A directory can exist and
  still not contain the artifact. Point the stage at the folder that directly
  holds the cache, resolve one level down for mounted outputs, and fail loudly
  when the file is absent. A stage above 1 without its cache is a silent
  full re-extraction, not a fresh start.
- **Cold-start fallback is too forgiving.** Print every path the loader checked
  on a cold start. "No cache found" with no paths is the error message that
  costs an hour.
- **Cached layout drift.** Assert, don't hope.
- **Seeds that move between runs.** One seed for the base draw, one per stage
  for new draws, one for the reserved set. Write them into the manifest.
- **Aggregate metrics hiding a dead axis.** See per-axis reporting above.

## Artifact contract

Each stage writes one folder; the next stage reads it. Keep the set small and
name it once:

```
stage_out/
  cache            # features so far (keyed)
  keep_frozen      # audit decision, carried forward
  weights          # best model for this stage
  metrics          # cumulative stage table
  manifest         # data draw, seeds, counts
```

Stage 2 then reads stage 1's cache, keep list, weights, and cumulative metrics.
It rewrites the manifest because the roster grew. Stage 3 reads stage 2's
folder, and so on. The next stage's input is a pointer to that folder, nothing
else.

## Porting checklist

1. Freeze the input→output contract. Fix the model output dimension.
2. Write a seeded data generator with disjoint per-stage draws and a reserved
   held-out set that nothing else can touch.
3. Key features by (item, input) and implement merge-on-load.
4. Write the stage-1 audit and freeze its result to a file.
5. Define the five artifacts above.
6. Expose exactly two controls: stage number and previous folder.
7. Record the cumulative stage trend and per-axis errors.
8. Verify determinism by re-running one stage.

## Reference implementation

- `kaggle/genesis/lit2_staged/cell_1.py` — stage selection, paths, artifact
  names, stage-input resolution.
- `kaggle/genesis/lit2_staged/cell_2.py` — seeded data draw: corpus lattice,
  base/stage-new/reserved IRs, disjointness assertions, render, manifest.
- `kaggle/genesis/lit2_staged/cell_3.py` — feature blocks and the level probe.
- `kaggle/genesis/lit2_staged/cell_4.py` — cache load and merge, extraction of
  missing pairs, Gate 1 (identity/ambiguity).
- `kaggle/genesis/lit2_staged/cell_5.py` — Gate 2 audit at stage 1, keep-list
  carry-forward and freeze after that.
- `kaggle/genesis/lit2_staged/cell_6.py` — supervised arrays, warm start,
  early stop, cumulative metrics.
- `kaggle/genesis/lit2_staged/cell_7.py` — held verdict, per-axis errors,
  stage trend.
- `local/lit2/run_staged.py` — runs the same cells locally with the same two
  controls, so a stage can be debugged without paying for a remote run.
- `local/lit2/demo.py` — inference only: dry clip -> eyes -> warm-started
  weights -> knobs -> IR -> wet audio, with the ground-truth comparison.

The two controls, in full:

```python
STAGE = 2
STAGE_IN = "<path to stage 1 output folder>"
```

Everything else the notebook needs is in `STAGE_IN`.
