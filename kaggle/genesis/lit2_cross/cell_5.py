# ══════════════════════════════════════════════════════════════════════════════
# CELL 5 — KEEP LIST (carried verbatim from s4; audited, never re-frozen) + slicers
# ══════════════════════════════════════════════════════════════════════════════
# The warm start is strict: same blocks, same order, same input width. So the
# keep list is not re-decided here. s4 chose it under its own gate 2 and the
# weights in s4's best_model.pt are only meaningful against exactly that list.
# This cell COPIES keep_frozen.json forward (provenance intact) and audits it
# on the new cross pairs as a REPORT — if cross pairs changed which blocks
# matter, that is a finding for the next rung's redesign, not a reason to move
# the goalposts under a warm start.
import json

KEEP_ORDER = list(KEEP_S4)
assert KEEP_ORDER, "s4 keep list is empty — wrong STAGE_IN?"
# cell_4 already built the candidate layout (GB) from the same eye pipeline;
# the keep list must be a subset of it, in the SAME order as the frozen file.
_missing_keep = [b for b in KEEP_ORDER if b not in GB]
assert not _missing_keep, (
    f"kept blocks {_missing_keep} are not candidate blocks in this rung — the "
    f"eye pipeline changed. The warm start is invalid; stop and fix cell_3.")
assert list(KEEP_ORDER) == list(json.load(
    open(STAGE_IN / 'keep_frozen.json'))['keep']), "keep order drifted on read"

KEEP_PATH.write_text((STAGE_IN / 'keep_frozen.json').read_text())
print(f"keep list carried verbatim from s4 → {KEEP_PATH} "
      f"({len(KEEP_ORDER)} blocks)")

# ── report-only audit on cross pairs (STAGE 2) / anchors (STAGE 1) ───────────
_AUDIT_TRIPLES = CROSS_TRAIN_TRIPLES if STAGE >= 2 else TRAIN_TRIPLES
_AUDIT_TAG = ("cross pairs" if STAGE >= 2 else "same-clip anchors")


def _flat_of(triple):
    return CACHE[pair_key(*triple)]


_pairs_per_aim = {}
for (i, j, n) in _AUDIT_TRIPLES:
    _pairs_per_aim.setdefault((i, j), set()).add(n)
_x_ir_pairs = sum(1 for v in _pairs_per_aim.values() if len(v) >= 2)
print(f"audit set: {len(_AUDIT_TRIPLES)} vectors over "
      f"{len(_pairs_per_aim)} (dry,aim) pairs "
      f"({_x_ir_pairs} with >=2 IRs), [{_AUDIT_TAG}]")

print(f"\n{'block':<10} {'IR-sens':>10} {'pair-spread':>12}  verdict")
_audit_rows = []
for _b in KEEP_ORDER:
    lo, hi = _offsets[_b]
    _mats = {}
    for (i, j, n) in _AUDIT_TRIPLES:
        _mats.setdefault((i, j), []).append(CACHE[pair_key(i, j, n)][lo:hi])
    _sens = np.mean([np.array(v).std(axis=0).mean()
                     for v in _mats.values() if len(v) >= 2]) \
        if _x_ir_pairs else float('nan')
    _spread = np.array([v[0] for v in _mats.values()]).std(axis=0).mean()
    _audit_rows.append((_b, float(_sens), float(_spread)))
    print(f"{_b:<10} {_sens:10.4f} {_spread:12.4f}  "
          f"{'flat' if _spread < 1e-9 else 'live'}")
with open(CHECKPOINT_DIR / 'keep_audit_cross.json', 'w') as _f:
    json.dump({b: {"ir_sens": s, "pair_spread": p}
               for b, s, p in _audit_rows}, _f, indent=1)
print(f"\nreport only — the keep list does NOT move in this rung. "
      f"audit → {CHECKPOINT_DIR / 'keep_audit_cross.json'}")

KEPT_DIM = int(sum(_offsets[b][1] - _offsets[b][0] for b in KEEP_ORDER))
print(f"\nkept eye dim: {KEPT_DIM} from {len(GB)} candidate blocks")


def kept_vector(flat_vec):
    """Slice the kept blocks out of a cached flat candidate vector."""
    parts = []
    for b in KEEP_ORDER:
        lo, hi = _offsets[b]
        parts.append(flat_vec[lo:hi])
    return np.concatenate(parts).astype(np.float32)


def knob_labels(names):
    return {n: IR_KNOBS[n] for n in names}
