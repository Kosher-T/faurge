# ══════════════════════════════════════════════════════════════════════════════
# CELL 5 — WHICH EYES (audited once at stage 1, then FROZEN)
# ══════════════════════════════════════════════════════════════════════════════
# Why frozen: the relay inherits weights, and weights are only transferable if
# the input width never changes. Re-auditing at every stage could drop a block
# and silently invalidate the previous stage's weights. So stage 1 audits and
# writes keep_frozen.json; stages 2-4 load it and only re-print the audit as a
# diagnostic.
#
# The audit is rung 1's, unchanged: per block, IR-sensitivity against
# voice-dependence, keep at ratio >= 3, weak-keep only with a named reason,
# cut below 1.5 — plus the level column, which rung 1 needed seven rounds to
# discover (four eyes were reporting loudness, not the chain, and gate 2's
# ratio was structurally blind to it because a gain shift inflates numerator
# and denominator together).
import json

WEAK_KEEP = {}   # rung 1 needed three entries here; on the frozen stage-1 set
                 # nothing qualified, and inventing reasons now would be
                 # exactly the fitting-the-gate move this rung avoids.


def block_stats(CACHE, clips, ir_names, blocks):
    """Per block: how much the IR moves it, and how much the voice moves it.

    Both are standard deviations taken along the axis that should NOT matter:
    IR-sensitivity spreads over IRs within a clip, voice-dependence spreads
    over clips within an IR. A block that moves with the IR and not with the
    voice is carrying the chain."""
    def slab(key, block):
        lo, hi = _offsets[block]
        return CACHE[key][lo:hi]

    sens, dep = {}, {}
    for b in blocks:
        s = v = 0.0
        for i, c in enumerate(clips):
            rows = np.array([slab(clip_key(c[0], c[2], c[3], n), b)
                             for n in ir_names])
            s += float(rows.std(axis=0).mean())
        for n in ir_names:
            cols = np.array([slab(clip_key(c[0], c[2], c[3], n), b)
                             for c in clips])
            v += float(cols.std(axis=0).mean())
        sens[b] = s / len(clips)
        dep[b] = v / len(ir_names)
    return sens, dep


# The frozen list must be READ FROM THE PREVIOUS STAGE and carried forward,
# not merely written here. Reading only KEEP_PATH (in STAGE_OUT) meant stage 2
# re-audited, the kept set changed, the input width changed, and the inherited
# weights no longer fit — the relay silently degraded into four cold starts.
_keep_src = None
for _cand in ([Path(STAGE_IN)] if STAGE_IN else []) + [Path(STAGE_OUT)]:
    if (_cand / 'keep_frozen.json').exists():
        _keep_src = _cand
        break
FROZEN = _keep_src is not None and FREEZE_KEEP
if FROZEN and _keep_src != Path(STAGE_OUT):
    KEEP_PATH.write_text((_keep_src / 'keep_frozen.json').read_text())
    print(f"keep list carried forward from {_keep_src} → {KEEP_PATH}")

if RUN_GATE2 and not FROZEN:
    print(f"\n{'='*68}\nGATE 2 — correlation audit (stage 1, then frozen)\n{'='*68}")
    sens, dep = block_stats(CACHE, TRAIN_CLIPS, IR_ORDER, GB)
    KEEP, table = [], []
    for b in GB:
        r = sens[b] / max(dep[b], 1e-12)
        lvl = (LEVEL_CHANGE or {}).get(b)
        if lvl is not None and lvl > LEVEL_MAX_CHANGE:
            verdict = f"CUT (level-dependent: delta moves {lvl:.2f})"
        elif r >= 3.0:
            verdict, KEEP = "KEEP", KEEP + [b]
        elif r >= 1.5 and b in WEAK_KEEP:
            verdict, KEEP = f"WEAK-keep ({WEAK_KEEP[b]})", KEEP + [b]
        elif r >= 1.5:
            verdict = "CUT (weak, no named reason)"
        else:
            verdict = "CUT"
        table.append((b, sens[b], dep[b], r, verdict))
    print(f"{'block':<10} {'IR-sens':>11} {'Voice':>11} {'ratio':>7} "
          f"{'lvl':>8}  verdict")
    for b, s, v, r, vd in table:
        print(f"{b:<10} {s:11.4f} {v:11.4f} {r:7.2f} "
              f"{(LEVEL_CHANGE or {}).get(b, float('nan')):8.4f}  {vd}")
    assert len(KEEP) >= 5, (
        f"only {len(KEEP)} blocks survived — the eyes do not carry the chain. "
        f"Do NOT train; fix the extractors or the IRs first.")
    KEEP_ORDER = [b for b in GB if b in KEEP]
    with open(KEEP_PATH, 'w') as f:
        json.dump({"keep": KEEP_ORDER, "level_safe": LEVEL_SAFE,
                   "level_change": LEVEL_CHANGE, "cand_dim": CAND_DIM,
                   "table": {b: [s, v, r] for b, s, v, r, _ in table}}, f, indent=1)
    print(f"\nkept {len(KEEP_ORDER)}/{len(GB)} blocks, FROZEN → {KEEP_PATH}")
elif FROZEN:
    _fz = json.load(open(_keep_src / 'keep_frozen.json'))
    KEEP_ORDER = _fz["keep"]
    print(f"GATE 2 frozen from stage 1: {len(KEEP_ORDER)} blocks, "
          f"{CAND_DIM} candidate dims (re-audit skipped — weights inherit)")
    sens, dep = block_stats(CACHE, TRAIN_CLIPS, IR_ORDER, GB)
    _now = sorted(((sens[b] / max(dep[b], 1e-12), b) for b in GB), reverse=True)
    print(f"  [diagnostic] ratios now vs frozen: " +
          ", ".join(f"{b} {r:.2f}{'' if b in KEEP_ORDER else '*'}"
                    for r, b in _now[:6]) +
          "  (* = cut at stage 1)")
else:
    KEEP_ORDER = [b for b in GB if (LEVEL_SAFE is None or b in LEVEL_SAFE)]
    print("GATE 2 skipped — using the level-safe blocks")

KEEP_IDX = np.array([_offsets[b] for b in KEEP_ORDER], dtype=object)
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
    out = {}
    for n in names:
        if n in IRS:
            out[n] = ir_knobs(n)
        else:
            d = HELD_IRS[n]
            out[n] = np.array([float(v) for v in d["tone"]] +
                              [float(v) for v in d["echo"]] +
                              [float(d["predelay"]), float(d["drive"]),
                               float(d["mix"]),
                               float(d.get("tail_level", 0.0)),
                               float(d.get("t60", 0.0))], dtype=np.float32)
    return out


print("cell_5 ready: kept_vector(flat), knob_labels(names), KEEP_ORDER")