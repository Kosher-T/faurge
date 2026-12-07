# ══════════════════════════════════════════════════════════════════════════════
# CELL 5 — GATE 2 (correlation audit: IR-sensitivity vs voice-dependence)
# ══════════════════════════════════════════════════════════════════════════════
# For each eye block, two numbers on the TRAIN matrix from cell_4:
#   IR-sensitivity   spread across the 10 IRs, same clip (mean over clips).
#                    Does this eye move when the CHAIN changes?
#   Voice-dependence spread across train clips, same IR (mean over IRs).
#                    Does it move when the CONTENT changes?
# Rule (stated once, enforced here):
#   ratio >= 3.0              KEEP
#   1.5 <= ratio < 3.0        keep ONLY with a named reason recorded below
#                             (flat/bands: near-bar and stable; hf: the sole
#                             exciter eye). Anything else in this band is CUT.
#   ratio < 1.5               CUT.
# Local pre-run predicted: 14 KEEP, flat/bands/hf WEAK-keep, kurt/thd/Tier-2-
# blind/F0/formants/SNR/HNR CUT. This cell re-derives it on Kaggle data; if a
# prediction flips, the Kaggle number wins and the writeup says so.
#
# Output: the kept eye vector per pair (concatenated in KEEP_ORDER), the
# decision table, and the knob labels (exact by construction — synthetic IRs).
import json

WEAK_KEEP = {'flat_d': 'near-bar (2.49 locally) and stable; carries comb info',
             'bands_d': 'near-bar (2.59) and stable; robust EQ fingerprint',
             'hf_d': 'the SOLE exciter eye (1.69); moves 2-3x for drive'}


def block_spreads(D, clips, blocks):
    sens, dep = {}, {}
    for b in blocks:
        s = np.mean([np.array([D[(i, n)][b] for n in IR_ORDER]).std(axis=0).mean()
                     for i in range(len(clips))])
        v = np.mean([np.array([D[(i, n)][b] for i in range(len(clips))]).std(axis=0).mean()
                     for n in IR_ORDER])
        sens[b], dep[b] = float(s), float(v)
    return sens, dep


if RUN_GATE2:
    print(f"\n{'='*68}\nGATE 2 — correlation audit (train matrix)\n{'='*68}")
    sens, dep = block_spreads(TR, TRAIN_CLIPS, BLOCKS)
    KEEP, table = [], []
    for b in BLOCKS:
        r = sens[b] / max(dep[b], 1e-12)
        lvl = (LEVEL_CHANGE or {}).get(b)
        if b in ('f0', 'formants', 'snrhnr', 'mfcc_abs'):
            verdict = "CUT (audit-band: voice, not chain)"
        elif lvl is not None and lvl > LEVEL_MAX_CHANGE:
            # The ratio above CANNOT catch this one: scaling a clip moves the
            # IR-sensitivity and the voice-dependence together, so a level-
            # reporting block still scores well. It only shows up when you
            # change the gain and ask whether the block's answer changes.
            verdict = f"CUT (level-dependent: delta moves {lvl:.2f} at gain " \
                      f"x{LEVEL_PROBE_GAIN})"
        elif r >= 3.0:
            verdict, KEEP = "KEEP", KEEP + [b]
        elif r >= 1.5 and b in WEAK_KEEP:
            verdict, KEEP = f"WEAK-keep ({WEAK_KEEP[b]})", KEEP + [b]
        elif r >= 1.5:
            verdict = "CUT (weak, no named reason)"
        else:
            verdict = "CUT"
        table.append((b, sens[b], dep[b], r, verdict))
    print(f"{'block':<10} {'IR-sens':>9} {'Voice':>9} {'ratio':>7} {'lvl':>8}  verdict")
    for b, s, v, r, vd in table:
        lv = f"{(LEVEL_CHANGE or {}).get(b, float('nan')):8.4f}"
        print(f"{b:<10} {s:9.4f} {v:9.4f} {r:7.2f} {lv}  {vd}")
    KEEP_ORDER = [b for b in BLOCKS if b in KEEP]
    print(f"\nkept {len(KEEP_ORDER)}/{len(BLOCKS)} blocks: "
          f"{', '.join(KEEP_ORDER)}")
    assert len(KEEP_ORDER) >= 5, (
        f"only {len(KEEP_ORDER)} blocks survived the audit — the eyes do not "
        f"carry the chain on this data. Do NOT train; fix the extractors or "
        f"the IRs first.")
    # the Tier-2 blind estimators must stay cut unless they EARN it here
    _t2kept = [b for b in KEEP_ORDER if b.startswith('t2_')]
    if _t2kept:
        print(f"  NOTE: Tier-2 blocks survived here ({_t2kept}) after failing "
              f"locally — trust this number, it was measured on Kaggle data, "
              f"and say so in the writeup.")
    with open(DATA_DIR / 'gate2.json', 'w') as f:
        json.dump({"keep": KEEP_ORDER,
                   "level_change": LEVEL_CHANGE,
                   "table": {b: [s, v, r] for b, s, v, r, _ in table}}, f, indent=1)
else:
    print("GATE 2 skipped (RUN_GATE2=False) — using the local keep list blind.")
    _fallback = ['ltas_d', 'cent_d', 'bw_d', 'roll_d', 'slope_d', 'zcr_d',
                 'env_d', 'ceps_d', 'gd_d', 'mfcc_d', 'qcep_d', 'lag_ms',
                 'flux_d', 'skew_d', 'flat_d', 'bands_d', 'hf_d']
    # still honour the level probe — it is not an opinion, it is measured
    KEEP_ORDER = [b for b in _fallback
                  if LEVEL_SAFE is None or b in LEVEL_SAFE]
    if len(KEEP_ORDER) < len(_fallback):
        print(f"  level probe removed "
              f"{sorted(set(_fallback) - set(KEEP_ORDER))} from the fallback")

print(f"\nkept eye dim: "
      f"{sum(np.atleast_1d(TR[(0, IR_ORDER[0])][b]).size for b in KEEP_ORDER)}")


def kept_vector(d):
    return np.concatenate([np.atleast_1d(d[b]).ravel() for b in KEEP_ORDER]
                          ).astype(np.float32)


def knob_labels():
    return {n: ir_knobs(n) for n in IR_ORDER}


print("cell_5 ready: kept_vector(d), knob_labels(), KEEP_ORDER")
