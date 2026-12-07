# ══════════════════════════════════════════════════════════════════════════════
# CELL 7 — VERDICT (this stage, then the trend across stages)
# ══════════════════════════════════════════════════════════════════════════════
# Two readings, in this order:
#   (1) THIS STAGE on held-out voice x UNSEEN IR — the number this rung exists
#       for. Rung 1 quoted 0.0007 knob MAE, but that was unseen voice with
#       SEEN IRs: a lookup task. Here the IRs were never trained on.
#   (2) THE TREND across stages: IR count, epochs run, epoch of best, and knob
#       MAE. The expectation is MAE RISES as IRs multiply — each stage adds
#       harder points — while epochs-to-best stays bounded, which is what
#       inheriting weights is supposed to buy.
#
# With synthetic IRs the labels ARE the truth, so knob error and sound error
# are the same question twice: perfect knobs render the perfect IR through the
# numpy twin, and any knob error shows up in the render. The resynthesis check
# runs on the UNSEEN IRs, where the deviation is meaningful (a fitted-real
# residual floor does not apply here).
import numpy as np
import torch

with torch.no_grad():
    _tr_pred = model(_Xn.to(device)).cpu().numpy()
    _he_pred = model(_Hn.to(device)).cpu().numpy()
# the labels are torch tensors; numpy arithmetic needs them detached
_Ytr_np = np.asarray(_Ytr)
_Yhe_np = np.asarray(_Yhe)

print(f"\n{'='*68}\nLIT2-STAGED VERDICT — STAGE {STAGE}\n{'='*68}")

# ── (1) this stage ──────────────────────────────────────────────────────────
mae_tr = float(np.abs(_tr_pred - _Ytr_np).mean())
mae_he = float(np.abs(_he_pred - _Yhe_np).mean())
print(f"\n(1) KNOB MAE  train {mae_tr:.4f} (constant {const_tr:.4f}) / "
      f"held {mae_he:.4f} (constant {const_he:.4f})")
print(f"    model beats the constant baseline by "
      f"{const_he / max(mae_he, 1e-12):.1f}x on unseen voice x unseen IR")

_unseen = float(np.mean([np.abs(_he_pred[i] - _Yhe_np[i]).mean()
                         for i, n in enumerate(Nhe) if n in HELD_IR_ORDER]))
_seen = float(np.mean([np.abs(_he_pred[i] - _Yhe_np[i]).mean()
                       for i, n in enumerate(Nhe) if n in HELD_SEEN_IRS]))
print(f"\n    unseen IRs (never trained): {_unseen:.4f}   "
      f"seen IRs (same clips): {_seen:.4f}   "
      f"gap {_seen / max(_unseen, 1e-12):.2f}x")
print(f"    ^ this gap is the rung's real finding: rung 1's 0.0007 was the "
      f"seen-IR number.")

# Per-knob breakdown: the aggregate MAE hides whether the 17 old axes carry
# the tail axes or whether k17/k18 are noise the model cannot fit. Compare
# each axis error to the target's own spread — an axis error at (or above)
# the target std is a constant label, not a learned one.
print(f"\n    PER-KNOB HELD MAE (tail_lvl/tail_t60 are axes 17-18):")
_per = np.abs(_he_pred - _Yhe_np).mean(axis=0)
_std = _Yhe_np.std(axis=0)
for _i, _nm in enumerate(
        [f'tone{i}' for i in range(6)] + [f'echo{i}' for i in range(8)] +
        ['predelay', 'drive', 'mix', 'tail_lvl', 'tail_t60']):
    print(f"    {_nm:9s} err {_per[_i]:.4f}   target std {_std[_i]:.4f}")
print(f"    held tail dims on: {int((_Yhe_np[:, 17] > 0).sum())}/"
      f"{len(_Yhe_np)} pairs  (k17>0 marks a tailed IR)")

print(f"\n(2) PER-IR HELD MAE (unseen voice):")
for _n in HELD_EVAL_IRS:
    _idx = [i for i, m in enumerate(Nhe) if m == _n]
    _tag = "unseen" if _n in HELD_IR_ORDER else "seen  "
    print(f"    {_tag} {_n:10s} "
          f"{np.abs(_he_pred[_idx] - _Yhe_np[_idx]).mean():.4f}  "
          f"(n={len(_idx)})")

# ── (3) resynthesis through the numpy twin, on UNSEEN IRs ───────────────────
print(f"\n(3) RESYNTHESIS (numpy twin, unseen IRs — labels exact, dev ~0 "
      f"reachable):")


def align_dev(ir_true, ir_pred):
    Lt, Lp = len(ir_true), len(ir_pred)
    lag = int(np.argmax(np.correlate(ir_true, ir_pred, mode='full'))) - (Lp - 1)
    al = ir_pred[-lag:-lag + Lt] if lag <= 0 else np.concatenate(
        [np.zeros(lag), ir_pred])[:Lt]
    al = np.pad(al, (0, max(0, Lt - len(al))))[:Lt]
    return float(np.abs(al - ir_true).max())


_devs = []
for _i, _n in enumerate(Nhe):
    if _n not in HELD_IR_ORDER:
        continue
    _w = HELD_IR_WAVES[_n]
    _true = synthesize(ir_knobs(_n))
    _devs.append(align_dev(_true, synthesize(_he_pred[_i].astype(np.float32))))
_devs = np.array(_devs)
print(f"    held unseen-IR max-dev: mean {np.mean(_devs):.2e} / median "
      f"{np.median(_devs):.2e} / worst {np.max(_devs):.2e}")
print(f"    (calibration: a WRONG IR scores ~1.0; rung 1's ten IRs differ by a "
      f"median of 1.0 and their closest pair by 0.077)")

# ── (4) THE TREND across stages ─────────────────────────────────────────────
print(f"\n(4) STAGE TREND (epochs-to-converge and knob MAE):")
print(f"    {'stage':>5} {'train IRs':>10} {'pairs':>7} {'epochs':>7} "
      f"{'best@':>6} {'held MAE':>9} {'unseenIR':>9} {'seenIR':>8} {'warm':>5}")
for _m in _metrics:
    print(f"    {_m['stage']:>5} {_m['train_irs']:>10} {_m['train_pairs']:>7} "
          f"{_m['epochs_run']:>7} {_m['epoch_of_best']:>6} "
          f"{_m['held_mae']:>9.4f} {_m['unseen_ir_mae']:>9.4f} "
          f"{_m['seen_ir_mae']:>8.4f} {str(_m['warm']):>5}")
print(f"    knob MAE should RISE as IRs multiply — each stage is a harder "
      f"mapping. Epochs-to-best staying bounded is the relay working.")

print(f"\n{'='*68}\nVERDICT BINS\n{'='*68}")
print("  PASS  iff held MAE << constant AND the unseen-IR MAE is within a small "
      "factor of the seen-IR MAE (the model is not just memorising training "
      "points).")
print("  TIGHT iff held MAE is near constant: the eyes carry the chain but the "
      "hands cannot resolve this many IRs. That is a knob-count problem, not a "
      "feature problem — and it is the expected place this rung could stall.")
print("  NOT PROVEN HERE: real chains (rung 3 — tools/ir_bank.py + fit_knobs.py "
      "are ready), cross-recording transfer, and any audio path. Input stays a "
      "dry clip; output stays 19 numbers (17 rung-1 knobs + tail level/T60).")