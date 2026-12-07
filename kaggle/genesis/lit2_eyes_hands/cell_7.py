# ══════════════════════════════════════════════════════════════════════════════
# CELL 7 — VERDICT (knobs first, sound second — both exact here)
# ══════════════════════════════════════════════════════════════════════════════
# With synthetic IRs the labels ARE the truth, so knob error and sound error
# are the same question asked twice: perfect knobs render the perfect IR
# (dev ~0 through the numpy twin), and any knob error shows up in the render.
# Reads, in order: (1) knob MAE vs the constant baseline, (2) per-IR held MAE,
# (3) voice spread, (4) resynthesis through the numpy twin.
import torch

model.load_state_dict(torch.load(str(CHECKPOINT_DIR / 'best_model.pt'),
                                 map_location='cpu'))
model.eval()
with torch.no_grad():
    _ptr = model(torch.tensor(Xn).to(device)).cpu().numpy()
    _phe = model(torch.tensor(Hn).to(device)).cpu().numpy()


def align_dev(ir_true, ir_pred):
    Lt, Lp = len(ir_true), len(ir_pred)
    lag = int(np.argmax(np.correlate(ir_true, ir_pred, mode='full'))) - (Lp - 1)
    al = ir_pred[-lag:-lag + Lt] if lag <= 0 else np.concatenate(
        [np.zeros(lag), ir_pred])[:Lt]
    al = np.pad(al, (0, max(0, Lt - len(al))))[:Lt]
    return float(np.abs(al - ir_true).max()), lag


print(f"\n{'='*68}\nLIT2 VERDICT — 10 synthetic IRs, knob-supervised\n{'='*68}")
mae_tr = float(np.abs(_ptr - Ytr).mean())
mae_he = float(np.abs(_phe - Yhe).mean())
print(f"(1) KNOB MAE  train {mae_tr:.4f} (constant {const_tr:.4f}) / "
      f"held {mae_he:.4f} (constant {const_he:.4f})")
print(f"    model beats constant by {const_he / max(mae_he, 1e-9):.1f}x on "
      f"the unseen voice")

print(f"\n(2) PER-IR HELD MAE (unseen voice):")
for n in IR_ORDER:
    m = np.array(Nhe) == n
    e = float(np.abs(_phe[m] - Yhe[m]).mean())
    print(f"    {n:9s} {e:.4f}  (n={m.sum()})")

print(f"\n(3) VOICE SPREAD (same IR across train voices — small = voice cancels):")
for n in IR_ORDER:
    m = np.array([nn == n for nn in Ntr])
    pm = _ptr[m].reshape(len(TRAIN_VOICES), -1, N_KNOBS)
    sp = float(np.abs(pm[0].mean(0) - pm[1].mean(0)).mean())
    print(f"    {n:9s} cross-voice gap {sp:.4f} knob units")

print(f"\n(4) RESYNTHESIS (numpy twin — labels are exact, so dev ~0 is reachable):")
_devs = []
for k in range(len(_phe)):
    true_ir = synthesize(np.clip(Yhe[k], 0.0, 1.0))
    pred_ir = synthesize(np.clip(_phe[k], 0.0, 1.0))
    dev, lag = align_dev(true_ir, pred_ir)
    _devs.append(dev)
_devs = np.array(_devs)
print(f"    held max-dev: mean {np.mean(_devs):.2e} / median "
      f"{np.median(_devs):.2e} / worst {np.max(_devs):.2e}")
print(f"    (with synthetic IRs there is no fit-residual floor to hide "
      f"behind — a far dev means the knobs are wrong, full stop)")

print(f"\n{'='*68}\nLIT2 VERDICT BINS\n{'='*68}")
print(f"  HANDS+EYES (pass) iff held knob MAE << constant ({const_he:.4f}), "
      f"voice gaps small, AND resynthesis median ~1e-3: the eyes carry the "
      f"chain and the hands render it.")
print(f"  EYES-WEAK (fail) iff held MAE ≈ constant or voice gaps large: the "
      f"features do not separate the IRs across voices. Back to cell_5's "
      f"table — the audit said which blocks carry what.")
print(f"  NOT PROVEN HERE: cross-recording transfer (same-clip pairings hold "
      f"content fixed by design), or mapping beyond these 10 points. Both are "
      f"the next rung, built on this one's weights and eyes.")
print(f"{'='*68}")
