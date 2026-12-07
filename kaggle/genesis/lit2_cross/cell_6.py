# ══════════════════════════════════════════════════════════════════════════════
# CELL 6 — FINE-TUNE ON ANCHORS + CROSS PAIRS (strict warm start from s4)
# ══════════════════════════════════════════════════════════════════════════════
# What the loss is asked to do here, in one sentence: keep the same-clip
# inversion intact (anchors) while extending it to pairs whose dry and aim
# content differ (cross). The two live in ONE knob-MSE sum; the report keeps
# them separate so "the cross mapping learned" and "the anchors were not
# sacrificed" are two readings, not one averaged blur.
#
# PATIENCE TRACKS HELD CROSS MAE. That is the rung's question. Same-clip held
# MAE is printed at every checkpoint as the forgetting watch (docs gate 3:
# drift > 0.03 above s4's measured 0.1223 is the alarm).
#
# STAGE 1 (anchors only) exists to prove the warm start lands at s4's losses
# before any cross pair enters: if it cannot reproduce ~0.12 held MAE on its
# own training distribution, the problem is the port, not the new pairs.
import json
import time
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path as _Path


class GenesisCross(nn.Module):
    def __init__(self, in_dim, hidden=HIDDEN_DIM, out_dim=N_KNOBS):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden, out_dim)
        self.out = nn.Sigmoid()   # knobs are 0..1 by contract

    def forward(self, x):
        return self.out(self.head(self.net(x)))


def build(triples, tag, ir_names):
    """(dry, aim, ir) triples → kept-eye features + exact knob labels."""
    X = np.array([kept_vector(CACHE[pair_key(i, j, n)])
                  for (i, j, n) in triples], dtype=np.float32)
    labs = knob_labels(ir_names)
    Y = np.array([labs[n] for _, _, n in triples], dtype=np.float32)
    K = np.array([i == j for (i, j, _) in triples], dtype=bool)
    assert np.all(np.isfinite(X)), f"{tag} features non-finite — fix cell_3"
    assert np.all(np.isfinite(Y)), f"{tag} labels non-finite — fix cell_2"
    return X, Y, [n for _, _, n in triples], K


print("Building supervised arrays (kept eyes -> exact knob labels):")
Xtr, Ytr, Ntr, Ktr = build(TRAIN_TRIPLES + CROSS_TRAIN_TRIPLES,
                           "train", IR_ORDER + HELD_IR_ORDER + HELD_SEEN_IRS)
Xhe, Yhe, Nhe, Khe = build(HELD_TRIPLES + CROSS_HELD_TRIPLES,
                           "held-out voice x held/cross", HELD_EVAL_IRS)
print(f"  train {Xtr.shape} (same {int(Ktr.sum())}, cross {int((~Ktr).sum())})   "
      f"held {Xhe.shape} (same {int(Khe.sum())}, cross {int((~Khe).sum())})")

# Normalizer: TRAIN ONLY, frozen, applied to held-out.
x_min, x_rng = Xtr.min(axis=0), (Xtr.max(axis=0) - Xtr.min(axis=0))
x_rng[x_rng < 1e-9] = 1.0
Xn = ((Xtr - x_min) / x_rng).astype(np.float32)
Hn = ((Xhe - x_min) / x_rng).astype(np.float32)
print(f"  normalized: train [{Xn.min():.3f}, {Xn.max():.3f}]  "
      f"held [{Hn.min():.3f}, {Hn.max():.3f}] (unclipped, reported)")

# A warm start inherits WEIGHTS, not the previous scaler — the new scaler was
# fit on a wider pair population (cross features stretch the ranges), so the
# first epochs re-settle the input scale. The reference numbers in cell_7 are
# both measured through their own model's scaler, so the drift watch is fair.
torch.manual_seed(RNG_SEED)
np.random.seed(RNG_SEED)
model = GenesisCross(Xn.shape[1]).to(device)
print(f"Model: {Xn.shape[1]} → {HIDDEN_DIM} → {HIDDEN_DIM} → {N_KNOBS}, "
      f"{sum(p.numel() for p in model.parameters()):,} params")

_warm_from = _Path(STAGE_IN) / 'best_model.pt'
WARMED = False
if WARM_START and _warm_from.exists():
    _sd = torch.load(str(_warm_from), map_location='cpu', weights_only=True)
    try:
        model.load_state_dict(_sd)
        WARMED = True
    except RuntimeError as e:
        raise RuntimeError(
            f"warm start REJECTED — s4 weights do not fit this model ({e}). "
            f"The keep list or HIDDEN_DIM drifted; this rung cannot trade "
            f"width. Fix cells 1/5, do not silently re-initialise.")
    print(f"  warm started (strict) from {_warm_from}")
else:
    raise RuntimeError(f"missing s4 weights at {_warm_from} — STAGE_IN is not "
                       f"the s4 stage folder")

# Constant baselines, per pair kind — the bar each kind is measured against.
CONST = Ytr.mean(axis=0)
const_tr = float(np.abs(CONST - Ytr[Ktr]).mean())
const_x_tr = float(np.abs(CONST - Ytr[~Ktr]).mean()) if (~Ktr).any() else float('nan')
const_he = float(np.abs(CONST - Yhe[Khe]).mean())
const_x_he = float(np.abs(CONST - Yhe[~Khe]).mean()) if (~Khe).any() else float('nan')
print(f"Constant baseline (mean of train labels): same-clip MAE "
      f"{const_tr:.4f} / held {const_he:.4f} | cross MAE {const_x_tr:.4f} / "
      f"held {const_x_he:.4f}")

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
criterion = nn.MSELoss()
_Xn, _Hn = torch.tensor(Xn), torch.tensor(Hn)
_Ytr, _Yhe = torch.tensor(Ytr), torch.tensor(Yhe)
_Hcross = torch.tensor(~Khe) if (~Khe).any() else None
_Hsame = torch.tensor(Khe)

best, stale = float('inf'), 0
best_epoch = 0
_t0 = time.time()
for epoch in range(EPOCHS):
    model.train()
    perm = np.random.RandomState(RNG_SEED + epoch).permutation(len(_Xn))
    tl, nb = 0.0, 0
    for s in range(0, len(_Xn), BATCH_SIZE):
        b = perm[s:s + BATCH_SIZE]
        loss = criterion(model(_Xn[b].to(device)), _Ytr[b].to(device))
        optimizer.zero_grad()
        loss.backward()
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"knob-MSE went NaN at epoch {epoch + 1} — the torch twin is "
                f"not in this loop, so this is the model or the data, not the "
                f"synth.")
        optimizer.step()
        tl += loss.item() * len(b)
        nb += len(b)
    tl /= nb
    model.eval()
    with torch.no_grad():
        _hpred = model(_Hn.to(device)).cpu()
        v_same = float(np.abs(_hpred[_Hsame] - _Yhe[_Hsame]).mean())
        v_cross = (float(np.abs(_hpred[_Hcross] - _Yhe[_Hcross]).mean())
                   if _Hcross is not None else float('nan'))
    _pat = v_cross if _Hcross is not None else v_same
    scheduler.step()
    if _pat < best:
        best, stale, best_epoch = _pat, 0, epoch + 1
        torch.save(model.state_dict(), str(MODEL_PATH))
    else:
        stale += 1
    if (epoch + 1) % 250 == 0 or epoch == 0:
        print(f"  epoch {epoch + 1:>4}/{EPOCHS}  train MSE {tl:.6f}  "
              f"held same {v_same:.4f} cross {v_cross:.4f}  "
              f"lr={scheduler.get_last_lr()[0]:.2e}  best {best:.4f} @ "
              f"{best_epoch}")
    if stale >= PATIENCE:
        print(f"  early stop at epoch {epoch + 1} (best was epoch {best_epoch})")
        break
_epochs_run = epoch + 1
_secs = time.time() - _t0
model.load_state_dict(torch.load(str(MODEL_PATH), map_location='cpu',
                                 weights_only=True))
model.eval()
np.savez(str(MODEL_PATH.parent / 'scaler.npz'), x_min=x_min, x_rng=x_rng)
with torch.no_grad():
    _he_pred = model(_Hn.to(device)).cpu().numpy()
_Yhe_np = np.asarray(_Yhe)
# Pair-kind split for the verdict, and the pack-script aggregate on ALL held
# rows. scripts/pack_genesis_scaler.py rebuilds x_min/x_rng from the train
# cache and rescored every held row; it compares `held_mae` and
# `unseen_ir_mae` to these logs at 5e-4. Logging the same-clip subset as
# `held_mae` would make the packer's self-verify fail on a correct model.
_same_mae = float(np.abs(_he_pred[Khe] - _Yhe_np[Khe]).mean())
_cross_mae = (float(np.abs(_he_pred[~Khe] - _Yhe_np[~Khe]).mean())
              if (~Khe).any() else float('nan'))
_all_mae = float(np.abs(_he_pred - _Yhe_np).mean())
_const_all = float(np.abs(CONST - Yhe).mean())
print(f"\nSTAGE {STAGE} (cross-{STAGE}): epochs run {_epochs_run}, best at "
      f"epoch {best_epoch}; held same-clip MAE {_same_mae:.4f} "
      f"(constant {const_he:.4f}) / held CROSS MAE {_cross_mae:.4f} "
      f"(constant {const_x_he:.4f})")
print(f"  packer rows: all held MAE {_all_mae:.4f} (constant {_const_all:.4f})")
print(f"  wall clock {_secs / 60:.1f} min   train pairs {len(Xtr)}")

# ── append this stage to the cumulative metrics chain (pack-script shape) ────
_metrics = []
if METRICS_PATH.exists():
    _metrics = json.load(open(METRICS_PATH))
elif STAGE_IN and (_Path(STAGE_IN) / 'cumulative_metrics.json').exists():
    _metrics = json.load(open(_Path(STAGE_IN) / 'cumulative_metrics.json'))
_per_ir = {}
for _i, _n in enumerate(Nhe):
    _per_ir.setdefault(_n, []).append(
        float(np.abs(_he_pred[_i] - _Yhe_np[_i]).mean()))
# Row-weighted, NOT mean-of-per-IR-means: the packer averages over held rows,
# and cross pairs give each IR an uneven row count (4 draws per pair), so the
# two definitions differ by more than the packer's 5e-4 tolerance.
_unseen_rows = [i for i, _n in enumerate(Nhe) if _n in HELD_IR_ORDER]
_seen_rows = [i for i, _n in enumerate(Nhe) if _n in HELD_SEEN_IRS]
_metrics = [m for m in _metrics if m.get("stage") != f"cross-{STAGE}"]
_metrics.append({
    "stage": f"cross-{STAGE}",
    "train_irs": len(IR_ORDER), "held_irs": len(HELD_EVAL_IRS),
    "train_clips": len(TRAIN_CLIPS), "train_pairs": int(len(Xtr)),
    "cross_train_pairs": int((~Ktr).sum()),
    "epochs_run": int(_epochs_run), "epoch_of_best": int(best_epoch),
    "best_val_mse": float(best),
    "held_mae": _all_mae,                 # packer's row set (ALL held rows)
    "held_same_mae": _same_mae,
    "held_cross_mae": None if np.isnan(_cross_mae) else _cross_mae,
    "const_mae": _const_all,
    "const_same_mae": const_he,
    "const_cross_mae": None if np.isnan(const_x_he) else const_x_he,
    "warm": bool(WARMED), "kept_dim": int(KEPT_DIM),
    "per_ir_mae": {k: float(np.mean(v)) for k, v in sorted(_per_ir.items())},
    "unseen_ir_mae": float(np.abs(_he_pred[_unseen_rows]
                                  - _Yhe_np[_unseen_rows]).mean())
    if _unseen_rows else None,
    "seen_ir_mae": float(np.abs(_he_pred[_seen_rows]
                                - _Yhe_np[_seen_rows]).mean())
    if _seen_rows else None,
    "minutes": round(_secs / 60, 1),
})
_metrics.sort(key=lambda m: str(m["stage"]))
with open(METRICS_PATH, 'w') as f:
    json.dump(_metrics, f, indent=1)
print(f"  metrics → {METRICS_PATH} (entries: "
      f"{[m['stage'] for m in _metrics]})")
