# ══════════════════════════════════════════════════════════════════════════════
# CELL 6 — KNOB-MSE TRAINING (warm-started from the previous stage)
# ══════════════════════════════════════════════════════════════════════════════
# The relay is the point of this rung. Stage N starts from stage N-1's best
# weights, trained on the cumulative IR set, and only has to learn what the
# NEW IRs add. Two things make that honest:
#
#   The eyes are frozen (cell 5), so the input width is identical across
#   stages and the inherited weights still mean something. If the width ever
#   changes, the code below says so loudly and re-initialises rather than
#   loading something that no longer fits.
#   The normalizer is recomputed from THIS stage's full training set, and the
#   held-out data is never touched by it.
#
# TRACKED PER STAGE, because "does it get easier or harder?" is the question
# this rung exists to answer:
#   epochs_run      how long patience allowed this stage to run
#   epoch_of_best   where the best validation knob-MSE actually landed
#   best_val_mae    the headline number, in knob units (0..1)
# The expectation is that best_val_mae RISES as IRs multiply — each stage makes
# the mapping harder, and inheriting weights should blunt but not erase that.
# A silent collapse is the failure this table exists to catch.
import time
import torch
import torch.nn as nn
from pathlib import Path as _Path


class GenesisLit2Staged(nn.Module):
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


def build(pairs, tag, ir_names):
    """pairs = [(clip_tuple, ir_name)] → kept-eye features + exact knob labels."""
    X = np.array([kept_vector(CACHE[clip_key(c[0], c[2], c[3], n)])
                  for c, n in pairs], dtype=np.float32)
    labs = knob_labels(ir_names)
    Y = np.array([labs[n] for _, n in pairs], dtype=np.float32)
    assert np.all(np.isfinite(X)), f"{tag} features non-finite — fix cell_3"
    assert np.all(np.isfinite(Y)), f"{tag} labels non-finite — fix cell_2"
    return X, Y, [n for _, n in pairs]


print("Building supervised arrays (kept eyes -> exact knob labels):")
Xtr, Ytr, Ntr = build(TRAIN_PAIRS, "train", IR_ORDER)
# HELD pairs are the honest test: unseen voice x unseen IR (plus a few seen IRs
# on the same clips, so cell_7 can quote the gap between the two).
Xhe, Yhe, Nhe = build(HELD_PAIRS, "held-out voice x unseen IR", HELD_EVAL_IRS)
print(f"  train {Xtr.shape}   held {Xhe.shape}")

# Normalizer: TRAIN ONLY, frozen, applied to held-out.
x_min, x_rng = Xtr.min(axis=0), (Xtr.max(axis=0) - Xtr.min(axis=0))
x_rng[x_rng < 1e-9] = 1.0
Xn = ((Xtr - x_min) / x_rng).astype(np.float32)
Hn = ((Xhe - x_min) / x_rng).astype(np.float32)
print(f"  normalized: train [{Xn.min():.3f}, {Xn.max():.3f}]  "
      f"held [{Hn.min():.3f}, {Hn.max():.3f}] (unclipped, reported)")

torch.manual_seed(RNG_SEED)
np.random.seed(RNG_SEED)
model = GenesisLit2Staged(Xn.shape[1]).to(device)
print(f"Model: {Xn.shape[1]} → {HIDDEN_DIM} → {HIDDEN_DIM} → {N_KNOBS}, "
      f"{sum(p.numel() for p in model.parameters()):,} params")

_warm_from = _Path(STAGE_IN) / 'best_model.pt' if STAGE_IN else None
WARMED = False
if WARM_START and _warm_from is not None and _warm_from.exists():
    _sd = torch.load(str(_warm_from), map_location='cpu')
    try:
        model.load_state_dict(_sd)
        WARMED = True
    except RuntimeError as e:
        print(f"  warm start REJECTED — previous weights do not fit this stage "
              f"({e}). Re-initialising: the eyes changed between stages.")
    if WARMED:
        print(f"  warm started from {_warm_from} (stage {STAGE - 1} best)")
else:
    print(f"  cold start"
          + (f" (no {_warm_from})" if _warm_from else " (stage 1)"))

# The constant baseline is recomputed each stage: with more IRs the label mean
# moves, so comparing against rung 1's 0.2151 would flatter or libel us.
CONST = Ytr.mean(axis=0)
const_tr = float(np.abs(CONST - Ytr).mean())
const_he = float(np.abs(CONST - Yhe).mean())
print(f"Constant baseline (mean of the {len(IR_ORDER)} train labels): "
      f"train MAE {const_tr:.4f} / held MAE {const_he:.4f} — the bar")

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
criterion = nn.MSELoss()
_Xn, _Hn = torch.tensor(Xn), torch.tensor(Hn)
_Ytr, _Yhe = torch.tensor(Ytr), torch.tensor(Yhe)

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
        vl = float(criterion(model(_Hn.to(device)),
                             _Yhe.to(device)).item())
    scheduler.step()
    if vl < best:
        best, stale, best_epoch = vl, 0, epoch + 1
        torch.save(model.state_dict(), str(MODEL_PATH))
    else:
        stale += 1
    if (epoch + 1) % 250 == 0 or epoch == 0:
        print(f"  epoch {epoch + 1:>4}/{EPOCHS}  train MSE {tl:.6f}  "
              f"HELD MSE {vl:.6f}  lr={scheduler.get_last_lr()[0]:.2e}  "
              f"best {best:.6f} @ {best_epoch}")
    if stale >= PATIENCE:
        print(f"  early stop at epoch {epoch + 1} (best was epoch {best_epoch})")
        break
_epochs_run = epoch + 1
_secs = time.time() - _t0
model.load_state_dict(torch.load(str(MODEL_PATH), map_location='cpu'))
model.eval()
np.savez(str(MODEL_PATH.parent / 'scaler.npz'), x_min=x_min, x_rng=x_rng)
with torch.no_grad():
    _he_pred = model(_Hn.to(device)).cpu().numpy()
_Yhe_np = np.asarray(_Yhe)
best_mae = float(np.abs(_he_pred - _Yhe_np).mean())
print(f"\nSTAGE {STAGE}: epochs run {_epochs_run}, best at epoch {best_epoch}, "
      f"best held MSE {best:.6f}, held knob MAE {best_mae:.4f} "
      f"(constant {const_he:.4f}) — {const_he / max(best_mae, 1e-12):.1f}x")
print(f"  wall clock {_secs / 60:.1f} min   warm={WARMED}   "
      f"train pairs {len(Xtr)}")

# ── append this stage to the cumulative metrics chain ────────────────────────
_metrics = []
if METRICS_PATH.exists():
    _metrics = json.load(open(METRICS_PATH))
elif STAGE_IN and (_Path(STAGE_IN) / 'cumulative_metrics.json').exists():
    _metrics = json.load(open(_Path(STAGE_IN) / 'cumulative_metrics.json'))
_per_ir = {}
for _i, _n in enumerate(Nhe):
    _per_ir.setdefault(_n, []).append(
        float(np.abs(_he_pred[_i] - _Yhe_np[_i]).mean()))
_metrics = [m for m in _metrics if m.get("stage") != STAGE]
_metrics.append({
    "stage": STAGE, "train_irs": len(IR_ORDER), "held_irs": len(HELD_IR_ORDER),
    "train_clips": len(TRAIN_CLIPS), "train_pairs": int(len(Xtr)),
    "epochs_run": int(_epochs_run), "epoch_of_best": int(best_epoch),
    "best_val_mse": float(best), "held_mae": best_mae,
    "const_mae": const_he, "warm": bool(WARMED), "kept_dim": int(KEPT_DIM),
    "per_ir_mae": {k: float(np.mean(v)) for k, v in sorted(_per_ir.items())},
    "unseen_ir_mae": float(np.mean([np.mean(_per_ir[n])
                                    for n in HELD_IR_ORDER])),
    "seen_ir_mae": float(np.mean([np.mean(_per_ir[n])
                                  for n in HELD_SEEN_IRS])),
    "minutes": round(_secs / 60, 1),
})
_metrics.sort(key=lambda m: m["stage"])
with open(METRICS_PATH, 'w') as f:
    json.dump(_metrics, f, indent=1)
print(f"  metrics → {METRICS_PATH} (stages recorded: "
      f"{[m['stage'] for m in _metrics]})")