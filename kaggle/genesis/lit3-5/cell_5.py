# ══════════════════════════════════════════════════════════════════════════════
# LIT3-5 — CELL 5 — KNOB-MSE TRAINER (optional strict warm start from s4)
# ══════════════════════════════════════════════════════════════════════════════
# Identical loop to lit2_staged/lit2_cross: AdamW, cosine to EPOCHS, knob MSE,
# per-epoch RandomState(RNG_SEED+epoch) permutation, patience on held MSE,
# best-by-held checkpoint reloaded, strict warm start (same width, same order).
# This stage's changes are in WHAT pairs enter, not the optimiser.
import json
import time
import torch
import torch.nn as nn

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class GenesisLit35(nn.Module):
    def __init__(self, in_dim, hidden=HIDDEN_DIM, out_dim=N_KNOBS):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden),
                                 nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.head = nn.Linear(hidden, out_dim)
        self.out = nn.Sigmoid()
    def forward(self, x):
        return self.out(self.head(self.net(x)))

torch.manual_seed(RNG_SEED); np.random.seed(RNG_SEED)
model = GenesisLit35(KEPT_DIM, HIDDEN_DIM, N_KNOBS).to(device)

WARMED = False
if WARM_START:
    _sd = torch.load(str(WARM_FROM), map_location='cpu', weights_only=True)
    try:
        model.load_state_dict(_sd); WARMED = True
    except RuntimeError as e:
        raise RuntimeError(
            f"warm start REJECTED — s4 weights do not fit ({e}). Keep list or "
            f"width drifted; this rung cannot trade width. Set WARM_START=False "
            f"for a cold run.")
    print(f"  warm started (strict) from {WARM_FROM}")

LR_EFF = LR if WARMED else LR_COLD
_Xn, _Hn = torch.tensor(Xn), torch.tensor(Hn)
_Ytr, _Yhe = torch.tensor(Ytr), torch.tensor(Yhe)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR_EFF)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
criterion = nn.MSELoss()
# slightly stricter loss (STRICT_LOSS): WEIGHTED KNOB-MSE (not spectral/IR).
# per-knob weights (tail_t60 up) + no-IR no-op weight; patience on same.
_KW = torch.tensor(KNOB_WEIGHTS, dtype=torch.float32, device=device)
_w_noir_tr = torch.tensor(np.where(NOIR_TR > 0.5, NOIR_LOSS_WEIGHT, 1.0), dtype=torch.float32, device=device)
_w_noir_he = torch.tensor(np.where(NOIR_HE > 0.5, NOIR_LOSS_WEIGHT, 1.0), dtype=torch.float32, device=device)
def knob_mse(pred, target, w_sample):
    per = ((pred - target) ** 2 * _KW).mean(dim=1); return (per * w_sample).mean()

CONST = Ytr.mean(axis=0)
const_he = float(np.abs(CONST - Yhe).mean())
print(f"constant baseline held MAE {const_he:.4f}; lr {LR_EFF:g}; "
      f"device {device}; params {sum(p.numel() for p in model.parameters()):,}")

best, stale, best_epoch = float('inf'), 0, 0
_t0 = time.time()
for epoch in range(EPOCHS):
    model.train()
    perm = np.random.RandomState(RNG_SEED + epoch).permutation(len(_Xn))
    tl, nb = 0.0, 0
    for s in range(0, len(_Xn), BATCH_SIZE):
        b = perm[s:s + BATCH_SIZE]
        loss = knob_mse(model(_Xn[b].to(device)), _Ytr[b].to(device), _w_noir_tr[b])
        optimizer.zero_grad(); loss.backward()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"knob-MSE NaN at epoch {epoch+1}")
        optimizer.step(); tl += loss.item() * len(b); nb += len(b)
    tl /= nb
    model.eval()
    with torch.no_grad():
        vl = float(knob_mse(model(_Hn.to(device)), _Yhe.to(device), _w_noir_he).item())
    scheduler.step()
    if vl < best:
        best, stale, best_epoch = vl, 0, epoch + 1
        torch.save(model.state_dict(), str(MODEL_PATH))
    else:
        stale += 1
    if (epoch + 1) % 250 == 0 or epoch == 0:
        print(f"  epoch {epoch+1:>4}/{EPOCHS} train MSE {tl:.6f} "
              f"HELD MSE {vl:.6f} best {best:.6f} @ {best_epoch}")
    if stale >= PATIENCE:
        print(f"  early stop at {epoch+1} (best {best_epoch})"); break

_epochs_run = epoch + 1
model.load_state_dict(torch.load(str(MODEL_PATH), map_location='cpu',
                                 weights_only=True)); model.eval()
with torch.no_grad():
    _hp = model(_Hn.to(device)).cpu().numpy()
_Yhe_np = np.asarray(Yhe)
held_mae = float(np.abs(_hp - _Yhe_np).mean())
train_mae = float(np.abs(model(_Xn.to(device)).detach().cpu().numpy() - Ytr).mean())
secs = time.time() - _t0

print(f"\nSTAGE {STAGE}: epochs {_epochs_run}, best @ {best_epoch}, "
      f"held MAE {held_mae:.4f} (const {const_he:.4f}, "
      f"{const_he/max(held_mae,1e-9):.1f}x), train MAE {train_mae:.4f}, "
      f"{secs/60:.1f} min, warm={WARMED}")

_metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else []
_metrics = [m for m in _metrics if m.get('stage') != STAGE]
_metrics.append({
    "stage": STAGE, "name": "lit3-5",
    "train_pairs": int(len(TRAIN_KEYS)), "held_pairs": int(len(HELD_KEYS)),
    "train_irs": len(IRS_POOL), "no_ir_fraction": NO_IR_FRACTION,
    "all_clips_trained": True, "ir_on": "reference_only",
    "next_stage": "IR on both reference and input audio",
    "epochs_run": int(_epochs_run), "epoch_of_best": int(best_epoch),
    "best_val_mse": float(best), "held_mae": float(held_mae),
    "const_mae": float(const_he), "train_mae": float(train_mae),
    "warm": bool(WARMED), "kept_dim": int(KEPT_DIM),
    "wall_clock_min": round(secs / 60, 2)})
METRICS_PATH.write_text(json.dumps(_metrics, indent=1))
print(f"metrics → {METRICS_PATH}\nweights → {MODEL_PATH}")
