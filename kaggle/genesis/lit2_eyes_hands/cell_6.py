# ══════════════════════════════════════════════════════════════════════════════
# CELL 6 — KNOB-MSE TRAINING (supervised, held-out VOICE, constant baseline)
# ══════════════════════════════════════════════════════════════════════════════
# Target = the 17 knob values, exact by construction (synthetic IRs have no
# fit residual). No audio loss, no torch twin in the loop — the twin cannot
# NaN a loop it is not in, and the fixed twins (CURVE_CLAMP_DB + reciprocal
# floors, tools/synth_selftest.py) are verified separately.
#
# Fresh train (eye dim differs from every prior run, so no inheritance).
# Best checkpoint on HELD-OUT-VOICE knob MSE — the run-2 lesson. The constant
# baseline (mean of the 10 labels) finally has something to lose here, so
# beating it means something this time.
import torch
import torch.nn as nn
from pathlib import Path as _Path


class GenesisLit2(nn.Module):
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
        self.out = nn.Sigmoid()  # knobs live in 0..1 by contract

    def forward(self, x):
        return self.out(self.head(self.net(x)))


def build_arrays(D, clips, tag):
    X = np.array([kept_vector(D[(i, n)]) for i, _ in enumerate(clips)
                  for n in IR_ORDER], dtype=np.float32)
    Y = np.array([knob_labels()[n] for _ in range(len(clips))
                  for n in IR_ORDER], dtype=np.float32)
    names = [n for _ in range(len(clips)) for n in IR_ORDER]
    voices = [v for v, _ in clips for _ in IR_ORDER]
    print(f"  {tag}: X {X.shape}, Y {Y.shape}")
    assert np.all(np.isfinite(X)), f"{tag} features non-finite — fix cell_3"
    return X, Y, names, voices


print("\nBuilding supervised arrays (kept eyes -> exact knob labels):")
Xtr, Ytr, Ntr, Vtr = build_arrays(TR, TRAIN_CLIPS, "train")
Xhe, Yhe, Nhe, Vhe = build_arrays(HE, HELD_CLIPS, "held-out VOICE")

# Normalizer: TRAIN ONLY, frozen, applied to held-out (honest, as ever).
x_min, x_rng = Xtr.min(axis=0), (Xtr.max(axis=0) - Xtr.min(axis=0))
x_rng[x_rng < 1e-9] = 1.0
Xn = ((Xtr - x_min) / x_rng).astype(np.float32)
Hn = ((Xhe - x_min) / x_rng).astype(np.float32)
print(f"  train range [{Xn.min():.3f}, {Xn.max():.3f}]  held "
      f"[{Hn.min():.3f}, {Hn.max():.3f}] (unclipped, reported)")

torch.manual_seed(RNG_SEED)
np.random.seed(RNG_SEED)
model = GenesisLit2(Xn.shape[1]).to(device)
print(f"Model: {Xn.shape[1]} → {HIDDEN_DIM} → {HIDDEN_DIM} → {N_KNOBS}, "
      f"{sum(p.numel() for p in model.parameters()):,} params (fresh train)")

CONST = Ytr.mean(axis=0)
const_tr = float(np.abs(CONST - Ytr).mean())
const_he = float(np.abs(CONST - Yhe).mean())
print(f"Constant baseline (mean of the 10 labels): train MAE {const_tr:.4f} / "
      f"held MAE {const_he:.4f} — the bar. With 10 genuinely different labels "
      f"this is terrible on purpose.")

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
criterion = nn.MSELoss()
_Xn, _Hn = torch.tensor(Xn), torch.tensor(Hn)
_Ytr, _Yhe = torch.tensor(Ytr), torch.tensor(Yhe)

best, stale, start = float('inf'), 0, 0
_rp = _Path(RESUME_FROM) if RESUME_FROM else None
if _rp is not None and _rp.exists():
    _rs = torch.load(str(_rp), map_location='cpu')
    model.load_state_dict(_rs['model'])
    optimizer.load_state_dict(_rs['optim'])
    scheduler.load_state_dict(_rs['sched'])
    best, stale, start = float(_rs['best']), int(_rs['stale']), int(_rs['epoch']) + 1
    print(f"RESUMED from {_rp}: epoch {start}, best {best:.6f}")


def _save_resume(epoch):
    torch.save({"model": model.state_dict(), "optim": optimizer.state_dict(),
                "sched": scheduler.state_dict(), "epoch": int(epoch),
                "best": float(best), "stale": int(stale)},
               str(CHECKPOINT_DIR / 'resume.pt'))


for epoch in range(start, EPOCHS):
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
                f"synth. Report lr={scheduler.get_last_lr()[0]:.2e}.")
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
        best, stale = vl, 0
        torch.save(model.state_dict(), CHECKPOINT_DIR / 'best_model.pt')
    else:
        stale += 1
    if (epoch + 1) % 100 == 0 or epoch == 0:
        print(f"  epoch {epoch + 1:>4}/{EPOCHS}  train MSE {tl:.6f}  "
              f"HELD-VOICE MSE {vl:.6f}  lr={scheduler.get_last_lr()[0]:.2e}  "
              f"best {best:.6f}")
    if (epoch + 1) % RESUME_EVERY == 0:
        _save_resume(epoch)
    if stale >= PATIENCE:
        print(f"  early stop at epoch {epoch + 1}")
        _save_resume(epoch)
        break
_save_resume(epoch)
model.load_state_dict(torch.load(str(CHECKPOINT_DIR / 'best_model.pt'),
                                 map_location='cpu'))
model.eval()
print(f"\nBest held-out-VOICE MSE {best:.6f} → best_model.pt "
      f"(constant held {const_he:.4f} MSE — beat it or go home)")
