# ══════════════════════════════════════════════════════════════════════════════
# LTAS 512 — Train + Evaluate (529D literacy)
# ══════════════════════════════════════════════════════════════════════════════
# Fresh training — 81D trunk can't transfer to 529D. One literacy at this width
# proves the nuclear ruler, then 1→20 bells on the same metric.

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ── Model ─────────────────────────────────────────────────────────────────────
class MetricPredictor512(nn.Module):
    def __init__(self, input_dim=METRIC_DIM, hidden_dim=HIDDEN_DIM, output_dim=METRIC_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim),
        )
    def forward(self, x):
        return self.net(x)

model = MetricPredictor512().to(device)
print(f"Model: {METRIC_DIM}→{HIDDEN_DIM}→{HIDDEN_DIM}→{METRIC_DIM} "
      f"({sum(p.numel() for p in model.parameters()):,} params)")

# ── Dataset ───────────────────────────────────────────────────────────────────
X = torch.tensor(X_norm, dtype=torch.float32)
Y_t = torch.tensor(Y, dtype=torch.float32)

n_total = len(X)
n_train = int(n_total * TRAIN_SPLIT)
n_val = n_total - n_train
indices = torch.randperm(n_total)
train_idx = indices[:n_train]
val_idx = indices[n_train:]

train_loader = DataLoader(TensorDataset(X[train_idx], Y_t[train_idx]),
                          batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(TensorDataset(X[val_idx], Y_t[val_idx]),
                        batch_size=BATCH_SIZE)

print(f"Train: {n_train:,}  Val: {n_val:,}")

# ── Train ─────────────────────────────────────────────────────────────────────
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
criterion = nn.L1Loss()

best_val_loss = float('inf')
patience_counter = 0

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        loss = criterion(model(xb), yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * len(xb)
    train_loss /= n_train

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            val_loss += criterion(model(xb), yb).item() * len(xb)
    val_loss /= n_val
    scheduler.step()

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), MODEL_PATH)
    else:
        patience_counter += 1

    if (epoch + 1) % 25 == 0 or epoch == 0:
        print(f"  Epoch {epoch+1:>3}/{EPOCHS}  train={train_loss:.6f}  "
              f"val={val_loss:.6f}  lr={scheduler.get_last_lr()[0]:.2e}")

    if patience_counter >= PATIENCE:
        print(f"  Early stop at epoch {epoch+1}")
        break

print(f"\nBest val loss: {best_val_loss:.6f}")

# ── Evaluate (scale-relative, same as Step 2c) ────────────────────────────────
model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
model.eval()

preds = []
with torch.no_grad():
    for i in range(0, n_total, BATCH_SIZE):
        preds.append(model(X[i:i+BATCH_SIZE].to(device)).cpu().numpy())
preds = np.concatenate(preds, axis=0)

# Denormalize for per-dim MAE in physical units
# Y and preds are in normalized log1p space — denormalize to physical
preds_phys = preds * metric_range + metric_min
targets_phys = Y * metric_range + metric_min
# Undo log1p for Hz dims
for idx in HZ_FEATURE_INDICES:
    preds_phys[:, idx] = np.expm1(preds_phys[:, idx])
    targets_phys[:, idx] = np.expm1(targets_phys[:, idx])

# ── Full-set (train+val) — optimistic, for comparison ────────────────────────
per_dim_mae_full = np.abs(preds_phys - targets_phys).mean(axis=0)
obs_range_full = targets_phys.max(axis=0) - targets_phys.min(axis=0) + 1e-8
per_dim_pct_full = per_dim_mae_full / obs_range_full * 100
ltas_pct_full = per_dim_pct_full[:512].mean()
other_pct_full = per_dim_pct_full[512:].mean()

# ── Val-only — honest held-out ──────────────────────────────────────────────
val_idx_np = val_idx.numpy() if isinstance(val_idx, torch.Tensor) else np.array(val_idx)
preds_phys_val = preds_phys[val_idx_np]
targets_phys_val = targets_phys[val_idx_np]
per_dim_mae_val = np.abs(preds_phys_val - targets_phys_val).mean(axis=0)
obs_range_val = targets_phys_val.max(axis=0) - targets_phys_val.min(axis=0) + 1e-8
per_dim_pct_val = per_dim_mae_val / obs_range_val * 100
ltas_pct_val = per_dim_pct_val[:512].mean()
other_pct_val = per_dim_pct_val[512:].mean()

print(f"\n{'='*64}")
print(f"LTAS 512 — 529D LITERACY EVALUATION")
print(f"{'='*64}")
print(f"Full (train+val) MAE % of range: {per_dim_pct_full.mean():.3f}%  "
      f"(LTAS {ltas_pct_full:.3f}% | Other {other_pct_full:.3f}%)")
print(f"Val-only  ({len(val_idx_np):,} held-out) % of range: {per_dim_pct_val.mean():.3f}%  "
      f"(LTAS {ltas_pct_val:.3f}% | Other {other_pct_val:.3f}%)")
print(f"Train vs val gap: {per_dim_pct_val.mean() - per_dim_pct_full.mean():+.3f}%  "
      f"(val loss {best_val_loss:.6f} — train/val from log above)")
print(f"\nWorst 10 dims on VAL (% of range):")
worst = np.argsort(-per_dim_pct_val)[:10]
for rank, idx in enumerate(worst, 1):
    name = f"LTAS_{idx}" if idx < 512 else f"DIM_{idx}"
    print(f"  {rank:>2}. {name:>10}: {per_dim_mae_val[idx]:.4f} raw  {per_dim_pct_val[idx]:.3f}%")

# Pass on VAL — tier averages <1% (individual dims reported for inspection)
overall_ok = per_dim_pct_val.mean() < 1.0
ltas_ok = ltas_pct_val < 1.0
other_ok = other_pct_val < 1.0

print(f"\n{'='*64}")
if overall_ok and ltas_ok and other_ok:
    print(f"PASSED — 529D literacy learned on held-out val (all tier avgs <1%)")
else:
    print(f"FAILED — not yet under 1% avg on val")
    print(f"  Overall {per_dim_pct_val.mean():.3f}% (bar 1%)")
    print(f"  LTAS 512 {ltas_pct_val:.3f}%")
    print(f"  Other 17 {other_pct_val:.3f}%")
print(f"{'='*64}")
