# ══════════════════════════════════════════════════════════════════════════════
# Step 2c — Train + Evaluate (Hz log-norm + %-of-range scoring)
# ══════════════════════════════════════════════════════════════════════════════
# Key differences from step_2a:
#   1. Denormalization undoes log1p for Hz features (Centroid/Bandwidth/Rolloff)
#   2. Pass/fail uses SCALE-RELATIVE MAE (% of each feature's observed range),
#      not raw physical units. A 2.8 Hz Rolloff error on an 18 kHz range is
#      0.016% — excellent — but "< 1.0 Hz" scoring called it BAD.
#      Bar: every metric must land within 1% of its observed range.

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

# ── Load normalizer ──────────────────────────────────────────────────────────
with open(DATA_DIR / 'normalizer.json') as f:
    normalizer = json.load(f)

metric_min = np.array(normalizer['min'], dtype=np.float32)
metric_max = np.array(normalizer['max'], dtype=np.float32)
metric_range = np.array(normalizer['range'], dtype=np.float32)
hz_log_indices = normalizer['hz_log_indices']

def normalize(metrics):
    return (metrics - metric_min) / metric_range

def denormalize(metrics_norm):
    metrics = metrics_norm * metric_range + metric_min
    # Undo log1p for Hz features: expm1(x) reverses log1p(x)
    for idx in hz_log_indices:
        metrics[:, idx] = np.expm1(metrics[:, idx])
    return metrics

# ── Model ─────────────────────────────────────────────────────────────────────
class MetricPredictor(nn.Module):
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

model = MetricPredictor().to(device)

if PRETRAINED_PATH.exists():
    state = torch.load(PRETRAINED_PATH, map_location='cpu')
    model.load_state_dict(state)
    print(f"Loaded pretrained weights from {PRETRAINED_PATH}")
else:
    print(f"WARNING: No pretrained weights found")

# ── Dataset ───────────────────────────────────────────────────────────────────
X = torch.tensor(all_degraded_norm, dtype=torch.float32)
Y = torch.tensor(all_clean_norm, dtype=torch.float32)

n_total = len(X)
n_train = int(n_total * TRAIN_SPLIT)
n_val = n_total - n_train
indices = torch.randperm(n_total)
train_idx = indices[:n_train]
val_idx = indices[n_train:]

train_ds = TensorDataset(X[train_idx], Y[train_idx])
val_ds = TensorDataset(X[val_idx], Y[val_idx])
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

print(f"Train: {n_train:,}  Val: {n_val:,}")

# ── Train ─────────────────────────────────────────────────────────────────────
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
criterion = nn.L1Loss()

best_val_loss = float('inf')
patience_counter = 0
train_losses = []
val_losses = []

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        pred = model(xb)
        loss = criterion(pred, yb)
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
            pred = model(xb)
            val_loss += criterion(pred, yb).item() * len(xb)
    val_loss /= n_val

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    scheduler.step()

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), MODEL_PATH)
    else:
        patience_counter += 1

    if (epoch + 1) % 25 == 0 or epoch == 0:
        print(f"  Epoch {epoch+1:>3}/{EPOCHS}  train={train_loss:.6f}  val={val_loss:.6f}  lr={scheduler.get_last_lr()[0]:.2e}")

    if patience_counter >= PATIENCE:
        print(f"  Early stop at epoch {epoch+1}")
        break

print(f"\nBest val loss: {best_val_loss:.6f}")

# ── Load best & evaluate ─────────────────────────────────────────────────────
model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
model.eval()

all_preds_norm = []
all_targets_norm = []

with torch.no_grad():
    for i in range(0, n_total, BATCH_SIZE):
        xb = X[i:i+BATCH_SIZE].to(device)
        pred = model(xb)
        all_preds_norm.append(pred.cpu().numpy())
        all_targets_norm.append(Y[i:i+BATCH_SIZE].numpy())

all_preds_norm = np.concatenate(all_preds_norm, axis=0)
all_targets_norm = np.concatenate(all_targets_norm, axis=0)

# ── Denormalize (with Hz log-unwinding) ──────────────────────────────────────
all_preds = denormalize(all_preds_norm)
all_targets = denormalize(all_targets_norm)

# ── Per-dimension MAE (raw + scale-relative %) ────────────────────────────────
per_dim_mae = np.mean(np.abs(all_preds - all_targets), axis=0)

# Observed range of each feature across the dataset (from clean targets).
# MAE as % of range is unit-blind: 2.8 Hz on Rolloff (18 kHz span) = 0.016%.
feature_range = all_targets.max(axis=0) - all_targets.min(axis=0)
per_dim_mae_pct = per_dim_mae / (feature_range + 1e-8) * 100.0

TIER0_NAMES = [f'LTAS_{i}' for i in range(64)] + ['LUFS', 'Crest', 'ZCR']
TIER1_NAMES = ['Centroid', 'Bandwidth', 'Flatness', 'Flux', 'Rolloff',
               'Skewness', 'Kurtosis', 'Slope', 'Sub', 'LowMid', 'Mid',
               'Presence', 'Air']
ALL_NAMES = TIER0_NAMES + TIER1_NAMES + ['RMS']

tier0_dims = list(range(67))
tier1_dims = list(range(67, 80))
rms_dim = [80]

tier0_mae_pct = np.mean(per_dim_mae_pct[tier0_dims])
tier1_mae_pct = np.mean(per_dim_mae_pct[tier1_dims])
rms_mae_pct = per_dim_mae_pct[rms_dim[0]]
overall_mae_pct = np.mean(per_dim_mae_pct)

PASS_PCT = 1.0  # every metric must land within 1% of its observed range

# ── Print ─────────────────────────────────────────────────────────────────────
print(f"\n{'='*64}")
print(f"STEP 2c EVALUATION — Scale-Relative Scoring (% of feature range)")
print(f"{'='*64}")
print(f"Overall MAE: {overall_mae_pct:.4f}% of range\n")

print("Tier 1 features (all 13, ranked by % error):")
sorted_tier1 = sorted(enumerate(per_dim_mae_pct[tier1_dims]), key=lambda x: -x[1])
for local_i, mae_pct in sorted_tier1:
    dim = tier1_dims[local_i]
    name = TIER1_NAMES[local_i]
    flag = " ← FAIL" if mae_pct > PASS_PCT else ""
    print(f"  {name:>12}: {per_dim_mae[dim]:>9.4f} raw   {mae_pct:>7.3f}%{flag}")

print(f"\nTop 10 worst overall (% of range):")
sorted_dims = sorted(enumerate(per_dim_mae_pct), key=lambda x: -x[1])
for dim_i, mae_pct in sorted_dims[:10]:
    print(f"  {ALL_NAMES[dim_i]:>12}: {per_dim_mae[dim_i]:>9.4f} raw   {mae_pct:>7.3f}%")

print(f"\nTier 0 (67D) MAE: {tier0_mae_pct:.4f}%")
print(f"Tier 1 (13D) MAE: {tier1_mae_pct:.4f}%")
print(f"RMS (1D) MAE:     {rms_mae_pct:.4f}%")

# ── Pass/fail (scale-relative, TIGHTENED) ─────────────────────────────────────
# Every one of the 81 dimensions is individually accountable: MAE must be
# under PASS_PCT % of that feature's observed range. Tier averages alone are
# not sufficient. (v2 policy — see docs/ursula_training_plan.md)
failing = sorted(
    [(ALL_NAMES[i], per_dim_mae[i], per_dim_mae_pct[i])
     for i in range(METRIC_DIM) if per_dim_mae_pct[i] > PASS_PCT],
    key=lambda x: -x[2])

print(f"\n{'='*64}")
if not failing and tier1_mae_pct < PASS_PCT and tier0_mae_pct < PASS_PCT and rms_mae_pct < PASS_PCT:
    print(f"PASSED — all 81 metrics within {PASS_PCT}% of observed range")
    print(f"  Tier 0 avg: OK ({tier0_mae_pct:.4f}%)")
    print(f"  Tier 1 avg: OK ({tier1_mae_pct:.4f}%)")
    print(f"  RMS:        OK ({rms_mae_pct:.4f}%)")
else:
    print(f"FAILED — {len(failing)} dimension(s) exceed {PASS_PCT}% of range:")
    if tier1_mae_pct >= PASS_PCT:
        print(f"  Tier 1 avg: WEAK ({tier1_mae_pct:.4f}%)")
    if tier0_mae_pct >= PASS_PCT:
        print(f"  Tier 0 avg: WEAK ({tier0_mae_pct:.4f}%)")
    if rms_mae_pct >= PASS_PCT:
        print(f"  RMS:        WEAK ({rms_mae_pct:.4f}%)")
    for name, raw, pct in failing[:10]:
        print(f"  {name}: {pct:.3f}% BAD ({raw:.4f} raw)")
print(f"{'='*64}")
