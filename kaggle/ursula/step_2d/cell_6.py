# ══════════════════════════════════════════════════════════════════════════════
# Step 2c — Train + Evaluate (Hz log-normalization)
# ══════════════════════════════════════════════════════════════════════════════
# Key difference from step_2a: denormalization must undo log1p for Hz features.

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

# ── Per-feature loss weights ─────────────────────────────────────────────────
# Boost loss for the 4 worst features so the model prioritizes them.
feature_weights = torch.ones(METRIC_DIM, dtype=torch.float32)
# Centroid (67), Bandwidth (68), Rolloff (71), Kurtosis (73)
for idx in [67, 68, 71, 73]:
    feature_weights[idx] = 5.0
feature_weights = feature_weights.to(device)
print(f"Feature weights: 5x for Centroid(67), Bandwidth(68), Rolloff(71), Kurtosis(73)")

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

def weighted_l1_loss(pred, target):
    """L1 loss with per-feature weights."""
    per_dim = torch.abs(pred - target)
    weighted = per_dim * feature_weights.unsqueeze(0)
    return weighted.mean()

criterion = weighted_l1_loss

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

# ── Per-dimension MAE ────────────────────────────────────────────────────────
per_dim_mae = np.mean(np.abs(all_preds - all_targets), axis=0)

TIER0_NAMES = [f'LTAS_{i}' for i in range(64)] + ['LUFS', 'Crest', 'ZCR']
TIER1_NAMES = ['Centroid', 'Bandwidth', 'Flatness', 'Flux', 'Rolloff',
               'Skewness', 'Kurtosis', 'Slope', 'Sub', 'LowMid', 'Mid',
               'Presence', 'Air']
ALL_NAMES = TIER0_NAMES + TIER1_NAMES + ['RMS']

tier0_dims = list(range(67))
tier1_dims = list(range(67, 80))
rms_dim = [80]

tier0_mae = np.mean(per_dim_mae[tier0_dims])
tier1_mae = np.mean(per_dim_mae[tier1_dims])
rms_mae = per_dim_mae[rms_dim[0]]
overall_mae = np.mean(per_dim_mae)

# ── Print ─────────────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"STEP 2d EVALUATION — Hz Log-Norm + Weighted Loss")
print(f"{'='*60}")
print(f"Overall MAE: {overall_mae:.4f}\n")

print("Tier 1 features (all 13):")
sorted_tier1 = sorted(enumerate(per_dim_mae[tier1_dims]), key=lambda x: -x[1])
for local_i, mae in sorted_tier1:
    name = TIER1_NAMES[local_i]
    flag = " ← worst" if mae > 1.0 else ""
    print(f"  {name:>12}: {mae:.4f}{flag}")

print(f"\nPer-dimension MAE (top 10 worst overall):")
sorted_dims = sorted(enumerate(per_dim_mae), key=lambda x: -x[1])
for dim_i, mae in sorted_dims[:10]:
    print(f"  {ALL_NAMES[dim_i]:>12}: {mae:.4f}")

print(f"\nTier 0 (67D) MAE: {tier0_mae:.4f}")
print(f"Tier 1 (13D) MAE: {tier1_mae:.4f}")
print(f"RMS (1D) MAE:     {rms_mae:.4f}")

# ── Pass/fail ────────────────────────────────────────────────────────────────
tier1_worst_4_dims = [tier1_dims[i] for i, _ in sorted_tier1[:4]]
tier1_worst_4_names = [TIER1_NAMES[i] for i, _ in sorted_tier1[:4]]
tier1_worst_4_maes = [per_dim_mae[d] for d in tier1_worst_4_dims]

tier1_ok = tier1_mae < 1.0
all_worst_4_ok = all(m < 1.0 for m in tier1_worst_4_maes)

print(f"\n{'='*60}")
if tier1_ok and all_worst_4_ok:
    print(f"PASSED — Tier 1 features sufficiently learned")
    print(f"  Tier 0: OK ({tier0_mae:.4f})")
    print(f"  Tier 1: OK ({tier1_mae:.4f})")
    print(f"  RMS:    OK ({rms_mae:.4f})")
else:
    print(f"FAILED — Tier 1 features not sufficiently learned")
    print(f"  Tier 0: {'OK' if tier0_mae < 0.1 else 'WEAK'} ({tier0_mae:.4f})")
    print(f"  Tier 1: {'OK' if tier1_ok else 'WEAK'} ({tier1_mae:.4f})")
    print(f"  RMS:    {'OK' if rms_mae < 0.1 else 'WEAK'} ({rms_mae:.4f})")
    print(f"  Worst 4 ({'/'.join(tier1_worst_4_names)}): {'OK' if all_worst_4_ok else 'WEAK'}")
    for name, mae in zip(tier1_worst_4_names, tier1_worst_4_maes):
        print(f"    {name}: {mae:.4f} {'OK' if mae < 1.0 else 'BAD'}")
print(f"{'='*60}")
