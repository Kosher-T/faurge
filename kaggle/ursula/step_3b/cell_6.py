# ══════════════════════════════════════════════════════════════════════════════
# Step 3b — Train + Evaluate (81D → 2×(freq, gain))
# ══════════════════════════════════════════════════════════════════════════════
# Trunk warm-started from Step 3a; head is fresh Linear(128→4). No count head —
# every sample has exactly 2 bells. Loss is plain L1 on the 4 normalized dims.
#
# Pass: per-bell freq log-err ≤5% AND gain MAE ≤0.5 dB (as in Step 3a).

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ── Model ─────────────────────────────────────────────────────────────────────
class TwoBellPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(METRIC_DIM),
            nn.Linear(METRIC_DIM, HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.head = nn.Linear(HIDDEN_DIM, PARAM_DIM)

    def forward(self, x):
        return self.head(self.net(x))

model = TwoBellPredictor().to(device)

if PRETRAINED_MODEL_PATH.exists():
    state = torch.load(PRETRAINED_MODEL_PATH, map_location='cpu')
    own = model.state_dict()
    transferred = {k: v for k, v in state.items()
                   if k in own and v.shape == own[k].shape}
    n_params = sum(v.numel() for v in transferred.values())
    model.load_state_dict(transferred, strict=False)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Transferred {n_params:,} trunk params from Step 3a "
          f"(head fresh). Model total: {total_params:,}")
else:
    print(f"WARNING: No pretrained weights at {PRETRAINED_MODEL_PATH} — training from scratch")

# ── Dataset ───────────────────────────────────────────────────────────────────
X = torch.tensor(X_norm, dtype=torch.float32)
Y = torch.tensor(all_targets, dtype=torch.float32)

n_total = len(X)
n_train = int(n_total * TRAIN_SPLIT)
n_val = n_total - n_train
indices = torch.randperm(n_total)
train_idx = indices[:n_train]
val_idx = indices[n_train:]

train_loader = DataLoader(TensorDataset(X[train_idx], Y[train_idx]),
                          batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(TensorDataset(X[val_idx], Y[val_idx]),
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

# ── Evaluate on full dataset ─────────────────────────────────────────────────
model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
model.eval()

preds = []
with torch.no_grad():
    for i in range(0, n_total, BATCH_SIZE):
        preds.append(model(X[i:i+BATCH_SIZE].to(device)).cpu().numpy())
preds = np.concatenate(preds, axis=0)

# Split predictions: 2 slots × (freq, gain), sorted low→high
pred_freq = preds[:, 0::2]  # (N, 2)
pred_gain = preds[:, 1::2]  # (N, 2)
true_freq = all_targets[:, 0::2]
true_gain = all_targets[:, 1::2]

# Denormalize per bell (per-sample arrays, slots sorted low→high)
pf0 = denormalize_freq(pred_freq[:, 0]); tf0 = denormalize_freq(true_freq[:, 0])
pf1 = denormalize_freq(pred_freq[:, 1]); tf1 = denormalize_freq(true_freq[:, 1])
pg0 = denormalize_gain_db(pred_gain[:, 0]); tg0 = denormalize_gain_db(true_gain[:, 0])
pg1 = denormalize_gain_db(pred_gain[:, 1]); tg1 = denormalize_gain_db(true_gain[:, 1])

err0 = np.abs(np.log10(pf0 / tf0)) * 100
err1 = np.abs(np.log10(pf1 / tf1)) * 100
gerr0 = np.abs(pg0 - tg0)
gerr1 = np.abs(pg1 - tg1)
sep_oct = np.abs(np.log2(tf1 / tf0))

freq_errs = np.concatenate([err0, err1])
gain_errs = np.concatenate([gerr0, gerr1])
freq_errs_low, freq_errs_high = err0, err1
gain_errs_low, gain_errs_high = gerr0, gerr1

print(f"\n{'='*64}")
print(f"STEP 3b EVALUATION — Fixed 2 Bells")
print(f"{'='*64}")

print(f"\nFREQUENCY (per bell, {len(freq_errs):,} bells)")
print(f"  Mean log-space error:  {freq_errs.mean():6.3f}%")
print(f"  Median log-space err:  {np.median(freq_errs):6.3f}%")
print(f"  Within ±5% log:        {(freq_errs <= 5).mean()*100:6.2f}%")
print(f"  Slot 0 (low)  mean:    {err0.mean():6.3f}%")
print(f"  Slot 1 (high) mean:    {err1.mean():6.3f}%")

print(f"\nGAIN (per bell)")
print(f"  MAE:                   {gain_errs.mean():6.3f} dB")
print(f"  Median abs error:      {np.median(gain_errs):6.3f} dB")
print(f"  Within ±0.5 dB:        {(gain_errs <= 0.5).mean()*100:6.2f}%")
print(f"  Slot 0 (low)  MAE:     {gerr0.mean():6.3f} dB")
print(f"  Slot 1 (high) MAE:     {gerr1.mean():6.3f} dB")

# ── Separation diagnostic: does error fall as true separation grows? ─────────
print(f"\nERROR vs TRUE SEPARATION (diagnostic — if the overlap theory is right,")
print(f"  error should fall monotonically with separation)")
bins = [(1.0, 2.0), (2.0, 4.0), (4.0, 8.0)]
for lo, hi in bins:
    m = (sep_oct >= lo) & (sep_oct < hi)
    n = int(m.sum())
    if n:
        print(f"  sep {lo:.0f}-{hi:.0f} oct: n={n:6,}  "
              f"freq {np.concatenate([err0[m], err1[m]]).mean():6.3f}%  "
              f"gain {np.concatenate([gerr0[m], gerr1[m]]).mean():6.3f} dB")

print(f"\nSample predictions (first 5):")
for j in range(5):
    idx = int(indices[j])
    true_str = ", ".join(
        f"{denormalize_freq(true_freq[idx,s]):.0f}Hz/{denormalize_gain_db(true_gain[idx,s]):+.1f}dB"
        for s in range(MAX_BELLS))
    pred_str = ", ".join(
        f"{denormalize_freq(pred_freq[idx,s]):.0f}Hz/{denormalize_gain_db(pred_gain[idx,s]):+.1f}dB"
        for s in range(MAX_BELLS))
    print(f"  true: {true_str}  →  pred: {pred_str}")

# ── Pass/fail ─────────────────────────────────────────────────────────────────
freq_ok = freq_errs.mean() <= PASS_FREQ_LOG_PCT
gain_ok = gain_errs.mean() <= PASS_GAIN_MAE_DB

print(f"\n{'='*64}")
if freq_ok and gain_ok:
    print(f"PASSED — 2-bell inversion learned")
    print(f"  Freq: OK ({freq_errs.mean():.3f}% <= {PASS_FREQ_LOG_PCT}%)")
    print(f"  Gain: OK ({gain_errs.mean():.3f} dB <= {PASS_GAIN_MAE_DB} dB)")
else:
    print(f"FAILED — 2-bell inversion not sufficiently learned")
    print(f"  Freq: {'OK' if freq_ok else 'BAD'} ({freq_errs.mean():.3f}% vs bar {PASS_FREQ_LOG_PCT}%)")
    print(f"  Gain: {'OK' if gain_ok else 'BAD'} ({gain_errs.mean():.3f} dB vs bar {PASS_GAIN_MAE_DB} dB)")
print(f"{'='*64}")
