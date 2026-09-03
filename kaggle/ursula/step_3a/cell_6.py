# ══════════════════════════════════════════════════════════════════════════════
# Step 3a — Train + Evaluate (81D → freq, gain)
# ══════════════════════════════════════════════════════════════════════════════
# Trunk warm-started from step_2c metric-literacy model (net.0–net.6 transfer
# exactly — same architecture prefix). Output head Linear(128→2) is fresh.
#
# Pass: mean |log10(pred/true)| x100 <= 5%   AND   gain MAE <= 0.5 dB

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ── Model ─────────────────────────────────────────────────────────────────────
class ParamPredictor(nn.Module):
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

model = ParamPredictor().to(device)

if PRETRAINED_MODEL_PATH.exists():
    state = torch.load(PRETRAINED_MODEL_PATH, map_location='cpu')
    own = model.state_dict()
    transferred = {k: v for k, v in state.items()
                   if k in own and v.shape == own[k].shape}
    n_params = sum(v.numel() for v in transferred.values())
    model.load_state_dict(transferred, strict=False)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Transferred {n_params:,} params from step_2c trunk "
          f"(head fresh). Model total: {total_params:,}")
else:
    print(f"WARNING: No pretrained weights at {PRETRAINED_MODEL_PATH} — training from scratch")

# ── Dataset ───────────────────────────────────────────────────────────────────
X = torch.tensor(X_norm, dtype=torch.float32)
Y = torch.tensor(Y_norm, dtype=torch.float32)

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

preds_norm = []
with torch.no_grad():
    for i in range(0, n_total, BATCH_SIZE):
        preds_norm.append(model(X[i:i+BATCH_SIZE].to(device)).cpu().numpy())
preds_norm = np.concatenate(preds_norm, axis=0)

# Denormalize
pred_freq_hz = denormalize_freq(preds_norm[:, 0])
true_freq_hz = all_freqs
pred_gain_db = denormalize_gain_db(preds_norm[:, 1])
true_gain_db = all_gains

# Freq metrics (log-space primary)
freq_log_err_pct = np.abs(np.log10(pred_freq_hz / true_freq_hz)) * 100
freq_oct_err = np.abs(np.log2(pred_freq_hz / true_freq_hz))
freq_lin_pct = np.abs((pred_freq_hz - true_freq_hz) / true_freq_hz) * 100

# Gain metrics
gain_abs_err_db = np.abs(pred_gain_db - true_gain_db)

# ── Baselines for context ─────────────────────────────────────────────────────
med_f = np.median(true_freq_hz)
med_g = np.median(true_gain_db)
base_freq_log_pct = np.mean(np.abs(np.log10(med_f / true_freq_hz))) * 100
base_gain_mae = np.mean(np.abs(med_g - true_gain_db))

# ── Print ─────────────────────────────────────────────────────────────────────
print(f"\n{'='*64}")
print(f"STEP 3a EVALUATION — Single-Bell Parameter Inversion")
print(f"{'='*64}")

print(f"\nFREQUENCY ({len(true_freq_hz):,} samples)")
print(f"  Mean log-space error:  {freq_log_err_pct.mean():6.3f}%   "
      f"[baseline median-guess: {base_freq_log_pct:.3f}%]")
print(f"  Median log-space err:  {np.median(freq_log_err_pct):6.3f}%")
print(f"  Mean octave error:     {freq_oct_err.mean():6.4f} oct")
print(f"  Within ±5% log:        {(freq_log_err_pct <= 5).mean()*100:6.2f}%")
print(f"  Within ±10% linear:    {(freq_lin_pct <= 10).mean()*100:6.2f}%")

print(f"\nGAIN")
print(f"  MAE:                   {gain_abs_err_db.mean():6.3f} dB  "
      f"[baseline median-guess: {base_gain_mae:.3f} dB]")
print(f"  Median abs error:      {np.median(gain_abs_err_db):6.3f} dB")
print(f"  Within ±0.5 dB:        {(gain_abs_err_db <= 0.5).mean()*100:6.2f}%")

print(f"\nSample predictions:")
for k in range(5):
    j = int(indices[k])
    print(f"  true {true_freq_hz[j]:7.1f} Hz / {true_gain_db[j]:+6.2f} dB   "
          f"→ pred {pred_freq_hz[j]:7.1f} Hz / {pred_gain_db[j]:+6.2f} dB")

# ── Pass/fail ─────────────────────────────────────────────────────────────────
freq_ok = freq_log_err_pct.mean() <= PASS_FREQ_LOG_PCT
gain_ok = gain_abs_err_db.mean() <= PASS_GAIN_MAE_DB

print(f"\n{'='*64}")
if freq_ok and gain_ok:
    print(f"PASSED — single-bell inversion learned")
    print(f"  Freq: OK ({freq_log_err_pct.mean():.3f}% <= {PASS_FREQ_LOG_PCT}%)")
    print(f"  Gain: OK ({gain_abs_err_db.mean():.3f} dB <= {PASS_GAIN_MAE_DB} dB)")
else:
    print(f"FAILED — parameter inversion not sufficiently learned")
    print(f"  Freq: {'OK' if freq_ok else 'BAD'} ({freq_log_err_pct.mean():.3f}% vs bar {PASS_FREQ_LOG_PCT}%)")
    print(f"  Gain: {'OK' if gain_ok else 'BAD'} ({gain_abs_err_db.mean():.3f} dB vs bar {PASS_GAIN_MAE_DB} dB)")
print(f"{'='*64}")
