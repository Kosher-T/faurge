# ══════════════════════════════════════════════════════════════════════════════
# LTAS 512 — 5-SPIKE: Train + Evaluate (529D → 5×(freq, gain))
# ══════════════════════════════════════════════════════════════════════════════
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

class Predictor512_5Spike(nn.Module):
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

torch.manual_seed(RNG_SEED)  # reproducible init, split, and shuffle — see cell_1
np.random.seed(RNG_SEED)

model = Predictor512_5Spike().to(device)
from pathlib import Path as _Path
_pretrain_path = _Path(PRETRAINED_MODEL_PATH) if PRETRAINED_MODEL_PATH else None
if _pretrain_path and _pretrain_path.exists():
    state = torch.load(str(_pretrain_path), map_location='cpu')
    own = model.state_dict()
    transferred = {k: v for k, v in state.items() if k in own and v.shape == own[k].shape}
    model.load_state_dict(transferred, strict=False)
    print(f"Transferred {sum(v.numel() for v in transferred.values()):,} params from literacy trunk")
else:
    print(f"No pretrained at {PRETRAINED_MODEL_PATH} — training from scratch")
print(f"Model total: {sum(p.numel() for p in model.parameters()):,} params")

X = torch.tensor(X_norm, dtype=torch.float32)
Y_t = torch.tensor(Y, dtype=torch.float32)
n_total = len(X)
n_train = int(n_total * TRAIN_SPLIT)
n_val = n_total - n_train
g = torch.Generator().manual_seed(RNG_SEED)
indices = torch.randperm(n_total, generator=g)
train_idx, val_idx = indices[:n_train], indices[n_train:]
val_idx_np = val_idx.numpy()

train_loader = DataLoader(TensorDataset(X[train_idx], Y_t[train_idx]), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(TensorDataset(X[val_idx], Y_t[val_idx]), batch_size=BATCH_SIZE)
print(f"Train {n_train:,}  Val {n_val:,}")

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
        print(f"  Epoch {epoch+1:>3}/{EPOCHS}  train={train_loss:.6f}  val={val_loss:.6f}  lr={scheduler.get_last_lr()[0]:.2e}")
    if patience_counter >= PATIENCE:
        print(f"  Early stop at epoch {epoch+1}")
        break
print(f"\nBest val loss: {best_val_loss:.6f}")

# ── Evaluate ─────────────────────────────────────────────────────────────────
model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
model.eval()
preds = []
with torch.no_grad():
    for i in range(0, n_total, BATCH_SIZE):
        preds.append(model(X[i:i+BATCH_SIZE].to(device)).cpu().numpy())
preds = np.concatenate(preds, axis=0)

# Y layout [f1, g1, ..., fN, gN], bells sorted low→high — per-bell, then pooled
NB = N_BELLS
pf = np.stack([denormalize_freq(preds[:, 2 * b]) for b in range(NB)], axis=1)
tf = np.stack([denormalize_freq(Y[:, 2 * b]) for b in range(NB)], axis=1)
pg = np.stack([denormalize_gain_db(preds[:, 2 * b + 1]) for b in range(NB)], axis=1)
tg = np.stack([denormalize_gain_db(Y[:, 2 * b + 1]) for b in range(NB)], axis=1)

freq_err_bells = np.abs(np.log10(pf / tf)) * 100  # (M, N)
gain_err_bells = np.abs(pg - tg)                  # (M, N)
freq_log_err = freq_err_bells.ravel()
gain_err = gain_err_bells.ravel()

# Val-only (honest held-out): rows, then all bells
freq_log_err_val = freq_err_bells[val_idx_np].ravel()
gain_err_val = gain_err_bells[val_idx_np].ravel()

# Separation diagnostic (3b pattern): error must fall as packing loosens.
# Per-sample metric = tightest adjacent pair.
min_sep_true = np.diff(np.log2(tf), axis=1).min(axis=1)
min_sep_val = min_sep_true[val_idx_np]

print(f"\n{'='*64}")
print(f"LTAS 512 — 5-SPIKE EVALUATION (529D → {NB}×(freq, gain))")
print(f"{'='*64}")
print(f"\nFREQUENCY — full ({len(freq_log_err):,} bells)")
print(f"  Mean log-space:  {freq_log_err.mean():6.3f}%")
print(f"  Median log-space:{np.median(freq_log_err):6.3f}%")
print(f"  Within ±5% log:  {(freq_log_err <= 5).mean()*100:6.2f}%")
print(f"  Per position:    " + "  ".join(f"b{b+1} {freq_err_bells[:, b].mean():.2f}%"
                                         for b in range(NB)))
print(f"FREQUENCY — val-only ({len(freq_log_err_val):,} held-out bells)")
print(f"  Mean log-space:  {freq_log_err_val.mean():6.3f}%  (bar {PASS_FREQ_LOG_PCT}%)")
print(f"  Median log-space:{np.median(freq_log_err_val):6.3f}%")
print(f"  Within ±5% log:  {(freq_log_err_val <= 5).mean()*100:6.2f}%")
print(f"\nMIN-SEPARATION BUCKETS — val-only freq err (must fall as packing loosens)")
for lo, hi in [(1.0, 2.0), (2.0, 4.0), (4.0, 99.0)]:
    m = (min_sep_val >= lo) & (min_sep_val < hi)
    if m.sum():
        print(f"  minsep [{lo:.1f},{hi:>4.1f}) oct: n={m.sum():>5}  "
              f"mean err {freq_err_bells[val_idx_np][m].mean():6.3f}%")
print(f"\nGAIN — full")
print(f"  MAE:             {gain_err.mean():6.3f} dB")
print(f"  Median:          {np.median(gain_err):6.3f} dB")
print(f"  Within ±0.5 dB:  {(gain_err <= 0.5).mean()*100:6.2f}%")
print(f"GAIN — val-only")
print(f"  MAE:             {gain_err_val.mean():6.3f} dB  (bar {PASS_GAIN_MAE_DB} dB)")
print(f"  Median:          {np.median(gain_err_val):6.3f} dB")
print(f"  Within ±0.5 dB:  {(gain_err_val <= 0.5).mean()*100:6.2f}%")
print(f"  Full vs val gap: freq {freq_log_err_val.mean() - freq_log_err.mean():+.3f}%  "
      f"gain {gain_err_val.mean() - gain_err.mean():+.3f} dB")
print(f"\nSamples (true bells low→high → pred):")
for j in range(3):
    idx = int(indices[j])
    t = " + ".join(f"{tf[idx,b]:.0f}Hz/{tg[idx,b]:+.1f}dB" for b in range(NB))
    p = " + ".join(f"{pf[idx,b]:.0f}Hz/{pg[idx,b]:+.1f}dB" for b in range(NB))
    print(f"  true {t}\n  pred {p}")

freq_ok = freq_log_err_val.mean() <= PASS_FREQ_LOG_PCT
gain_ok = gain_err_val.mean() <= PASS_GAIN_MAE_DB
print(f"\n{'='*64}")
if freq_ok and gain_ok:
    print(f"PASSED — 5-spike on 512 ruler (val-only)")
    print(f"  Freq {freq_log_err_val.mean():.3f}% <= {PASS_FREQ_LOG_PCT}%")
    print(f"  Gain {gain_err_val.mean():.3f} dB <= {PASS_GAIN_MAE_DB} dB")
else:
    print(f"FAILED")
    print(f"  Freq {'OK' if freq_ok else 'BAD'} ({freq_log_err_val.mean():.3f}% vs {PASS_FREQ_LOG_PCT}%)")
    print(f"  Gain {'OK' if gain_ok else 'BAD'} ({gain_err_val.mean():.3f} dB vs {PASS_GAIN_MAE_DB} dB)")
print(f"{'='*64}")
