# ══════════════════════════════════════════════════════════════════════════════
# LTAS 512 — GRID31-2SPIKE: Train + Evaluate (529D → 31 band gains + closed-loop)
# ══════════════════════════════════════════════════════════════════════════════
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.interpolate import PchipInterpolator
from scipy.signal import fftconvolve, firwin2

class Predictor512_Grid31_2Spike(nn.Module):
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

model = Predictor512_Grid31_2Spike().to(device)
from pathlib import Path as _Path
_pretrain_path = _Path(PRETRAINED_MODEL_PATH) if PRETRAINED_MODEL_PATH else None
if _pretrain_path and _pretrain_path.exists():
    state = torch.load(str(_pretrain_path), map_location='cpu')
    own = model.state_dict()
    transferred = {k: v for k, v in state.items() if k in own and v.shape == own[k].shape}
    model.load_state_dict(transferred, strict=False)
    print(f"Transferred {sum(v.numel() for v in transferred.values()):,} params from literacy trunk")
    if not transferred:
        print(f"  (fresh {HIDDEN_DIM}-wide train — shapes changed, nothing to transfer)")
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
# Squared error to train (mean-seeking undoes L1's median-shrinkage on hot
# bands); TOPK_FRAC narrows it to the worst predictions when < 1.0.
# L1 to validate/select (the bar is MAE — standard train/val split).
val_criterion = nn.L1Loss()
best_val_loss = float('inf')
patience_counter = 0

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        err = (model(xb) - yb) ** 2
        if TOPK_FRAC < 1.0:
            k = max(1, int(err.numel() * TOPK_FRAC))
            loss = torch.topk(err.reshape(-1), k).values.mean()
        else:
            loss = err.mean()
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
            val_loss += val_criterion(model(xb), yb).item() * len(xb)
    val_loss /= n_val
    scheduler.step()
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), MODEL_PATH)
    else:
        patience_counter += 1
    if (epoch + 1) % 25 == 0 or epoch == 0:
        print(f"  Epoch {epoch+1:>3}/{EPOCHS}  train(MSE)={train_loss:.6f}  val(L1)={val_loss:.6f}  lr={scheduler.get_last_lr()[0]:.2e}")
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

# Y layout: 31 fixed-band gains in dB (plugin-range normalized in cell_5)
pred_db = denormalize_grid_db(preds)   # (M, 31)
true_db = denormalize_grid_db(Y)       # (M, 31)
band_err = np.abs(pred_db - true_db)
band_err_val = band_err[val_idx_np]

print(f"\n{'='*64}")
print(f"LTAS 512 — GRID31-2SPIKE EVALUATION (529D → 31 band gains, 2 bells)")
print(f"{'='*64}")
print(f"\nPER-BAND GAIN — full ({band_err.size:,} values)")
print(f"  MAE:             {band_err.mean():6.3f} dB")
print(f"  Median:          {np.median(band_err):6.3f} dB")
print(f"  Within ±0.5 dB:  {(band_err <= 0.5).mean()*100:6.2f}%")
_worst = np.argsort(band_err.mean(axis=0))[::-1][:5]
print(f"  Worst bands:     " + "  ".join(f"[{b}@{GRID_FREQS[b]:.0f}Hz {band_err[:, b].mean():.2f}dB]"
                                         for b in _worst))
print(f"PER-BAND GAIN — val-only ({band_err_val.size:,} held-out)")
print(f"  MAE:             {band_err_val.mean():6.3f} dB  (bar {PASS_GAIN_MAE_DB} dB)")
print(f"  Median:          {np.median(band_err_val):6.3f} dB")
print(f"  Within ±0.5 dB:  {(band_err_val <= 0.5).mean()*100:6.2f}%")
print(f"  Full vs val gap: {band_err_val.mean() - band_err.mean():+.3f} dB")
gain_ok = band_err_val.mean() <= PASS_GAIN_MAE_DB

# ── Closed-loop: the product truth ───────────────────────────────────────────
# Re-synthesize held-out degradations from stored params, repair with the
# fixed 2-pass FIR method + biquad diagnostic, re-extract, measure % closer
# to clean (validation-step semantics, bar 70% on the pass-2 mean):
#  (FIRp1) spline render of the predicted shape via firwin2 — recorded;
#  (FIRp2) re-read the repaired audio, correct the residual — THE gate,
#        measures the method the product runs (agents_flow Phase 5);
#  (BQ)  peak-picked inverse bells through the REAL biquad plugin — diagnostic,
#        measures biquad-rendering limits (skirt pile-up), not net quality.
print(f"\nCLOSED-LOOP REPAIR — {CLOSELOOP_N} held-out samples (2-pass FIR method + biquad diagnostic)")

_FIR_DENSE_F = np.logspace(np.log10(20.0), np.log10(24000.0), 512)
_FIR_LOGF = np.log2(GRID_FREQS)

def _fir_correction_taps(inv_db):
    """Render the inverse-correction curve (PCHIP through grid points — the
    graphic-display paradigm, no bells, no Q) as a linear-phase FIR."""
    pchip = PchipInterpolator(_FIR_LOGF, np.asarray(inv_db), extrapolate=True)
    curve = pchip(np.log2(_FIR_DENSE_F))
    curve[_FIR_DENSE_F < GRID_FREQS[0]] = inv_db[0]
    curve[_FIR_DENSE_F > GRID_FREQS[-1]] = inv_db[-1]
    amp = 10.0 ** (curve / 20.0)
    f = np.concatenate([[0.0], _FIR_DENSE_F])
    f[0], f[-1] = 0.0, SR / 2  # exact endpoints (logspace float dust)
    a = np.concatenate([[amp[0]], amp])
    return firwin2(CLOSELOOP_FIR_TAPS, f, a, fs=SR)

_FIR_DELAY = (CLOSELOOP_FIR_TAPS - 1) // 2
_data_path = DATA_DIR / 'data.npz'
if not _data_path.exists():
    # COMPLETE-mode session: generation was skipped, so no local copy exists.
    # Read the params from the wired file instead of crashing.
    _fb = globals().get('COMPLETE_DATASET_PATH')
    _fb = _Path(_fb) if _fb else None
    if _fb is not None and _fb.is_dir():
        _fb = _fb / 'data.npz'
    if _fb is not None and _fb.exists():
        print(f"  Local data.npz missing — reading closed-loop params from COMPLETE {_fb}")
        _data_path = _fb
_data_full = np.load(_data_path, allow_pickle=True)
_Fp, _Gp, _Cp = (np.array(_data_full['F_params']), np.array(_data_full['G_params']),
                 np.array(_data_full['clip_idx']))
_rng = np.random.RandomState(RNG_SEED)
_cand = [int(i) for i in val_idx_np if _Cp[i] >= 0]
_sel = _rng.choice(_cand, size=min(CLOSELOOP_N, len(_cand)), replace=False)

def _norm_metrics(audio):
    m = extract_metrics_529d(audio).astype(np.float32)
    for _idx in normalizer['hz_log_indices']:
        m[_idx] = np.log1p(m[_idx])
    return (m - metric_min) / metric_range

# METHOD UNDER TEST (declared before measuring): fixed 2-pass composed FIR —
# the product's reflection loop (agents_flow Phase 5) with iterations pinned
# at two. Pass 1 corrects the degradation; pass 2 re-reads the repaired
# audio and corrects the residual. No per-sample selection, no tuning knobs.
model.eval()
_closers_p1, _closers_p2, _closers_bq = [], [], []
for _k, _idx in enumerate(_sel):
    _ci = int(_Cp[_idx])
    _clip = clean_clips[_ci]
    _true_bands = [{"freq_hz": float(f), "gain_db": float(g),
                    "q": EQ_FIXED_Q, "filter_type": "peak"}
                   for f, g in zip(_Fp[_idx], _Gp[_idx])]
    _deg, _ = eq_plugin.process(_clip, sr=SR, bands=_true_bands)
    _deg = np.clip(_deg, -1.0, 1.0)
    # (FIR) render the predicted inverse shape directly — no bells, no Q.
    _taps = _fir_correction_taps(-pred_db[_idx])
    _full = fftconvolve(_deg, _taps, mode='full')
    _rep_fir = np.clip(_full[_FIR_DELAY:_FIR_DELAY + len(_deg)], -1.0, 1.0)
    # (FIR pass 2) residual correction from the repaired audio's own metrics.
    _m_rep1 = _norm_metrics(_rep_fir)
    with torch.no_grad():
        _p2 = model(torch.tensor(_m_rep1, dtype=torch.float32).unsqueeze(0).to(device)).cpu().numpy()[0]
    _taps2 = _fir_correction_taps(-denormalize_grid_db(_p2))
    _full2 = fftconvolve(_rep_fir, _taps2, mode='full')
    _rep2 = np.clip(_full2[_FIR_DELAY:_FIR_DELAY + len(_deg)], -1.0, 1.0)
    # (BQ) peak-picked inverse bells through the real plugin (diagnostic).
    _pmag = np.abs(pred_db[_idx])
    _peaks = [b for b in range(GRID_N) if _pmag[b] > DECODE_THRESH_DB
              and (b == 0 or _pmag[b] >= _pmag[b - 1])
              and (b == GRID_N - 1 or _pmag[b] >= _pmag[b + 1])]
    _inv_bands = [{"freq_hz": float(GRID_FREQS[b]), "gain_db": float(-pred_db[_idx, b]),
                   "q": DECODE_Q, "filter_type": "peak"} for b in _peaks]
    _rep_bq, _ = eq_plugin.process(_deg, sr=SR, bands=_inv_bands)
    _rep_bq = np.clip(_rep_bq, -1.0, 1.0)
    _m_clean, _m_deg = _norm_metrics(_clip), _norm_metrics(_deg)
    _deg_mae = np.abs(_m_deg - _m_clean).mean()
    for _rep, _acc in ((_rep_fir, _closers_p1), (_rep2, _closers_p2), (_rep_bq, _closers_bq)):
        _rep_mae = np.abs(_norm_metrics(_rep) - _m_clean).mean()
        _acc.append(100.0 * (1.0 - _rep_mae / (_deg_mae + 1e-12)))
    if (_k + 1) % 50 == 0:
        print(f"  ...{_k + 1}/{len(_sel)}")
_closers_p1, _closers_p2, _closers_bq = (np.array(_closers_p1), np.array(_closers_p2),
                                         np.array(_closers_bq))
print(f"  FIRp1 mean closer:{_closers_p1.mean():6.2f}%  (record)  "
      f"≥70%: {(_closers_p1 >= 70).mean()*100:5.1f}%  improved: {(_closers_p1 > 0).mean()*100:5.1f}%")
print(f"  FIRp2 mean closer:{_closers_p2.mean():6.2f}%  (bar {PASS_CLOSELOOP_PCT}%)  "
      f"≥70%: {(_closers_p2 >= 70).mean()*100:5.1f}%  improved: {(_closers_p2 > 0).mean()*100:5.1f}%")
print(f"  BQ   mean closer:{_closers_bq.mean():6.2f}%  (diagnostic)  "
      f"≥70%: {(_closers_bq >= 70).mean()*100:5.1f}%  improved: {(_closers_bq > 0).mean()*100:5.1f}%")
loop_ok = _closers_p2.mean() >= PASS_CLOSELOOP_PCT

print(f"\nSamples (true grid peaks → pred, top-3 bands by |true|):")
for j in range(3):
    idx = int(indices[j])
    _top = np.argsort(np.abs(true_db[idx]))[::-1][:3]
    t = " + ".join(f"{GRID_FREQS[b]:.0f}Hz:{true_db[idx, b]:+.1f}dB" for b in _top)
    p = " + ".join(f"{GRID_FREQS[b]:.0f}Hz:{pred_db[idx, b]:+.1f}dB" for b in _top)
    print(f"  true {t}\n  pred {p}")

print(f"\n{'='*64}")
if gain_ok and loop_ok:
    print(f"PASSED — grid31-2spike on 512 ruler (val-only + 2-pass FIR loop)")
    print(f"  Gain {band_err_val.mean():.3f} dB <= {PASS_GAIN_MAE_DB} dB")
    print(f"  FIRp2 loop {_closers_p2.mean():.2f}% >= {PASS_CLOSELOOP_PCT}%  "
          f"(pass-1 {_closers_p1.mean():.2f}%, biquad {_closers_bq.mean():.2f}%)")
else:
    print(f"FAILED")
    print(f"  Gain {'OK' if gain_ok else 'BAD'} ({band_err_val.mean():.3f} dB vs {PASS_GAIN_MAE_DB} dB)")
    print(f"  FIRp2 loop {'OK' if loop_ok else 'BAD'} ({_closers_p2.mean():.2f}% vs {PASS_CLOSELOOP_PCT}%)")
    print(f"  (pass-1 {_closers_p1.mean():.2f}%, biquad {_closers_bq.mean():.2f}%)")
print(f"{'='*64}")
