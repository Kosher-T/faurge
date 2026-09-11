# ══════════════════════════════════════════════════════════════════════════════
# LTAS 512 — GRID31-5SPIKE-STAGED: Train ×3 (hot-weighted) + Evaluate + forgetting matrix
# ══════════════════════════════════════════════════════════════════════════════
# Three chained trainings in one cell, cumulative data: S1 (2K wide) → S1+S2
# (8K +adjacent) → all (24K +overlap). Best of each stage seeds the next
# (fresh optimizer + restarted cosine each stage; every weight trains, same
# as the 1→2 full transfer). Per-stage gain bars in cell_1 STAGE_PASS_GAIN_DB:
# a missed stage gate STOPS the chain. The FIR loop gates only the final
# stage (stratified across stages so each regime reads separately).
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.interpolate import PchipInterpolator
from scipy.signal import fftconvolve, firwin2

class Predictor512_Grid31_5SpikeStaged(nn.Module):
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

model = Predictor512_Grid31_5SpikeStaged().to(device)
from pathlib import Path as _Path
_pretrain_path = _Path(PRETRAINED_MODEL_PATH) if PRETRAINED_MODEL_PATH else None
if _pretrain_path and _pretrain_path.exists():
    state = torch.load(str(_pretrain_path), map_location='cpu')
    own = model.state_dict()
    transferred = {k: v for k, v in state.items() if k in own and v.shape == own[k].shape}
    model.load_state_dict(transferred, strict=False)
    print(f"Transferred {sum(v.numel() for v in transferred.values()):,} params from v2 best model")
    if not transferred:
        print(f"  (fresh {HIDDEN_DIM}-wide train — shapes changed, nothing to transfer)")
else:
    print(f"No pretrained at {PRETRAINED_MODEL_PATH} — training from scratch")
print(f"Model total: {sum(p.numel() for p in model.parameters()):,} params")

X = torch.tensor(X_norm, dtype=torch.float32)
Y_t = torch.tensor(Y, dtype=torch.float32)
_stage = np.array(stage).reshape(-1).astype(np.int64)
n_total = len(X)

# Per-stage 80/20 splits (independent streams so stage val sets don't overlap
# by construction accident — seed + stage id per stream).
_tr, _va = {}, {}
for k in [1, 2, 3]:
    idx = np.where(_stage == k)[0]
    g = torch.Generator().manual_seed(RNG_SEED + k)
    perm = torch.randperm(len(idx), generator=g).numpy()
    cut = int(len(idx) * TRAIN_SPLIT)
    _tr[k], _va[k] = idx[perm[:cut]], idx[perm[cut:]]
    print(f"S{k} {STAGE_NAMES[k-1]}: train {len(_tr[k]):,}  val {len(_va[k]):,}")

val_criterion = nn.L1Loss()

def _train_stage(k, cum_tr, cum_va, init_path):
    """Train on cumulative stages ≤k from init_path. Returns best-val-loss."""
    sk = f"best_s{k}.pt" if k < 3 else "best_model.pt"
    ckpt = CHECKPOINT_DIR / sk
    if init_path is not None and _Path(init_path).exists():
        model.load_state_dict(torch.load(str(init_path), map_location='cpu'))
    else:
        print(f"  S{k} no init checkpoint — training from current weights")
    model.to(device)
    train_loader = DataLoader(TensorDataset(X[cum_tr], Y_t[cum_tr]),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(X[cum_va], Y_t[cum_va]), batch_size=BATCH_SIZE)
    n_tr, n_va = len(cum_tr), len(cum_va)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    best, stale = float('inf'), 0
    for epoch in range(EPOCHS):
        model.train()
        tl = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            err = (model(xb) - yb) ** 2
            # V2 FIX — hot-weighted MSE: w = 1 + HOT_W*|true_dB|/24 (|yb-0.5|*2
            # in norm units). Large corrections get up to (1+HOT_W)× gradient
            # against the systematic shrinkage cell_7 measures. Weighted by
            # TRUE labels (not error, unlike TOPK) so no gradient is discarded.
            # HOT_W=0 in cell_1 recovers plain mean (ablation switch).
            with torch.no_grad():
                _w = 1.0 + HOT_W * (yb - 0.5).abs() * 2.0
            werr = err * _w
            if TOPK_FRAC < 1.0:
                kk = max(1, int(werr.numel() * TOPK_FRAC))
                loss = torch.topk(werr.reshape(-1), kk).values.mean()
            else:
                loss = werr.mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tl += loss.item() * len(xb)
        tl /= n_tr
        model.eval()
        vl = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                vl += val_criterion(model(xb), yb).item() * len(xb)
        vl /= n_va
        scheduler.step()
        if vl < best:
            best, stale = vl, 0
            torch.save(model.state_dict(), ckpt)
        else:
            stale += 1
        if (epoch + 1) % 25 == 0 or epoch == 0:
            print(f"  S{k} epoch {epoch+1:>3}/{EPOCHS}  train(MSE)={tl:.6f}  "
                  f"val(L1)={vl:.6f}  lr={scheduler.get_last_lr()[0]:.2e}")
        if stale >= PATIENCE:
            print(f"  S{k} early stop at epoch {epoch+1}")
            break
    print(f"  S{k} best val loss: {best:.6f} → {ckpt.name}")
    return best, ckpt

def _stage_gain_report(ks, tag):
    """Val-only per-band gain MAE over cumulative stages ks (denormalized dB),
    plus the hot bin (|true|≥8 dB) the HOT_W fix targets."""
    model.eval()
    idx = np.concatenate([_va[k] for k in ks])
    with torch.no_grad():
        pr = model(X[idx].to(device)).cpu().numpy()
    _tdb = denormalize_grid_db(Y[idx])
    err = np.abs(denormalize_grid_db(pr) - _tdb)
    _hot = np.abs(_tdb) >= 8.0
    print(f"  [{tag}] val MAE {err.mean():.3f} dB (median {np.median(err):.3f}, "
          f"{(err <= 0.5).mean()*100:.1f}% ±0.5, n={len(idx):,}; "
          f"hot-bin {err[_hot].mean():.3f} dB on {_hot.mean()*100:.1f}% of values)")
    return err.mean()

_stage_ckpts = {}
_cum_tr = np.array([], dtype=np.int64)
_cum_va = np.array([], dtype=np.int64)
_chain_ok = True
_init = _pretrain_path
for k in [1, 2, 3]:
    _cum_tr = np.concatenate([_cum_tr, _tr[k]])
    _cum_va = np.concatenate([_cum_va, _va[k]])
    print(f"\n── STAGE {k}/3 ({STAGE_NAMES[k-1]}): training on {len(_cum_tr):,} "
          f"(val {len(_cum_va):,}), init from {_init} ──")
    best, ckpt = _train_stage(k, _cum_tr, _cum_va, _init)
    _stage_ckpts[k] = ckpt
    model.load_state_dict(torch.load(str(ckpt), map_location='cpu'))
    cum_mae = _stage_gain_report(list(range(1, k + 1)), f"S{k} cumulative val")
    _stage_gain_report([k], f"S{k} stage-only val")
    bar = STAGE_PASS_GAIN_DB[k - 1]
    if cum_mae <= bar:
        print(f"  S{k} GATE PASS ({cum_mae:.3f} <= {bar} dB)")
        _init = ckpt
    else:
        print(f"  S{k} GATE FAIL ({cum_mae:.3f} > {bar} dB) — stopping the chain")
        _chain_ok = False
        break

# ── Forgetting matrix: every checkpoint × every stage val ────────────────────
# Catastrophic forgetting reads as OFF-DIAGONAL REGRESSION: S1 val at S1-time
# was 0.234; if the final row shows S1 at 0.40, S3 ate S1. Diagonal = value
# when that stage was the frontier; rows below it must not drift. Flag >0.05.
print(f"\nFORGETTING MATRIX — val MAE per (checkpoint row × stage-val column)")
_FM = {}
for _ck in sorted(_stage_ckpts):
    model.load_state_dict(torch.load(str(_stage_ckpts[_ck]), map_location='cpu'))
    model.eval()
    _FM[_ck] = {}
    with torch.no_grad():
        for _s in [1, 2, 3]:
            _pr = model(X[_va[_s]].to(device)).cpu().numpy()
            _FM[_ck][_s] = float(np.abs(denormalize_grid_db(_pr)
                                        - denormalize_grid_db(Y[_va[_s]])).mean())
print(f"  {'ckpt':>6} | {'S1 wide':>8} {'S2 adj':>8} {'S3 over':>8}")
for _ck in sorted(_FM):
    print(f"  {'s'+str(_ck) if _ck < 3 else 'final':>6} | "
          + " ".join(f"{_FM[_ck][_s]:8.3f}" for _s in [1, 2, 3]))
_forget_ok = True
for _s in [1, 2, 3]:
    _t0 = _FM[_s][_s] if _s in _FM else None  # stage-time value (diagonal)
    _t1 = _FM[max(_FM)][_s]                   # final-checkpoint value
    if _t0 is not None and _t1 - _t0 > 0.05:
        print(f"  FORGETTING: S{_s} {_t0:.3f} → {_t1:.3f} (+{_t1-_t0:.3f}) — "
              f"later stages ate it")
        _forget_ok = False
if _forget_ok:
    print("  No forgetting: every stage val within 0.05 dB of its stage-time value")
_gain_ok_chain = _chain_ok and _forget_ok

# ── Evaluate ─────────────────────────────────────────────────────────────────
model.load_state_dict(torch.load(str(_stage_ckpts[max(_stage_ckpts)]), map_location='cpu'))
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
band_err_val = band_err[_cum_va]

print(f"\n{'='*64}")
print(f"LTAS 512 — GRID31-5SPIKE-STAGED EVALUATION (529D → 31 band gains, 5 bells, HOT_W={HOT_W})")
print(f"{'='*64}")
print(f"\nPER-BAND GAIN — full ({band_err.size:,} values)")
print(f"  MAE:             {band_err.mean():6.3f} dB")
print(f"  Median:          {np.median(band_err):6.3f} dB")
print(f"  Within ±0.5 dB:  {(band_err <= 0.5).mean()*100:6.2f}%")
_worst = np.argsort(band_err.mean(axis=0))[::-1][:5]
print(f"  Worst bands:     " + "  ".join(f"[{b}@{GRID_FREQS[b]:.0f}Hz {band_err[:, b].mean():.2f}dB]"
                                         for b in _worst))
for k in [1, 2, 3]:
    _sv = band_err[_va[k]]
    print(f"  S{k} {STAGE_NAMES[k-1]} val: {_sv.mean():6.3f} dB  "
          f"(median {np.median(_sv):.3f}, {( _sv <= 0.5).mean()*100:.1f}% ±0.5)")
print(f"PER-BAND GAIN — val-only ({band_err_val.size:,} held-out)")
print(f"  MAE:             {band_err_val.mean():6.3f} dB  (bar {PASS_GAIN_MAE_DB} dB)")
print(f"  Median:          {np.median(band_err_val):6.3f} dB")
print(f"  Within ±0.5 dB:  {(band_err_val <= 0.5).mean()*100:6.2f}%")
print(f"  Full vs val gap: {band_err_val.mean() - band_err.mean():+.3f} dB")
gain_ok = _gain_ok_chain and band_err_val.mean() <= PASS_GAIN_MAE_DB

# ── Closed-loop: the product truth ───────────────────────────────────────────
# Re-synthesize held-out degradations from stored params, repair with a single
# FIR render + biquad diagnostic, re-extract, measure % closer to clean
# (validation-step semantics, bar on the FIR mean):
#  (FIR) spline render of the predicted shape via firwin2 — THE gate,
#        measures what the net controls (is the shape right?);
#  (BQ)  peak-picked inverse bells through the REAL biquad plugin — diagnostic,
#        measures biquad-rendering limits (skirt pile-up), not net quality.
# A composed 2-pass variant (re-read repaired audio, correct the residual) was
# tried and REJECTED 2026-09-10 (cell_8): it subtracts 9.2 pts even from true-
# label perfect starts, 93.5% of its corrections sit below the net's 2 dB
# training floor, and big pass-2 corrections hurt more than small ones.
# Stratified across stages: each regime reads separately (the interpolation
# payoff must show in S3, not hide in a wide-spacing average).
print(f"\nCLOSED-LOOP REPAIR — {CLOSELOOP_N} held-out samples, stratified by stage "
      f"(single-pass FIR + biquad diagnostic)")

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
_Sp = np.array(_data_full['stage']).reshape(-1).astype(np.int64)
_rng = np.random.RandomState(RNG_SEED)
# Stratified counts sum to exactly CLOSELOOP_N (200 → 67/67/66).
_sizes = [CLOSELOOP_N // 3 + (1 if k < CLOSELOOP_N % 3 else 0) for k in range(3)]
_sel = []
for k in [1, 2, 3]:
    _cand = [int(i) for i in _va[k] if _Cp[i] >= 0]
    _sel.append(_rng.choice(_cand, size=min(_sizes[k - 1], len(_cand)), replace=False))
_sel = np.concatenate(_sel)

def _norm_metrics(audio):
    m = extract_metrics_529d(audio).astype(np.float32)
    for _idx in normalizer['hz_log_indices']:
        m[_idx] = np.log1p(m[_idx])
    return (m - metric_min) / metric_range

# Single-pass FIR render of the predicted inverse shape (PCHIP curve through
# the 31 bands, firwin2, delay-compensated). No per-sample selection, no
# tuning knobs. Bar in cell_1 PASS_CLOSELOOP_PCT (ceiling-derived).
model.eval()
_closers_p1, _closers_bq, _closer_stage = [], [], []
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
    for _rep, _acc in ((_rep_fir, _closers_p1), (_rep_bq, _closers_bq)):
        _rep_mae = np.abs(_norm_metrics(_rep) - _m_clean).mean()
        _acc.append(100.0 * (1.0 - _rep_mae / (_deg_mae + 1e-12)))
    _closer_stage.append(int(_Sp[_idx]))
    if (_k + 1) % 50 == 0:
        print(f"  ...{_k + 1}/{len(_sel)}")
_closers_p1, _closers_bq = np.array(_closers_p1), np.array(_closers_bq)
_closer_stage = np.array(_closer_stage)
for k in [1, 2, 3]:
    m = _closer_stage == k
    print(f"  S{k} {STAGE_NAMES[k-1]} FIR: {_closers_p1[m].mean():6.2f}%  "
          f"(n={m.sum()})")
print(f"  FIR mean closer:{_closers_p1.mean():6.2f}%  (bar {PASS_CLOSELOOP_PCT}%)  "
      f"≥{PASS_CLOSELOOP_PCT}%: {(_closers_p1 >= PASS_CLOSELOOP_PCT).mean()*100:5.1f}%  "
      f"improved: {(_closers_p1 > 0).mean()*100:5.1f}%")
print(f"  BQ  mean closer:{_closers_bq.mean():6.2f}%  (diagnostic)  "
      f"improved: {(_closers_bq > 0).mean()*100:5.1f}%")
loop_ok = _chain_ok and _closers_p1.mean() >= PASS_CLOSELOOP_PCT

print(f"\nSamples (true grid peaks → pred, top-3 bands by |true|):")
for j in range(3):
    idx = int(_cum_va[j])
    _top = np.argsort(np.abs(true_db[idx]))[::-1][:3]
    t = " + ".join(f"{GRID_FREQS[b]:.0f}Hz:{true_db[idx, b]:+.1f}dB" for b in _top)
    p = " + ".join(f"{GRID_FREQS[b]:.0f}Hz:{pred_db[idx, b]:+.1f}dB" for b in _top)
    print(f"  true {t}\n  pred {p}")

print(f"\n{'='*64}")
if gain_ok and loop_ok:
    print(f"PASSED — grid31-5spike-staged on 512 ruler (val-only + single-pass FIR loop)")
    print(f"  Gain {band_err_val.mean():.3f} dB <= {PASS_GAIN_MAE_DB} dB")
    print(f"  FIR loop {_closers_p1.mean():.2f}% >= {PASS_CLOSELOOP_PCT}%  "
          f"(biquad diagnostic {_closers_bq.mean():.2f}%)")
else:
    print(f"FAILED")
    print(f"  Chain {'OK' if _chain_ok else 'STOPPED at a stage gate'} / "
          f"forgetting {'OK' if _forget_ok else 'DETECTED'}")
    print(f"  Gain {'OK' if band_err_val.mean() <= PASS_GAIN_MAE_DB else 'BAD'} "
          f"({band_err_val.mean():.3f} dB vs {PASS_GAIN_MAE_DB} dB)")
    print(f"  FIR loop {'OK' if _closers_p1.mean() >= PASS_CLOSELOOP_PCT else 'BAD'} "
          f"({_closers_p1.mean():.2f}% vs {PASS_CLOSELOOP_PCT}%)")
    print(f"  (biquad diagnostic {_closers_bq.mean():.2f}%)")
print(f"{'='*64}")
