# ══════════════════════════════════════════════════════════════════════════════
# LTAS 512 — GRID31-3SPIKE-STAGED: Error Autopsy (runs on saved best_model.pt, no retraining)
# ══════════════════════════════════════════════════════════════════════════════
# No ordering, no counting, no separation — suspects are different here:
# (a) which bands are hardest, (b) weak-band attenuation (|label| small →
# nothing to see), (c) hot samples (big corrections), (d) edges of the grid.
import torch

# Latest available checkpoint, not blindly best_model.pt: if the chain stopped
# at a stage gate (seen 5-bell S1), best_model.pt was never written and the
# old code crashed FileNotFoundError here. Autopsy the frontier you have.
_cands = list(CHECKPOINT_DIR.glob('best_*.pt'))
if MODEL_PATH.exists():
    _autopsy_ckpt = MODEL_PATH
elif _cands:
    _autopsy_ckpt = max(_cands, key=lambda p: p.stat().st_mtime)
    print(f"  NOTE: no best_model.pt (chain stopped early) — autopsy on {_autopsy_ckpt.name}")
else:
    raise FileNotFoundError(f"no checkpoints in {CHECKPOINT_DIR}")
print(f"Autopsy checkpoint: {_autopsy_ckpt.name}")
model.load_state_dict(torch.load(_autopsy_ckpt, map_location='cpu'))
model.eval()
X = torch.tensor(X_norm, dtype=torch.float32)
with torch.no_grad():
    preds = np.concatenate(
        [model(X[i:i + 1024]).numpy() for i in range(0, len(X), 1024)], axis=0)

pred_db = denormalize_grid_db(preds)
true_db = denormalize_grid_db(Y)
err = np.abs(pred_db - true_db)  # (M, 31)
absl = np.abs(true_db)

print(f"{'='*64}\nERROR AUTOPSY — grid31-3spike-staged ({len(X):,} samples, {err.size:,} band values)\n{'='*64}")

# (E) err by curriculum stage — the interpolation payoff must show here: S3
# (overlap) is the regime the chain was built to teach. Stage ids ride in
# data.npz (mirrored locally even in COMPLETE sessions — see cell_5).
_st = np.array(np.load(DATA_DIR / 'data.npz', allow_pickle=True)['stage']).reshape(-1)
print("\n(E) ERR BY CURRICULUM STAGE")
for k in [1, 2, 3]:
    m = _st == k
    if m.sum():
        print(f"  S{k} {STAGE_NAMES[k-1]}: n={m.sum():>6,}  mean err {err[m].mean():5.2f} dB  "
              f"median {np.median(err[m]):5.2f}  within±0.5 {100*(err[m] <= 0.5).mean():5.1f}%")

# (A) per-band ranking — where does the ruler go blind?
print("\n(A) PER-BAND MAE, worst 8 then best 3")
_rank = np.argsort(err.mean(axis=0))[::-1]
for b in _rank[:8]:
    print(f"  band {b:>2} @{GRID_FREQS[b]:>7.0f} Hz: {err[:, b].mean():5.2f} dB  "
          f"within±0.5 {100*(err[:, b] <= 0.5).mean():5.1f}%")
print("  ...")
for b in _rank[-3:]:
    print(f"  band {b:>2} @{GRID_FREQS[b]:>7.0f} Hz: {err[:, b].mean():5.2f} dB  "
          f"within±0.5 {100*(err[:, b] <= 0.5).mean():5.1f}%")

# (B) weak bands — small |label| means little signal (the grid version of weak bells)
print("\n(B) ERR BY TRUE |BAND GAIN| BIN")
for lo, hi in [(0.0, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, 99.0)]:
    m = (absl >= lo) & (absl < hi)
    if m.sum():
        print(f"  |label| [{lo:>3.1f},{hi:>5.1f}): {m.mean()*100:5.1f}% of values  "
              f"mean err {err[m].mean():5.2f} dB")

# (C) hot samples — big total corrections (tertiles; fixed bins all landed in one)
hot = absl.sum(axis=1)
_q33, _q67 = np.quantile(hot, [1 / 3, 2 / 3])
print(f"\n(C) ERR BY SAMPLE TOTAL CORRECTION (tertiles {_q33:.0f}/{_q67:.0f} dB)")
for lo, hi, tag in [(0, _q33, 'low'), (_q33, _q67, 'mid'), (_q67, np.inf, 'high')]:
    m = (hot >= lo) & (hot < hi)
    if m.sum():
        print(f"  total {tag}: n={m.sum():>5} ({m.mean()*100:5.1f}%)  "
              f"mean err {err[m].mean():5.2f} dB")

# (D) grid edges — outermost bands have one neighbor
edge = np.zeros_like(err, dtype=bool)
edge[:, 0], edge[:, -1] = True, True
print(f"\n(D) GRID EDGES (bands 0@{GRID_FREQS[0]:.0f}Hz + 30@{GRID_FREQS[-1]:.0f}Hz): "
      f"err {err[edge].mean():.2f} dB  vs interior {err[~edge].mean():.2f} dB")

# (F) signed bias — shrinkage measured directly, not inferred. Shrinkage reads
# as bias TOWARD ZERO: positive labels predicted low (negative signed err),
# negative labels predicted high (positive signed err), growing with |label|.
# The HOT_W fix lives or dies here: the ≥8 bin bias must shrink vs v1's run.
print("\n(F) SIGNED BIAS BY |LABEL| BIN (pred − true; shrinkage pulls toward 0)")
_signed = pred_db - true_db
for lo, hi in [(0.0, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, 99.0)]:
    m = (absl >= lo) & (absl < hi)
    if m.sum():
        _mp = m & (true_db > 0)
        _mn = m & (true_db < 0)
        print(f"  |label| [{lo:>3.1f},{hi:>5.1f}): signed {_signed[m].mean():+6.2f} dB  "
              f"(pos-labels {_signed[_mp].mean():+6.2f} / neg-labels {_signed[_mn].mean():+6.2f})")

print(f"\n{'='*64}\nOverall pooled: {err.mean():.3f} dB mean, {np.median(err):.3f} dB median.\n"
       f"If (B) shows err flat across |label|, the head is calibrated — look at (A).\n"
       f"If (F) shows bias toward 0 growing with |label|, HOT_W needs raising.\n{'='*64}")
