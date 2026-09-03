# ══════════════════════════════════════════════════════════════════════════════
# LTAS 512 — 5-SPIKE: Error Autopsy (runs on saved best_model.pt, no retraining)
# ══════════════════════════════════════════════════════════════════════════════
# Suspects for 5 bells: (a) weak bells (floor is 2 dB — check the [2,3) bin),
# (b) tight packing (min-sep buckets — must fall as packing loosens),
# (c) middle-bell crowding (per-position), (d) rank violations (ordering
# breaks — the N-bell generalization of swap rate), (e) edges.
import torch

model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
model.eval()
X = torch.tensor(X_norm, dtype=torch.float32)
with torch.no_grad():
    preds = np.concatenate(
        [model(X[i:i + 1024]).numpy() for i in range(0, len(X), 1024)], axis=0)

NB = N_BELLS
pf = np.stack([denormalize_freq(preds[:, 2 * b]) for b in range(NB)], axis=1)
tf = np.stack([denormalize_freq(Y[:, 2 * b]) for b in range(NB)], axis=1)
pg = np.stack([denormalize_gain_db(preds[:, 2 * b + 1]) for b in range(NB)], axis=1)
tg = np.stack([denormalize_gain_db(Y[:, 2 * b + 1]) for b in range(NB)], axis=1)
ferr = np.abs(np.log10(pf / tf)) * 100  # (M, N)
min_sep = np.diff(np.log2(tf), axis=1).min(axis=1)
weakest = np.abs(tg).min(axis=1)

print(f"{'='*64}\nERROR AUTOPSY — 5-spike ({len(X):,} samples, {NB*len(X):,} bells)\n{'='*64}")

# (A) weakest bell per sample — floor holds?
print("\n(A) FREQ ERR (all bells pooled) BY WEAKEST |GAIN| IN SAMPLE")
for lo, hi in [(2.0, 3.0), (3.0, 6.0), (6.0, 12.01)]:
    m = (weakest >= lo) & (weakest < hi)
    if m.sum():
        print(f"  weakest [{lo:.1f},{hi:>5.2f}): n={m.sum():>5} ({m.mean()*100:5.1f}%)  "
              f"mean err {ferr[m].mean():6.2f}%  within±5% {100*(ferr[m] <= 5).mean():5.1f}%")

# (B) packing — the physics diagnostic
print("\n(B) FREQ ERR BY SAMPLE MIN-SEPARATION (must fall as packing loosens)")
for lo, hi in [(1.0, 2.0), (2.0, 4.0), (4.0, 99.0)]:
    m = (min_sep >= lo) & (min_sep < hi)
    if m.sum():
        print(f"  minsep [{lo:.1f},{hi:>4.1f}) oct: n={m.sum():>5} ({m.mean()*100:5.1f}%)  "
              f"mean err {ferr[m].mean():6.2f}%  within±5% {100*(ferr[m] <= 5).mean():5.1f}%")

# (C) per-position crowding — middle bells have two neighbors
print("\n(C) PER-POSITION FREQ ERR (b1/b5 have one neighbor, b2–b4 have two)")
for b in range(NB):
    print(f"  bell {b+1}: mean err {ferr[:, b].mean():6.2f}%  "
          f"within±5% {100*(ferr[:, b] <= 5).mean():5.1f}%")

# (D) rank violations — pred order disagrees with true order
rank_viol = (np.argsort(np.argsort(pf, axis=1), axis=1)
             != np.argsort(np.argsort(tf, axis=1), axis=1)).any(axis=1)
print(f"\n(D) RANK VIOLATIONS (any bell out of order): {rank_viol.mean()*100:.2f}% of samples")
print(f"  violators mean err {ferr[rank_viol].mean():.2f}%  "
      f"vs clean {ferr[~rank_viol].mean():.2f}%")

# (E) edges, all bells pooled
lo_e = tf < 10 ** (FREQ_LOG_MIN + 0.05 * (FREQ_LOG_MAX - FREQ_LOG_MIN))
hi_e = tf > 10 ** (FREQ_LOG_MAX - 0.05 * (FREQ_LOG_MAX - FREQ_LOG_MIN))
edge = lo_e | hi_e
print(f"\n(E) RANGE EDGES (pooled): {edge.mean()*100:5.2f}% of bells, "
      f"err {ferr[edge].mean():6.2f}%  vs interior {ferr[~edge].mean():6.2f}%")

print(f"\n{'='*64}\nOverall pooled: {ferr.mean():.3f}% mean, {np.median(ferr):.3f}% median.\n"
      f"If (B) is flat, packing is NOT the problem — look at (A)/(D).\n{'='*64}")
