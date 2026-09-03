# ══════════════════════════════════════════════════════════════════════════════
# LTAS 512 — 2-SPIKE: Error Autopsy (runs on saved best_model.pt, no retraining)
# ══════════════════════════════════════════════════════════════════════════════
# Suspects for 2 bells: (a) weak bells (floor is 2 dB — check the [2,3) bin),
# (b) tight separation (superposition — must fall with sep), (c) bell-2
# ordering bias, (d) edges. Convicts one in minutes.
import torch

model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
model.eval()
X = torch.tensor(X_norm, dtype=torch.float32)
with torch.no_grad():
    preds = np.concatenate(
        [model(X[i:i + 1024]).numpy() for i in range(0, len(X), 1024)], axis=0)

pf = np.stack([denormalize_freq(preds[:, 0]), denormalize_freq(preds[:, 2])], axis=1)
tf = np.stack([denormalize_freq(Y[:, 0]), denormalize_freq(Y[:, 2])], axis=1)
pg = np.stack([denormalize_gain_db(preds[:, 1]), denormalize_gain_db(preds[:, 3])], axis=1)
tg = np.stack([denormalize_gain_db(Y[:, 1]), denormalize_gain_db(Y[:, 3])], axis=1)
ferr = np.abs(np.log10(pf / tf)) * 100  # (M, 2)
sep_oct = np.log2(tf[:, 1] / tf[:, 0])
weakest = np.abs(tg).min(axis=1)

print(f"{'='*64}\nERROR AUTOPSY — 2-spike ({len(X):,} samples, {2*len(X):,} bells)\n{'='*64}")

# (A) weakest bell per sample — floor holds?
print("\n(A) FREQ ERR (both bells pooled) BY WEAKEST |GAIN| IN SAMPLE")
for lo, hi in [(2.0, 3.0), (3.0, 6.0), (6.0, 12.01)]:
    m = (weakest >= lo) & (weakest < hi)
    if m.sum():
        print(f"  weakest [{lo:.1f},{hi:>5.2f}): n={m.sum():>5} ({m.mean()*100:5.1f}%)  "
              f"mean err {ferr[m].mean():6.2f}%  within±5% {100*(ferr[m] <= 5).mean():5.1f}%")

# (B) separation — the physics diagnostic
print("\n(B) FREQ ERR BY TRUE SEPARATION (must fall as bells move apart)")
for lo, hi in [(2.0, 3.0), (3.0, 6.0), (6.0, 99.0)]:
    m = (sep_oct >= lo) & (sep_oct < hi)
    if m.sum():
        print(f"  sep [{lo:.1f},{hi:>4.1f}) oct: n={m.sum():>5} ({m.mean()*100:5.1f}%)  "
              f"mean err {ferr[m].mean():6.2f}%  within±5% {100*(ferr[m] <= 5).mean():5.1f}%")

# (C) ordering bias — does the net favor bell 1?
print(f"\n(C) ORDERING BIAS: bell 1 (low) {ferr[:, 0].mean():.3f}%  "
      f"vs bell 2 (high) {ferr[:, 1].mean():.3f}%")
swap = np.abs(np.log10(pf[:, 0] / tf[:, 1])) * 100 < ferr[:, 0]
print(f"  SWAP RATE (pred-1 closer to true-2 than true-1): {swap.mean()*100:.2f}%")

# (D) octave confusions per bell
for b in (0, 1):
    lr = np.log10(pf[:, b] / tf[:, b])
    oct_m = (np.abs(lr - np.log10(2)) < 0.03) | (np.abs(lr + np.log10(2)) < 0.03)
    print(f"  bell {b+1} octave rate: {oct_m.mean()*100:.2f}%")

# (E) edges per bell
print("\n(E) RANGE EDGES (true freq within 5% of log-range ends, per bell)")
for b in (0, 1):
    lo_e = tf[:, b] < 10 ** (FREQ_LOG_MIN + 0.05 * (FREQ_LOG_MAX - FREQ_LOG_MIN))
    hi_e = tf[:, b] > 10 ** (FREQ_LOG_MAX - 0.05 * (FREQ_LOG_MAX - FREQ_LOG_MIN))
    edge = lo_e | hi_e
    print(f"  bell {b+1}: {edge.mean()*100:5.2f}% edge, err {ferr[edge, b].mean():6.2f}%  "
          f"vs interior {ferr[~edge, b].mean():6.2f}%")

print(f"\n{'='*64}\nOverall pooled: {ferr.mean():.3f}% mean, {np.median(ferr):.3f}% median.\n"
      f"If (B) is flat, separation is NOT the problem — look at (A)/(C).\n{'='*64}")
