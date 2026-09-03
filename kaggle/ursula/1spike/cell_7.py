# ══════════════════════════════════════════════════════════════════════════════
# LTAS 512 — 1-SPIKE: Error Autopsy (runs on saved best_model.pt, no retraining)
# ══════════════════════════════════════════════════════════════════════════════
# Mean freq err (5.9%) >> median (2.6%) means a TAIL population blows the mean.
# Suspects: (a) weak bells (|gain| ~0 → unanswerable), (b) octave confusions,
# (c) range-edge effects. This cell convicts one of them in minutes.
import torch

model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
model.eval()
X = torch.tensor(X_norm, dtype=torch.float32)
with torch.no_grad():
    preds = np.concatenate(
        [model(X[i:i + 1024]).numpy() for i in range(0, len(X), 1024)], axis=0)

pred_f = denormalize_freq(preds[:, 0])
true_f = denormalize_freq(Y[:, 0])
pred_g = denormalize_gain_db(preds[:, 1])
true_g = denormalize_gain_db(Y[:, 1])
log_ratio = np.log10(pred_f / true_f)
freq_err = np.abs(log_ratio) * 100
abs_gain = np.abs(true_g)

print(f"{'='*64}\nERROR AUTOPSY — 1-spike ({len(X):,} bells)\n{'='*64}")

# Suspect A: weak bells
print("\n(A) FREQ ERR BY |GAIN| BIN — weak bells ask unanswerable questions")
for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 6), (6, 12.01)]:
    m = (abs_gain >= lo) & (abs_gain < hi)
    if m.sum():
        print(f"  |gain| [{lo:>2},{hi:>5.2f}): n={m.sum():>5} ({m.mean()*100:5.1f}%)  "
              f"mean err {freq_err[m].mean():6.2f}%  within±5% {100*(freq_err[m] <= 5).mean():5.1f}%")
for floor in [2.0, 3.0]:
    m = abs_gain >= floor
    print(f"  COUNTERFACTUAL |gain|≥{floor:.0f}dB: n={m.sum():>5} ({m.mean()*100:5.1f}%)  "
          f"mean err {freq_err[m].mean():6.3f}%")

# Suspect B: octave confusions (pred ≈ 2x or 1/2x true within ±7%)
oct_up = np.abs(log_ratio - np.log10(2)) < 0.03
oct_dn = np.abs(log_ratio + np.log10(2)) < 0.03
oct_m = oct_up | oct_dn
print(f"\n(B) OCTAVE CONFUSIONS: {(oct_m).mean()*100:.2f}% of bells "
      f"(up {oct_up.mean()*100:.2f}% / down {oct_dn.mean()*100:.2f}%)")
rest = ~(oct_m)
print(f"  mean err excl. octaves: {freq_err[rest].mean():.3f}%  "
      f"(incl: {freq_err.mean():.3f}%)")

# Suspect C: range edges (true freq within 5% of log-range ends)
lo_e = true_f < 10 ** (FREQ_LOG_MIN + 0.05 * (FREQ_LOG_MAX - FREQ_LOG_MIN))
hi_e = true_f > 10 ** (FREQ_LOG_MAX - 0.05 * (FREQ_LOG_MAX - FREQ_LOG_MIN))
edge = lo_e | hi_e
print(f"\n(C) RANGE EDGES: {edge.mean()*100:.2f}% of bells, mean err {freq_err[edge].mean():.2f}%  "
      f"vs interior {freq_err[~edge].mean():.2f}%")

# Suspect D: true-freq bands (audibility varies across spectrum)
print("\n(D) FREQ ERR BY TRUE-FREQ BAND")
for lo, hi in [(100, 300), (300, 1000), (1000, 3000), (3000, 6000), (6000, 12001)]:
    m = (true_f >= lo) & (true_f < hi)
    if m.sum():
        print(f"  [{lo:>5},{hi:>6}): n={m.sum():>5}  mean err {freq_err[m].mean():6.2f}%  "
              f"within±5% {100*(freq_err[m] <= 5).mean():5.1f}%")

print(f"\n{'='*64}\nVERDICT — read the table that concentrates the tail.\n"
      f"If (A): gain floor. If (B): capacity. If (C/D): edge/band curriculum.\n{'='*64}")
