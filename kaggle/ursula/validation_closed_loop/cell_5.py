# ══════════════════════════════════════════════════════════════════════════════
# Validation — Closed-Loop Repair: predict → invert → re-measure
# ══════════════════════════════════════════════════════════════════════════════
# Generates held-out degradations (not seen during training), predicts 2-bell
# params with the Step 3b model, applies inverse EQ, and scores
# repaired-vs-clean vs degraded-vs-clean.

import json
import torch
import torch.nn as nn

# ── Load normalizer ───────────────────────────────────────────────────────────
with open(PRETRAINED_NORMALIZER_PATH) as f:
    normalizer = json.load(f)
metric_min = np.array(normalizer['min'], dtype=np.float32)
metric_range = np.array(normalizer['range'], dtype=np.float32)
hz_log_indices = normalizer['hz_log_indices']

def normalize_for_model(metrics_81d):
    m = metrics_81d.copy()
    for idx in hz_log_indices:
        m[idx] = np.log1p(m[idx])
    return (m - metric_min) / metric_range

# ── Load model (same architecture as Step 3b) ─────────────────────────────────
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
        self.head = nn.Linear(HIDDEN_DIM, 4)  # 2×(freq,gain)

    def forward(self, x):
        return self.head(self.net(x))

model = TwoBellPredictor().to(device)
state = torch.load(PRETRAINED_MODEL_PATH, map_location='cpu')
model.load_state_dict(state)
model.eval()
print(f"Loaded model from {PRETRAINED_MODEL_PATH}")

# ── Generate held-out degradations ───────────────────────────────────────────
N_PER_CLIP = 50  # held-out, not in training set (different RNG draws)
np.random.seed(1337)

all_clean_metrics = np.array([extract_metrics_81d(c) for c in clean_clips])

repaired_metrics = []
degraded_metrics = []
clean_metrics_rep = []

print(f"\nGenerating {N_PER_CLIP} held-out degradations per clip...")
for i, clip in enumerate(clean_clips):
    clip_name = clip_names[i]
    clean_m = all_clean_metrics[i]
    for _ in range(N_PER_CLIP):
        degraded, true_freqs, true_gains = degrade_with_eqs(clip, clip_name)
        deg_m = extract_metrics_81d(degraded)

        # Predict
        x = torch.tensor(normalize_for_model(deg_m), dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(x).cpu().numpy()[0]
        pred_freqs = [denormalize_freq(pred[s * 2 + 0]) for s in range(MAX_BELLS)]
        pred_gains = [denormalize_gain_db(pred[s * 2 + 1]) for s in range(MAX_BELLS)]
        # Model outputs sorted low→high; keep as-is for inverse

        # Repair
        repaired = repair_with_inverse_eq(degraded, pred_freqs, pred_gains)
        rep_m = extract_metrics_81d(repaired)

        degraded_metrics.append(deg_m)
        repaired_metrics.append(rep_m)
        clean_metrics_rep.append(clean_m)

degraded_metrics = np.array(degraded_metrics)
repaired_metrics = np.array(repaired_metrics)
clean_metrics_rep = np.array(clean_metrics_rep)

# ── Score: per-dim MAE and improvement ────────────────────────────────────────
deg_err = np.abs(degraded_metrics - clean_metrics_rep)
rep_err = np.abs(repaired_metrics - clean_metrics_rep)

# Overall
deg_mae = deg_err.mean()
rep_mae = rep_err.mean()
improvement = (deg_mae - rep_mae) / (deg_mae + 1e-8) * 100

# Per-tier (for the tightened 81D bar, as % of observed range)
clean_range = clean_metrics_rep.max(axis=0) - clean_metrics_rep.min(axis=0) + 1e-8
deg_mae_pct = (deg_err / clean_range).mean(axis=0) * 100
rep_mae_pct = (rep_err / clean_range).mean(axis=0) * 100

tier0_dims = list(range(67))
tier1_dims = list(range(67, 80))

print(f"\n{'='*64}")
print(f"CLOSED-LOOP REPAIR — Held-out {len(degraded_metrics)} samples "
      f"({N_PER_CLIP}/clip × {len(clean_clips)} clips)")
print(f"{'='*64}")
print(f"Overall MAE:  degraded {deg_mae:.4f}  →  repaired {rep_mae:.4f}  "
      f"({improvement:+.1f}% closer)")
print(f"Overall % of range: degraded {deg_mae_pct.mean():.3f}%  →  "
      f"repaired {rep_mae_pct.mean():.3f}%")
print(f"\nTier 0 (67D) % of range: degraded {deg_mae_pct[tier0_dims].mean():.3f}%  →  "
      f"repaired {rep_mae_pct[tier0_dims].mean():.3f}%")
print(f"Tier 1 (13D) % of range: degraded {deg_mae_pct[tier1_dims].mean():.3f}%  →  "
      f"repaired {rep_mae_pct[tier1_dims].mean():.3f}%")
print(f"RMS % of range: degraded {deg_mae_pct[80]:.3f}%  →  repaired {rep_mae_pct[80]:.3f}%")

# Per-sample improvement histogram (quick)
per_sample_deg = deg_err.mean(axis=1)
per_sample_rep = rep_err.mean(axis=1)
per_sample_imp = (per_sample_deg - per_sample_rep) / (per_sample_deg + 1e-8) * 100
print(f"\nPer-sample improvement: mean {per_sample_imp.mean():+.1f}%, "
      f"median {np.median(per_sample_imp):+.1f}%, "
      f"worst {per_sample_imp.min():+.1f}%, best {per_sample_imp.max():+.1f}%")
print(f"Samples improved: {(per_sample_imp > 0).mean()*100:.1f}%  "
      f"(≥70% closer: {(per_sample_imp >= 70).mean()*100:.1f}%)")

print(f"\nSample repairs (first 3):")
for j in range(3):
    idx = j * N_PER_CLIP  # first sample of clip j
    print(f"  clip {clip_names[j]}: degraded MAE {per_sample_deg[idx]:.4f}  →  "
          f"repaired {per_sample_rep[idx]:.4f}  ({per_sample_imp[idx]:+.1f}%)")

# ── Pass/fail (Phase A bar: ≥70% smaller distance) ───────────────────────────
pass_overall = improvement >= 70
pass_per_sample = (per_sample_imp >= 70).mean() >= 0.70  # 70% of samples hit 70%

print(f"\n{'='*64}")
if pass_overall and pass_per_sample:
    print(f"PASSED — closed-loop repair works")
    print(f"  Overall {improvement:.1f}% closer (bar 70%)")
    print(f"  {(per_sample_imp >= 70).mean()*100:.1f}% of samples ≥70% closer (bar 70%)")
else:
    print(f"FAILED — closed-loop repair not yet sufficient")
    print(f"  Overall {improvement:.1f}% (bar 70%)")
    print(f"  {(per_sample_imp >= 70).mean()*100:.1f}% of samples ≥70% closer (bar 70%)")
print(f"{'='*64}")
