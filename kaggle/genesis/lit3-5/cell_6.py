# ══════════════════════════════════════════════════════════════════════════════
# LIT3-5 — CELL 6 — VERDICT
# ══════════════════════════════════════════════════════════════════════════════
# Honest read-out. This stage is a construction change, so we report whether
# the model reads a chain across DIFFERENT sources, and specifically whether
# it says "nothing is going on" on no-IR pairs instead of hallucinating a
# chain. No fixed PASS/FAIL gate is asserted (none was pre-agreed); numbers
# are printed. NOT claiming packer-compatible output (train uses ALL IRs incl.
# reserved + no-IR rows, ALL DAPS clips; see cell_4 note).
import json
import numpy as np

_names = ["tone100","tone250","tone630","tone1600","tone4000","tone9000",
          "echo0.5","echo1","echo2","echo4","echo8","echo16","echo32","echo64",
          "predelay","drive","mix","tail_lvl","tail_t60"]

_pred = _hp; _true = _Yhe_np
_err = np.abs(_pred - _true)
_noir = np.array([k.split('|')[-1] == NO_IR_NAME for k in HELD_KEYS])
_ir   = ~_noir

print(f"\n{'='*68}\nLIT3-5 VERDICT — STAGE {STAGE}\n{'='*68}")
print(f"held MAE {held_mae:.4f}  vs constant {const_he:.4f}  "
      f"({const_he/max(held_mae,1e-9):.1f}x)")
print(f"  held IR-pairs    MAE {_err[_ir].mean():.4f}  (n={int(_ir.sum())})")
print(f"  held no-IR pairs MAE {_err[_noir].mean():.4f}  (n={int(_noir.sum())})")

# no-IR sanity: truth == NEUTRAL; how close is prediction to "no change"?
if _noir.any():
    _pn = _pred[_noir]
    _noir_neutral_err = np.abs(_pn - NEUTRAL).mean()
    _noir_noop = float((np.abs(_pn - NEUTRAL).mean(axis=1) < 0.10).mean())
    print(f"  no-IR sanity: pred→NEUTRAL err {_noir_neutral_err:.4f}; "
          f"{_noir_noop*100:.0f}% of no-IR pairs predicted ~no-op")

print(f"\nper-knob held MAE:")
print(f"  {'knob':12s} {'MAE':>7s} {'truth_std':>10s}")
_per_knob = {}
for i, n in enumerate(_names):
    m = float(_err[:, i].mean()); s = float(_true[:, i].std())
    _per_knob[n] = {"mae": m, "target_std": s}
    print(f"  {n:12s} {m:7.4f} {s:10.4f}")

verdict = {
    "stage": STAGE, "name": "lit3-5",
    "construction": "different-sourced audios; IR on reference only; "
                    "ALL IRs + no-IR; ALL DAPS clips trained",
    "next_stage": "IR on both reference and input audio",
    "held_mae": float(held_mae), "const_mae": float(const_he),
    "held_ir_mae": float(_err[_ir].mean()) if _ir.any() else None,
    "held_noir_mae": float(_err[_noir].mean()) if _noir.any() else None,
    "noir_pred_to_neutral_err": float(_noir_neutral_err) if _noir.any() else None,
    "noir_pred_noop_rate": float(_noir_noop) if _noir.any() else None,
    "per_knob": _per_knob,
    "note": "no pre-agreed gate; not packer-verified; held=LJSpeech only, "
            "strictly disjoint, never reused; ALL IRs + no-IR trained (no "
            "unseen-IR guarantee); different-sourced; slightly stricter "
            "weighted knob-MSE; not spectral/IR-waveform loss",
}
VERDICT_PATH.write_text(json.dumps(verdict, indent=1))
print(f"\nverdict → {VERDICT_PATH}")
print("artifacts: best_model.pt, keep_frozen.json, scaler.npz, eye_cache.npz, "
      "ir_manifest.json, cumulative_metrics.json, verdict_xref.json")
print("NEXT STAGE (recorded, not built): IRs on BOTH reference and input audio.")
