# ══════════════════════════════════════════════════════════════════════════════
# CELL 7 — VERDICT (the three gates from docs/lit2_cross.md, then artifacts)
# ══════════════════════════════════════════════════════════════════════════════
# Gate order is deliberate: mapping first (does the knob question move at
# all?), shape second (does the moved knob buy anything in audio space?), the
# forgetting watch last. A model can pass mapping and fail shape — knobs right
# on average, chain still not heard — and that reading only exists because
# both are reported separately instead of averaged into one number.
#
# Shape gate method: level-neutral log-spectral distance (STFT 2048/1024,
# magnitude in dB, each signal RMS-scaled to 0.1 first so loudness is not
# charged to the chain). Same ruler as core/bake_orchestrator.shape_lsd_db.
import json
import numpy as np
import torch

with torch.no_grad():
    _tr_pred = model(_Xn.to(device)).cpu().numpy()
    _he_pred = model(_Hn.to(device)).cpu().numpy()
_Ytr_np = np.asarray(_Ytr)
_Yhe_np = np.asarray(_Yhe)

print(f"\n{'='*68}\nLIT2-CROSS VERDICT — STAGE {STAGE}\n{'='*68}")


def mae(pred, true):
    return float(np.abs(np.asarray(pred) - np.asarray(true)).mean())


def align_dev(ir_true, ir_pred):
    Lt, Lp = len(ir_true), len(ir_pred)
    lag = int(np.argmax(np.correlate(ir_true, ir_pred, mode='full'))) - (Lp - 1)
    al = ir_pred[-lag:-lag + Lt] if lag <= 0 else np.concatenate(
        [np.zeros(lag), ir_pred])[:Lt]
    al = np.pad(al, (0, max(0, Lt - len(al))))[:Lt]
    return float(np.abs(al - ir_true).max())


# ── (1) MAPPING GATE — knob space, per pair kind ─────────────────────────────
mae_tr = mae(_tr_pred[Ktr], _Ytr_np[Ktr])
mae_he = mae(_he_pred[Khe], _Yhe_np[Khe])
have_x = (~Khe).any()
mae_x_he = mae(_he_pred[~Khe], _Yhe_np[~Khe]) if have_x else float('nan')

# baselines on the held CROSS pairs: identity IR, and the train-label constant
_x_true = _Yhe_np[~Khe] if have_x else None
_id_mae = (float(np.abs(IDENTITY[None, :] - _x_true).mean())
           if have_x else float('nan'))
print(f"\n(1) KNOB MAE  train same {mae_tr:.4f} / held same {mae_he:.4f} "
      f"(constant {const_he:.4f})")
if have_x:
    print(f"    held CROSS {mae_x_he:.4f} (constant {const_x_he:.4f}, "
          f"identity {_id_mae:.4f}) — {const_x_he / max(mae_x_he, 1e-12):.1f}x "
          f"the constant")
    _pass_map = mae_x_he < _id_mae and mae_x_he < const_x_he
else:
    _pass_map = None
    print("    held CROSS n/a — stage 1 has no cross pairs")

# per-knob breakdown on held cross pairs (tail dims included)
if have_x:
    _per = np.abs(_he_pred[~Khe] - _x_true).mean(axis=0)
    _std = _x_true.std(axis=0)
    print(f"\n    PER-KNOB HELD-CROSS MAE:")
    for _i, _nm in enumerate(
            [f'tone{i}' for i in range(6)] + [f'echo{i}' for i in range(8)] +
            ['predelay', 'drive', 'mix', 'tail_lvl', 'tail_t60']):
        print(f"    {_nm:9s} err {_per[_i]:.4f}   target std {_std[_i]:.4f}")

    print(f"\n    PER-IR HELD-CROSS MAE (n = pairs carrying that IR):")
    for _n in HELD_EVAL_IRS:
        _idx = [i for i in range(len(Nhe))
                if not Khe[i] and Nhe[i] == _n]
        if not _idx:
            continue
        _tag = "unseen" if _n in HELD_IR_ORDER else "seen  "
        print(f"    {_tag} {_n:10s} {mae(_he_pred[_idx], _Yhe_np[_idx]):.4f}  "
              f"(n={len(_idx)})")

# ── (2) SHAPE GATE — level-neutral LSD on sampled held CROSS pairs ───────────


def ltas_lsd_db(a, b, sr=SR, nfft=2048, hop=1024):
    """Level-neutral log-spectral distance in dB.

    Both signals are RMS-scaled to 0.1 first: loudness differences must not
    score as shape differences (the doc's rule). Frames with RMS < -60 dBFS
    on either side are skipped so silence does not win the average.
    """
    import scipy.signal as _sg

    def _frames(x):
        f, _t, Z = _sg.stft(np.asarray(x, dtype=np.float64), fs=sr,
                            nperseg=nfft, noverlap=nfft - hop, window='hann',
                            padded=False, boundary=None)
        return np.abs(Z) + 1e-12

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a * (0.1 / max(float(np.sqrt(np.mean(a ** 2))), 1e-12))
    b = b * (0.1 / max(float(np.sqrt(np.mean(b ** 2))), 1e-12))
    Fa, Fb = _frames(a), _frames(b)
    n = min(Fa.shape[1], Fb.shape[1])
    Fa, Fb = Fa[:, :n], Fb[:, :n]
    ra = np.sqrt(np.mean(Fa ** 2, axis=0))
    rb = np.sqrt(np.mean(Fb ** 2, axis=0))
    live = (ra > 1e-3) & (rb > 1e-3)          # -60 dBFS relative to 0.1
    if not live.any():
        return float('nan')
    La = 20 * np.log10(Fa[:, live])
    Lb = 20 * np.log10(Fb[:, live])
    return float(np.sqrt(np.mean((La - Lb) ** 2)))


if have_x:
    _rng = np.random.RandomState(CROSS_SPLIT_SEED + 7)
    _x_idx = [i for i in range(len(Nhe)) if not Khe[i]]
    _sel = sorted(_rng.choice(len(_x_idx), size=min(SHAPE_EVAL_N, len(_x_idx)),
                              replace=False))
    no_ir, gt_floor, pred_gap = [], [], []
    for _s in _sel:
        _i = _x_idx[_s]
        # recover (dry, aim, ir) triple — the held arrays are built in the same
        # order as HELD_TRIPLES + CROSS_HELD_TRIPLES
        _tri = (HELD_TRIPLES + CROSS_HELD_TRIPLES)[_i]
        _di, _ai, _n = _tri
        _a, _b = CLIPS[_di][1], CLIPS[_ai][1]
        _w_gt = ALL_WAVES[_n]
        _w_pred = synthesize(_he_pred[_i].astype(np.float32))
        no_ir.append(ltas_lsd_db(_a, _b))
        gt_floor.append(ltas_lsd_db(convolve_clip(_a, _w_gt), _b))
        pred_gap.append(ltas_lsd_db(convolve_clip(_a, _w_pred), _b))
    no_ir, gt_floor, pred_gap = map(np.array, (no_ir, gt_floor, pred_gap))
    assert np.all(np.isfinite(no_ir)) and np.all(np.isfinite(gt_floor)) \
        and np.all(np.isfinite(pred_gap)), (
        "shape gate hit a silent/NaN pair — inspect the sampled triples before "
        "trusting the mean")
    _d = gt_floor - pred_gap     # >0: model beat same-chain-different-voice
    _d2 = no_ir - pred_gap       # >0: model beat doing nothing
    print(f"\n(2) SHAPE GATE — {len(_sel)} held CROSS pairs, level-neutral LSD")
    print(f"    no-IR (dry vs aim)            {no_ir.mean():7.2f} dB")
    print(f"    GT floor (conv(dry,gt) vs aim) {gt_floor.mean():7.2f} dB")
    print(f"    model (conv(dry,pred) vs aim)  {pred_gap.mean():7.2f} dB")
    print(f"    model minus floor {(_d.mean()):+6.2f} dB   "
          f"(doc gate: <= +2.0)   beats no-IR by {_d2.mean():+.2f} dB")
    _pass_shape = bool((pred_gap.mean() < no_ir.mean())
                       and (_d.mean() <= 2.0))
else:
    _pass_shape = None
    print("\n(2) SHAPE GATE n/a — stage 1")

# ── (3) FORGETTING WATCH — s4 model rescored fresh on the same held pairs ────
# The s4 Kaggle folder may not carry scaler.npz (the pack script rebuilds it
# from the cache instead of shipping it). Rebuild the identical thing here:
# same-clip train rows only (4-field keys), same keep list, min/max over the
# full cumulative train set. Cross rows must NOT enter this scaler — they did
# not exist when s4 trained.
_s4_model = torch.load(str(STAGE_IN / 'best_model.pt'), map_location='cpu',
                       weights_only=True)
_s4 = GenesisCross(Xn.shape[1]).to(device)
_s4.load_state_dict(_s4_model)
_sp = STAGE_IN / 'scaler.npz'
if _sp.exists():
    _s4_scaler = np.load(str(_sp))
    _s4_min, _s4_rng = _s4_scaler['x_min'], _s4_scaler['x_rng']
else:
    _anchor_keys = [k for k in CACHE
                    if len(k.split('|')) == 4
                    and k.split('|')[0] in TRAIN_VOICES
                    and k.split('|')[-1] in IR_ORDER]
    assert _anchor_keys, "no same-clip train rows in the cache — cannot rebuild s4's scaler"
    _A = np.stack([kept_vector(CACHE[k]) for k in _anchor_keys])
    _s4_min = _A.min(axis=0)
    _s4_rng = _A.max(axis=0) - _s4_min
    _s4_rng[_s4_rng < 1e-9] = 1.0
    print(f"(s4 scaler rebuilt from {len(_anchor_keys)} anchor rows — stage "
          f"folder has no scaler.npz)")
with torch.no_grad():
    _s4_pred = _s4(((_Hn[_Hsame] - torch.tensor(_s4_min)) /
                    torch.tensor(_s4_rng)).to(device)).cpu().numpy()
_s4_same_mae = mae(_s4_pred, _Yhe_np[Khe])
print(f"\n(3) FORGETTING WATCH  held same-clip MAE: new model {mae_he:.4f} vs "
      f"s4 model rescored {_s4_same_mae:.4f} "
      f"(Δ {mae_he - _s4_same_mae:+.4f}; alarm if > +0.0300)")
_pass_drift = (mae_he - _s4_same_mae) <= 0.030

# ── resynthesis fidelity on held cross pairs (labels exact, dev ~0 reachable) ─
if have_x:
    _devs = np.array([
        align_dev(synthesize(IR_KNOBS[Nhe[i]]),
                  synthesize(_he_pred[i].astype(np.float32)))
        for i in range(len(Nhe)) if not Khe[i]])
    print(f"\n(4) RESYNTHESIS held cross max-dev: mean {_devs.mean():.2e} / "
          f"median {np.median(_devs):.2e} / worst {_devs.max():.2e} "
          f"(a WRONG IR scores ~1.0)")

# ── verdict bins ─────────────────────────────────────────────────────────────
_gates = {"mapping": _pass_map, "shape": _pass_shape, "drift": _pass_drift}
print(f"\n{'='*68}\nVERDICT BINS\n{'='*68}")
for _g, _v in _gates.items():
    print(f"  {_g:8s} {'PASS' if _v else ('n/a' if _v is None else 'FAIL')}")
if all(v for v in _gates.values() if v is not None) and _pass_map is not None:
    print("\n  OVERALL PASS — cross-clip mapping beats both baselines, the IR "
          "moves audio the right way, anchors held.")
    print("  Next: pack via scripts/pack_genesis_scaler.py → lit2-cross/ and "
          "re-run the four local bake probes.")
elif _pass_map is None:
    print("\n  STAGE 1 is a checkpoint, not a verdict: run STAGE 2 for the "
          "cross reading.")
else:
    print("\n  NOT PROVEN — see the failing gate above. Do not pack this "
          "stage as a prod model; record the finding in docs/lit2_cross.md.")

with open(CHECKPOINT_DIR / 'verdict_cross.json', 'w') as f:
    json.dump({"stage": STAGE, "gates": {k: None if v is None else bool(v)
                                         for k, v in _gates.items()},
               "held_same_mae": mae_he, "held_cross_mae": None if not have_x
               else mae_x_he, "const_cross_mae": None if not have_x
               else const_x_he, "identity_cross_mae": None if not have_x
               else _id_mae,
               "s4_same_mae_rescored": _s4_same_mae,
               "shape": None if not have_x else
               {"no_ir": float(no_ir.mean()), "gt_floor": float(gt_floor.mean()),
                "pred_gap": float(pred_gap.mean()), "n": len(_sel)}}, f,
              indent=1)
print(f"\nverdict → {CHECKPOINT_DIR / 'verdict_cross.json'}")
