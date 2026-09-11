# ══════════════════════════════════════════════════════════════════════════════
# LTAS 512 — GRID31-3SPIKE-STAGED: Cell 8 — FIR Loop Diagnostics + render lab (read-only)
# ══════════════════════════════════════════════════════════════════════════════
# Run AFTER cell_6 (reuses its namespace: model, _fir_correction_taps,
# _norm_metrics, _va, DATA_DIR, GRID_FREQS, ...). Trains nothing, saves
# nothing — it interrogates the loop that gated cell_6, because the staged
# run showed good predictions (0.27 dB) with a bad loop (54%).
#
# Four tests, each aimed at one suspect:
#  T1 TRUE-LABEL CEILING — repair with the true grid labels. Removes the net
#     entirely: whatever shortfall remains is render + metric, not prediction.
#     Plus true→model pass 2 (perfect start, model finishes): does pass 2 hurt
#     even from perfection? Direct test of the ghost-hunting hypothesis.
#  T2 DEAF-BUD AUDIT — per-dim movement under true-label repair. Dims EQ
#     cannot move cap the loop below 100% forever; this names them and prices
#     the ceiling.
#  T3 RESIDUAL HISTOGRAM — how big is what pass 2 tries to fix? Anything the
#     model "corrects" below its 2 dB training floor is a guess, not a read.
#  T4 CLIPPING AUDIT — big boosts slam repaired peaks into ±1.0, spraying
#     harmonics the metric counts as fresh damage. Prices that tax.
import torch

print("Cell 8 — FIR loop diagnostics (no training, no saving)")
# Same fallback as cell_7: diagnose the frontier checkpoint, whatever it is.
_cands8 = list(CHECKPOINT_DIR.glob('best_*.pt'))
_final8 = CHECKPOINT_DIR / 'best_model.pt'
if _final8.exists():
    _diag_ckpt = _final8
elif _cands8:
    _diag_ckpt = max(_cands8, key=lambda p: p.stat().st_mtime)
    print(f"  NOTE: no best_model.pt (chain stopped early) — diagnostics on {_diag_ckpt.name}")
else:
    raise FileNotFoundError(f"no checkpoints in {CHECKPOINT_DIR}")
print(f"Diagnostics checkpoint: {_diag_ckpt.name}")
model.load_state_dict(torch.load(str(_diag_ckpt), map_location='cpu'))
model.to(device)
model.eval()

# Same stratified 200 as cell_6 (same seed, same scheme → identical samples).
_rng8 = np.random.RandomState(RNG_SEED)
_sizes8 = [CLOSELOOP_N // 3 + (1 if k < CLOSELOOP_N % 3 else 0) for k in range(3)]
_sel8, _sel8_stage = [], []
for k in [1, 2, 3]:
    _cand8 = [int(i) for i in _va[k] if _Cp[i] >= 0]
    _pick = _rng8.choice(_cand8, size=min(_sizes8[k - 1], len(_cand8)), replace=False)
    _sel8.extend(_pick)
    _sel8_stage.extend([k] * len(_pick))
_sel8 = np.array(_sel8)
_sel8_stage = np.array(_sel8_stage)
print(f"  {len(_sel8)} stratified samples (S1 {(_sel8_stage == 1).sum()} / "
      f"S2 {(_sel8_stage == 2).sum()} / S3 {(_sel8_stage == 3).sum()})")

# 529D dim names (metrics.md: Extraction Order & Vector Layout).
_DIM_NAMES = (["LTAS"] * 512 + ["LUFS", "Crest", "ZCR", "Centroid", "Bandwidth",
              "Flatness", "Flux", "Rolloff", "Skewness", "Kurtosis", "Slope"] +
              ["RatioSub", "RatioLowMid", "RatioMid", "RatioPresence", "RatioAir"] + ["RMS"])
_LTAS_F = 100.0 * (120.0 ** (np.arange(512) / 511.0))  # Hz of LTAS dim i

def _closer(rep_audio, m_clean, deg_mae):
    return 100.0 * (1.0 - np.abs(_norm_metrics(rep_audio) - m_clean).mean() / (deg_mae + 1e-12))

def _fir_repair(audio, grid_db_correction):
    taps = _fir_correction_taps(np.asarray(grid_db_correction, dtype=np.float64))
    full = fftconvolve(audio, taps, mode='full')
    return np.clip(full[_FIR_DELAY:_FIR_DELAY + len(audio)], -1.0, 1.0)

def _model_pred(audio):
    with torch.no_grad():
        return model(torch.tensor(_norm_metrics(audio), dtype=torch.float32)
                     .unsqueeze(0).to(device)).cpu().numpy()[0]

def _pred_db(audio):
    return denormalize_grid_db(_model_pred(audio))

# Per-sample store for the four tests.
R = {"true_p1": [], "truemod_p2": [], "mod_p1": [], "mod_p2": [],
     "p2_delta": [], "p2_absbands": [], "clip_deg": [], "clip_mod1": [],
     "clip_true1": [], "deg_abs": [], "true1_abs": []}
for _k, _idx in enumerate(_sel8):
    _ci = int(_Cp[_idx])
    _clip = clean_clips[_ci]
    _bands = [{"freq_hz": float(f), "gain_db": float(g), "q": EQ_FIXED_Q,
               "filter_type": "peak"} for f, g in zip(_Fp[_idx], _Gp[_idx])]
    _deg, _ = eq_plugin.process(_clip, sr=SR, bands=_bands)
    _deg = np.clip(_deg, -1.0, 1.0)
    _m_clean = _norm_metrics(_clip)
    _deg_mae = np.abs(_norm_metrics(_deg) - _m_clean).mean()
    _true = denormalize_grid_db(Y[_idx])  # TRUE labels, not predictions

    _rep_true1 = _fir_repair(_deg, -_true)
    _rep_mod1 = _fir_repair(_deg, -_pred_db(_deg))
    _rep_mod2 = _fir_repair(_rep_mod1, -_pred_db(_rep_mod1))
    _rep_tm2 = _fir_repair(_rep_true1, -_pred_db(_rep_true1))  # perfect start, model finishes

    R["true_p1"].append(_closer(_rep_true1, _m_clean, _deg_mae))
    R["mod_p1"].append(_closer(_rep_mod1, _m_clean, _deg_mae))
    R["mod_p2"].append(_closer(_rep_mod2, _m_clean, _deg_mae))
    R["truemod_p2"].append(_closer(_rep_tm2, _m_clean, _deg_mae))
    R["p2_delta"].append(R["mod_p2"][-1] - R["mod_p1"][-1])
    R["p2_absbands"].append(np.abs(denormalize_grid_db(_model_pred(_rep_mod1))))
    for _a, _kk in ((_deg, "clip_deg"), (_rep_mod1, "clip_mod1"), (_rep_true1, "clip_true1")):
        R[_kk].append(float(np.abs(_a).max()))
    R["deg_abs"].append(np.abs(_norm_metrics(_deg) - _m_clean))
    R["true1_abs"].append(np.abs(_norm_metrics(_rep_true1) - _m_clean))
    if (_k + 1) % 50 == 0:
        print(f"  ...{_k + 1}/{len(_sel8)}")
for _kk in R:
    R[_kk] = np.array(R[_kk])

print(f"\n{'='*64}\nT1 — TRUE-LABEL CEILING (net removed from the repair)\n{'='*64}")
print(f"  true-label pass 1:      {R['true_p1'].mean():6.2f}%  (render + metric ceiling)")
print(f"  true→model pass 2:      {R['truemod_p2'].mean():6.2f}%  "
      f"(delta {R['truemod_p2'].mean() - R['true_p1'].mean():+.2f} pts from perfect start)")
print(f"  model pass 1 (recheck): {R['mod_p1'].mean():6.2f}%  (must match cell_6)")
print(f"  model pass 2 (recheck): {R['mod_p2'].mean():6.2f}%")
print(f"  Shortfall split: {100 - R['true_p1'].mean():.1f} pts render/metric, "
      f"{R['true_p1'].mean() - R['mod_p1'].mean():.1f} pts prediction, "
      f"{R['mod_p1'].mean() - R['mod_p2'].mean():.1f} pts pass-2 damage")

print(f"\n{'='*64}\nT2 — DEAF-BUD AUDIT (movement under TRUE-label repair)\n{'='*64}")
_deg_stack = np.stack(R["deg_abs"])      # (200, 529) |deg - clean| per dim
_t1_stack = np.stack(R["true1_abs"])     # (200, 529) |true-repaired - clean|
_move = 1.0 - _t1_stack.mean(axis=0) / (_deg_stack.mean(axis=0) + 1e-12)
# Share of GRAND total (sums to 100% across the 529 dims — an earlier version
# divided by the global mean, which averages 100% per dim instead).
_share = _deg_stack.mean(axis=0) / _deg_stack.mean(axis=0).sum()
print("  Non-LTAS dims (movement | share of deg distance):")
for i in range(512, 529):
    print(f"    {_DIM_NAMES[i]:>13}: moved {_move[i]*100:5.1f}%  share {_share[i]*100:5.2f}%")
_deaf = _move < 0.10
print(f"  Dims moving <10%: {_deaf.sum()}/529, holding {_share[_deaf].sum()*100:.1f}% "
      f"of deg distance → loop can never pass "
      f"{100 - _share[_deaf].sum()*100:.1f}% even with perfect predictions")
_worst_ltas = np.argsort(_move[:512])[:5]
print("  Worst LTAS dims: " + "  ".join(
    f"{_LTAS_F[i]:.0f}Hz moved {_move[i]*100:.1f}%" for i in _worst_ltas))
print(f"  LUFS/RMS slot correlation: "
      f"{np.corrcoef(_deg_stack[:, 512], _deg_stack[:, 528])[0, 1]:.4f} "
      f"(1.0000 across 200 samples = same data twice, check the extractor)")

print(f"\n{'='*64}\nT3 — RESIDUAL HISTOGRAM (what pass 2 tries to fix)\n{'='*64}")
_p2b = np.concatenate(R["p2_absbands"])  # all bands, all samples, dB
print(f"  Mean |pass-2 correction|: {np.median(_p2b):.2f} dB median, {np.mean(_p2b):.2f} dB mean")
for _thr in (0.5, 1.0, 2.0):
    print(f"  Bands with |p2| < {_thr} dB: {(_p2b < _thr).mean()*100:5.1f}%")
_helped = np.array(R["p2_delta"]) > 0
print(f"  Pass 2 helped {(_helped).mean()*100:.1f}% of samples "
      f"({(~_helped).mean()*100:.1f}% hurt)")
print(f"  Mean |p2| where helped: {_p2b.reshape(len(_sel8), -1)[_helped].mean():.2f} dB  "
      f"vs where hurt: {_p2b.reshape(len(_sel8), -1)[~_helped].mean():.2f} dB")

print(f"\n{'='*64}\nT4 — CLIPPING AUDIT (peaks ≥0.999)\n{'='*64}")
for _kk, _tag in (("clip_deg", "degraded"), ("clip_true1", "true-p1 repaired"),
                  ("clip_mod1", "model-p1 repaired")):
    print(f"  {_tag}: {(R[_kk] >= 0.999).mean()*100:5.1f}% clip")
_mc = R["clip_mod1"] >= 0.999
if _mc.sum() and (~_mc).sum():
    print(f"  Model-p1 loop when clipping: {R['mod_p1'][_mc].mean():.1f}%  "
          f"vs clean: {R['mod_p1'][~_mc].mean():.1f}%")

print(f"\n{'='*64}\nT5 — RENDER LAB (true labels: taps × edge mode)\n{'='*64}")
print("  Attacks the 67.5 ceiling and the edge damage directly. TRUE labels")
print("  throughout (net removed): every point here is render quality. The")
print("  locked gate render (4095 + clamp) must reproduce ~67.5 (sanity).")
print("  The locked method changes ONLY if a challenger wins cleanly.")
# NOTE: separate helper — the locked _fir_repair above (T1–T4) is untouched.
_FIR_LAB_F = np.logspace(np.log10(20.0), np.log10(24000.0), 512)
_FIR_LAB_LOGF = np.log2(GRID_FREQS)

def _fir_lab_taps(inv_db, taps, edge):
    pchip = PchipInterpolator(_FIR_LAB_LOGF, np.asarray(inv_db), extrapolate=True)
    curve = pchip(np.log2(_FIR_LAB_F))
    _lo_m = _FIR_LAB_F < GRID_FREQS[0]
    _hi_m = _FIR_LAB_F > GRID_FREQS[-1]
    if edge == 'clamp':
        curve[_lo_m] = inv_db[0]
        curve[_hi_m] = inv_db[-1]
    elif edge == 'extrapolate':  # pure slope continued, safety-capped (steep
        # end slopes run wild — ±30 dB keeps firwin2 honest).
        curve = np.clip(curve, -30.0, 30.0)
    elif edge == 'taper':  # clamp, then linear-in-logf decay to 0 dB at the
        # measurement extremes (20 Hz / 24 kHz). Skirts decay outward; flat
        # shelf overstates them, zero understates — taper splits it.
        _t_lo = ((np.log2(_FIR_LAB_F) - np.log2(20.0))
                 / (np.log2(GRID_FREQS[0]) - np.log2(20.0)))
        _t_hi = ((np.log2(24000.0) - np.log2(_FIR_LAB_F))
                 / (np.log2(24000.0) - np.log2(GRID_FREQS[-1])))
        curve[_lo_m] = inv_db[0] * _t_lo[_lo_m]
        curve[_hi_m] = inv_db[-1] * _t_hi[_hi_m]
    elif edge == 'damped':  # slope continued at 25% strength, ±30 capped.
        curve[_lo_m] = inv_db[0] + (curve[_lo_m] - inv_db[0]) * 0.25
        curve[_hi_m] = inv_db[-1] + (curve[_hi_m] - inv_db[-1]) * 0.25
        curve = np.clip(curve, -30.0, 30.0)
    else:
        raise ValueError(f"unknown edge mode {edge!r}")
    amp = 10.0 ** (curve / 20.0)
    f = np.concatenate([[0.0], _FIR_LAB_F])
    f[0], f[-1] = 0.0, SR / 2
    a = np.concatenate([[amp[0]], amp])
    return firwin2(taps, f, a, fs=SR)

_rng_lab = np.random.RandomState(RNG_SEED + 7)  # own stream: T1–T4 picks untouched
_lab_sel, _lab_stage = [], []
for k in [1, 2, 3]:
    _cand_lab = [int(i) for i in _va[k] if _Cp[i] >= 0]
    _pick_lab = _rng_lab.choice(_cand_lab, size=min(FIR_LAB_N_PER_STAGE, len(_cand_lab)),
                                replace=False)
    _lab_sel.extend(_pick_lab)
    _lab_stage.extend([k] * len(_pick_lab))
_lab_stage = np.array(_lab_stage)
print(f"  {len(_lab_sel)} true-label samples "
      f"(S1 {(_lab_stage == 1).sum()} / S2 {(_lab_stage == 2).sum()} / "
      f"S3 {(_lab_stage == 3).sum()})")
_lab_res = {}
for _taps in FIR_LAB_TAPS:
    for _edge in FIR_LAB_EDGES:
        _delay = (_taps - 1) // 2
        _scores, _edge_move = [], []
        for _n, _idx in enumerate(_lab_sel):
            _ci = int(_Cp[_idx])
            _clip = clean_clips[_ci]
            _bands = [{"freq_hz": float(f), "gain_db": float(g), "q": EQ_FIXED_Q,
                       "filter_type": "peak"} for f, g in zip(_Fp[_idx], _Gp[_idx])]
            _deg, _ = eq_plugin.process(_clip, sr=SR, bands=_bands)
            _deg = np.clip(_deg, -1.0, 1.0)
            _m_clean = _norm_metrics(_clip)
            _deg_mae = np.abs(_norm_metrics(_deg) - _m_clean).mean()
            _true = denormalize_grid_db(Y[_idx])
            _full = fftconvolve(_deg, _fir_lab_taps(-_true, _taps, _edge), mode='full')
            _rep = np.clip(_full[_delay:_delay + len(_deg)], -1.0, 1.0)
            _scores.append(_closer(_rep, _m_clean, _deg_mae))
            _m_rep = _norm_metrics(_rep)
            # edge-band damage: LTAS dims at/below 108 Hz and at/above 11.7 kHz
            _elo = [i for i in range(512) if _LTAS_F[i] <= 108.0]
            _ehi = [i for i in range(512) if _LTAS_F[i] >= 11700.0]
            _m_deg = _norm_metrics(_deg)
            for _ei in _elo + _ehi:
                _d0 = abs(_m_deg[_ei] - _m_clean[_ei])
                _edge_move.append(1.0 - abs(_m_rep[_ei] - _m_clean[_ei]) / (_d0 + 1e-12))
            if (_n + 1) % 24 == 0:
                print(f"    taps={_taps} edge={_edge}: ...{_n + 1}/{len(_lab_sel)}")
        _lab_res[(_taps, _edge)] = (float(np.mean(_scores)), float(np.mean(_edge_move)))
for (_taps, _edge), (_sc, _em) in sorted(_lab_res.items()):
    _tag = "  <-- LOCKED (must read ~67.5)" if (_taps, _edge) == (4095, 'clamp') else ""
    print(f"  taps={_taps:>4} edge={_edge:<12}: loop {_sc:6.2f}%  edge-move {_em*100:+6.1f}%{_tag}")
_best = max(_lab_res, key=lambda c: _lab_res[c][0])
print(f"  Winner: taps={_best[0]} edge={_best[1]} "
      f"({_lab_res[_best][0]:.2f}%, delta "
      f"{_lab_res[_best][0] - _lab_res[(4095, 'clamp')][0]:+.2f} vs locked)")

print(f"\n{'='*64}\nVERDICT (read the numbers above into these bins)\n{'='*64}")
print("  The 67.5 ceiling was measured on 2-BELL data — T1 re-measures it here.")
print("  If the 3-bell ceiling lands below the 60 bar, the BAR moves, not the")
print("  model (bars are ceiling-derived since 2026-09-10; see grid_system).")
print("  Pass 2 stays rejected (v2 evidence); T1b/T3 re-witness it on 3 bells.")
print(f"{'='*64}")
