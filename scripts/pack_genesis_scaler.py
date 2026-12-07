#!/usr/bin/env python3
"""pack_genesis_scaler.py — pack a portable inference folder for agents/genesis.py.

Stage outputs carry the weights and the frozen keep list but not the feature
scaler (x_min/x_rng are recomputed from the cumulative train cache at each
stage start). This script bakes a packed model folder:

    best_model.pt      copied from the stage (byte-identical)
    keep_frozen.json   copied from the stage
    scaler.npz         x_min/x_rng rebuilt from this stage's train cache rows
    meta.json          provenance, contract constants, block offsets, metrics

The scaler is verified before shipping: every held-out cache row runs through
the best weights, and the knob MAE must match the number logged in
cumulative_metrics.json to <=5e-4 — which proves keep order, offsets and
normalization all line up.

    ./local/venv/bin/python scripts/pack_genesis_scaler.py \
        --stage-dir ~/Downloads/lit2_staged_s4
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parent.parent
CELLS = REPO / 'kaggle' / 'genesis' / 'lit2_staged'

SR = 48000
CLIP_SAMPLES = 5 * SR
EYE_CONSTANTS = {
    "SR": SR, "LTAS_DIM": 512, "FFT_SIZE": 4096, "HOP_SIZE": 1024,
    "CLIP_SAMPLES": CLIP_SAMPLES, "LTAS_LOG_SPACED": True,
    "BARK_LOW_HZ": 20.0, "BARK_HIGH_HZ": 20000.0, "METRIC_DIM": 528,
    "ENVELOPE_BANDS": 32, "CEPS_N": 13, "RUN_GATE1": False, "RUN_GATE2": False,
}
KNOB_NAMES = ([f'tone{i}' for i in range(6)] + [f'echo{i}' for i in range(8)]
              + ['predelay', 'drive', 'mix', 'tail_lvl', 'tail_t60'])


def build_eyes():
    ns0, ns3 = {}, {"np": np, **EYE_CONSTANTS}
    exec((CELLS / '00_paste.py').read_text(), ns0)
    exec((CELLS / 'cell_3.py').read_text(), ns3)
    return ns3['eye_blocks'], ns0['synthesize'], ns0['convolve_clip']


class GenesisLit2Staged(nn.Module):
    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU())
        self.head = nn.Linear(hidden, out_dim)
        self.out = nn.Sigmoid()

    def forward(self, x):
        return self.out(self.head(self.net(x)))


def knobs_of(entry):
    return np.array([float(v) for v in entry['tone']]
                    + [float(v) for v in entry['echo']]
                    + [float(entry['predelay']), float(entry['drive']),
                       float(entry['mix']),
                       float(entry.get('tail_level', 0.0)),
                       float(entry.get('t60', 0.0))], dtype=np.float32)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage-dir', required=True)
    ap.add_argument('--out-dir', default=None,
                    help='default: models/genesis/lit2-s<stage>')
    ap.add_argument('--no-verify', action='store_true')
    args = ap.parse_args()

    stage = Path(args.stage_dir).expanduser()
    metrics = json.load(open(stage / 'cumulative_metrics.json'))
    last = metrics[-1]
    manifest = json.load(open(stage / 'ir_manifest.json'))
    keep = json.load(open(stage / 'keep_frozen.json'))['keep']
    z = np.load(str(stage / 'eye_cache.npz'), allow_pickle=False)
    keys = [str(k) for k in z['keys']]
    mat = z['matrix']
    blocks = [str(b) for b in z['blocks']]
    pos = {k: i for i, k in enumerate(keys)}

    eye_blocks, syn, conv = build_eyes()
    neutral = np.array([0.5] * 6 + [0.0] * 8
                       + [0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    rng = np.random.RandomState(2026)
    dry = rng.standard_normal(CLIP_SAMPLES)
    sample = {b: np.atleast_1d(v).ravel()
              for b, v in eye_blocks(dry, conv(dry, syn(neutral))).items()}
    offsets, width = {}, 0
    for b in blocks:
        n = sample[b].size
        offsets[b] = (width, width + n)
        width += n

    def kept_vec(flat):
        return np.concatenate([flat[offsets[b][0]:offsets[b][1]]
                               for b in keep]).astype(np.float32)

    held_voices = {k.split('|')[0] for k in keys
                   if k.split('|')[-1] in manifest['held']}
    train_keys = [k for k in keys
                  if k.split('|')[-1] in manifest['train']
                  and k.split('|')[0] not in held_voices]
    held_keys = [k for k in keys if k.split('|')[0] in held_voices]
    assert len(train_keys) == last['train_pairs'], (
        f"scaler reconstruction gives {len(train_keys)} train pairs, "
        f"stage logged {last['train_pairs']} — cache/manifest mismatch")
    Xtr = np.stack([kept_vec(mat[pos[k]]) for k in train_keys])
    x_min = Xtr.min(axis=0)
    x_rng = Xtr.max(axis=0) - x_min
    x_rng[x_rng < 1e-9] = 1.0

    sd = torch.load(str(stage / 'best_model.pt'), map_location='cpu',
                    weights_only=True)
    model = GenesisLit2Staged(sd['net.0.weight'].shape[0],
                              sd['net.1.weight'].shape[0],
                              sd['head.weight'].shape[0])
    model.load_state_dict(sd, strict=True)
    model.eval()
    kept_dim = int(sum(offsets[b][1] - offsets[b][0] for b in keep))
    assert kept_dim == sd['net.0.weight'].shape[0], (
        f"keep list gives {kept_dim} dims, model wants "
        f"{sd['net.0.weight'].shape[0]}")

    mae, mae_unseen, mae_seen = None, None, None
    if not args.no_verify:
        with torch.no_grad():
            keys_h = [k for k in held_keys]
            preds = model(torch.from_numpy(np.stack(
                [(kept_vec(mat[pos[k]]) - x_min) / x_rng
                 for k in keys_h]))).numpy()
        Y = np.stack([knobs_of((manifest['held']
                                if k.split('|')[-1] in manifest['held']
                                else manifest['train'])[k.split('|')[-1]])
                      for k in keys_h])
        names_h = [k.split('|')[-1] for k in keys_h]
        mae = float(np.abs(preds - Y).mean())
        seen_mask = [n not in manifest['held'] for n in names_h]
        mae_unseen = float(np.mean([
            np.abs(preds[i] - Y[i]).mean()
            for i, n in enumerate(names_h) if n in manifest['held']]))
        mae_seen = float(np.mean([
            np.abs(preds[i] - Y[i]).mean()
            for i in range(len(preds)) if seen_mask[i]]))
        for label, got, want in (("held MAE", mae, last['held_mae']),
                                 ("unseen-IR MAE", mae_unseen,
                                  last['unseen_ir_mae'])):
            assert abs(got - want) <= 5e-4, (
                f"verified {label} {got:.4f} but stage logged {want:.4f} "
                f"(tolerance 5e-4) — artifacts do not reproduce training")
        print(f"verified against stage {last['stage']}: held MAE {mae:.4f} "
              f"on {len(keys_h)} held pairs (logged "
              f"{last['held_mae']:.4f}), unseen {mae_unseen:.4f}")

    out = Path(args.out_dir) if args.out_dir else \
        REPO / 'models' / 'genesis' / f"lit2-s{last['stage']}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(str(out / 'scaler.npz'), x_min=x_min, x_rng=x_rng)
    for name in ('best_model.pt', 'keep_frozen.json'):
        data = (stage / name).read_bytes()
        (out / name).write_bytes(data)
    meta = {
        "name": out.name,
        "stage": last['stage'],
        "built": time.strftime('%Y-%m-%d %H:%M:%S'),
        "source_stage_dir": str(stage),
        "pieces": {
            "best_model.pt": sha256(stage / 'best_model.pt'),
            "keep_frozen.json": sha256(stage / 'keep_frozen.json'),
            "scaler.npz": sha256(out / 'scaler.npz'),
        },
        "knobs": KNOB_NAMES,
        "contract": {**EYE_CONSTANTS, "cells": ["00_paste.py", "cell_3.py"]},
        "keep": keep,
        "offsets": {b: list(o) for b, o in offsets.items()},
        "cache_blocks": blocks,
        "in_dim": kept_dim,
        "perf": {k: last[k] for k in
                 ('stage', 'train_irs', 'held_irs', 'train_pairs',
                  'epochs_run', 'epoch_of_best', 'held_mae', 'const_mae',
                  'unseen_ir_mae', 'seen_ir_mae', 'warm', 'kept_dim')},
        "cumulative_metrics": metrics,
    }
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(f"packed → {out}")
    for f in sorted(out.iterdir()):
        print(f"  {f.name:20s} {f.stat().st_size / 1024:8.1f} KB")
    if mae is not None:
        print(f"\nperf carried in meta: held {mae:.4f} (constant "
              f"{last['const_mae']:.4f}), unseen-IR {mae_unseen:.4f}, "
              f"seen-IR {mae_seen:.4f}")


if __name__ == '__main__':
    main()
