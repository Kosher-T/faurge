#!/usr/bin/env python3
"""agents/genesis.py — the trained genesis box: (input, aim) eyes → 19 knobs → IR.

lit2 is a staged inverter trained on synthetic (clip, conv(clip, ir)) pairs:
given the eye features of a dry/aimed clip pair, it returns the 19 knob values
whose rendered IR best explains how the aim differs from the input (tone
shelves, early echo taps, predelay, exciter drive/mix, diffuse tail level and
T60). docs/lit2_staged.md is the rung record; models/genesis/lit2-s4/ is the
packed artifact set built by scripts/pack_genesis_scaler.py.

The eye pipeline is exec'd straight from the training cells
(kaggle/genesis/lit2_staged/00_paste.py + cell_3.py) so inference and training
can never drift apart, same as local/lit2/demo.py. Block offsets are pinned
per load against both the packed meta and a live block sample.
"""
import json
from math import gcd
from pathlib import Path

import numpy as np
import scipy.signal as ss
import torch

REPO = Path(__file__).resolve().parent.parent
SR = 48000
CLIP_SAMPLES = 5 * SR
TONE_FREQS_HZ = [100.0, 250.0, 630.0, 1600.0, 4000.0, 9000.0]
ECHO_MSEC = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
KNOB_NAMES = ([f'tone{i}@{int(f)}Hz' for i, f in enumerate(TONE_FREQS_HZ)]
              + [f'echo{i}@{int(m)}ms' for i, m in enumerate(ECHO_MSEC)]
              + ['predelay', 'drive', 'mix', 'tail_lvl', 'tail_t60'])


def knob_human(i, v):
    if i < 6:
        return f"{v * 24 - 12:+5.1f} dB"
    if i == 14:
        return f"{v * 50:5.1f} ms"
    if i == 17:
        return "off" if v < 1e-6 else f"{(v - 1) * 60:+5.1f} dB"
    if i == 18:
        return f"{0.05 * 32 ** v * 1000:5.0f} ms"
    return f"{v:5.3f}"


def resample_to_48k(x, sr):
    if sr == SR:
        return x
    g = gcd(int(sr), SR)
    return ss.resample_poly(x, SR // g, int(sr) // g)


class GenesisAgent:
    """Loads one packed lit2 stage and answers IR questions about clip pairs."""

    def __init__(self, model_dir, seed=2026):
        self.model_dir = Path(model_dir)
        self.meta = json.loads((self.model_dir / 'meta.json').read_text())
        self.keep = self.meta['keep']
        self.blocks = self.meta['cache_blocks']
        self.offsets = {b: tuple(o) for b, o in self.meta['offsets'].items()}
        self._seed = seed
        self._built = False

    def _build_eyes(self):
        cells = REPO / 'kaggle' / 'genesis' / 'lit2_staged'
        ns0, ns3 = {}, {"np": np, **self.meta['contract']}
        ns3.pop('cells', None)
        exec((cells / '00_paste.py').read_text(), ns0)
        exec((cells / 'cell_3.py').read_text(), ns3)
        return ns3['eye_blocks'], ns0['synthesize'], ns0['convolve_clip']

    def load(self):
        if self._built:
            return self
        eye_blocks, self._syn, self._conv = self._build_eyes()
        neutral = np.array([0.5] * 6 + [0.0] * 13, dtype=np.float32)
        rng = np.random.RandomState(self._seed)
        dry = rng.standard_normal(CLIP_SAMPLES)
        sample = {b: np.atleast_1d(v).ravel()
                  for b, v in eye_blocks(dry, self._conv(dry, self._syn(neutral))).items()}
        self._eye_blocks = eye_blocks
        offsets, width = {}, 0
        for b in self.blocks:
            n = sample[b].size
            offsets[b] = (width, width + n)
            width += n
        assert offsets == self.offsets, (
            "live block offsets disagree with the packed meta — "
            "the eye pipeline and the model were trained with different "
            "block layouts")
        kept_dim = sum(self.offsets[b][1] - self.offsets[b][0] for b in self.keep)

        scaler = np.load(str(self.model_dir / 'scaler.npz'))
        self.x_min, self.x_rng = scaler['x_min'], scaler['x_rng'].astype(np.float64)
        self.x_rng[self.x_rng < 1e-9] = 1.0

        sd = torch.load(str(self.model_dir / 'best_model.pt'),
                        map_location='cpu', weights_only=True)
        in_dim = sd['net.0.weight'].shape[0]
        assert in_dim == kept_dim, (
            f"model expects {in_dim} dims, keep list gives {kept_dim}")
        import torch.nn as nn

        class GenesisLit2Staged(nn.Module):
            def __init__(s, i, h, o):
                super().__init__()
                s.net = nn.Sequential(nn.LayerNorm(i), nn.Linear(i, h),
                                      nn.ReLU(), nn.Linear(h, h), nn.ReLU())
                s.head = nn.Linear(h, o)
                s.out = nn.Sigmoid()

            def forward(s, x):
                return s.out(s.head(s.net(x)))

        self.model = GenesisLit2Staged(in_dim, sd['net.1.weight'].shape[0],
                                       sd['head.weight'].shape[0])
        self.model.load_state_dict(sd, strict=True)
        self.model.eval()
        self.width = width
        self._built = True
        return self

    def predict_knobs(self, dry, aim):
        """19 knob values (0..1) for the pair (input window, aimed window)."""
        self.load()
        eyes = self._eye_blocks(dry, aim)
        flat = np.concatenate(
            [np.atleast_1d(eyes[b]).ravel() for b in self.blocks]).astype(np.float64)
        assert flat.size == self.width
        kept = np.concatenate([flat[self.offsets[b][0]:self.offsets[b][1]]
                               for b in self.keep]).astype(np.float64)
        xn = ((kept - self.x_min) / self.x_rng)[None].astype(np.float32)
        with torch.no_grad():
            knobs = self.model(torch.from_numpy(xn))[0].numpy()
        return knobs.astype(np.float64)

    def synthesize_ir(self, knobs):
        self.load()
        return self._syn(np.asarray(knobs, dtype=np.float32))

    def convolve(self, audio, ir):
        self.load()
        return self._conv(audio, ir)

    def knob_report(self, knobs):
        return [{'name': n, 'value': float(knobs[i]),
                 'human': knob_human(i, knobs[i])}
                for i, n in enumerate(KNOB_NAMES)]


def neutral_knobs():
    return np.array([0.5] * 6 + [0.0] * 13, dtype=np.float32)
