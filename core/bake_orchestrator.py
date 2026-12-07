#!/usr/bin/env python3
"""core/bake_orchestrator.py — Fabian, the deterministic orchestrator.

Fabian is NOT a neural net. He owns the offline bake pipeline end to end:
load and window the audio, triage physical damage, wake genesis (lit2, the
only trained agent in this flow), render the proposed IR and the processed
proposal, and score how much of the input→reference gap the bake closed on
metric grounds. The live PipeWire step later consumes exactly this bake
(docs/agents_flow.md Phase 4/6); offline CLI first, per current direction.

Ursula's slot is a stub until her residual model resumes (paused 2026-09-28);
nothing in this file depends on her.
"""
import json
from math import gcd
from pathlib import Path

import numpy as np
import scipy.signal as ss
import soundfile as sf

REPO = Path(__file__).resolve().parent.parent
SR = 48000
WINDOW_SEC = 5.0
HOP_SEC = 0.5
MODEL_DIR = REPO / 'models' / 'genesis' / 'lit2-s4'
CLIP_SUBTYPE = 'PCM_16'


def load_audio_48k(path, sr=SR):
    raw, file_sr = sf.read(str(path), always_2d=True)
    x = raw.astype(np.float64)
    if file_sr != sr:
        g = gcd(int(file_sr), sr)
        x = np.stack([ss.resample_poly(x[:, c], sr // g, int(file_sr) // g)
                      for c in range(x.shape[1])], axis=1)
    return x, int(file_sr)


def pick_window(x, start_s=None, length_sec=WINDOW_SEC, hop_sec=HOP_SEC):
    """5 s window; start_s given → fixed; else the loudest 0.5 s-started
    window. Deterministic in both modes."""
    n = int(length_sec * SR)
    if x.ndim == 1:
        x = x[:, None]
    if len(x) < n:
        x = np.pad(x, ((0, n - len(x)), (0, 0)))
    if start_s is None:
        rms = np.sqrt(np.mean(np.square(np.lib.stride_tricks.sliding_window_view(
            x[:, 0], n)[::int(hop_sec * SR)]), axis=1))
        s = int(np.argmax(rms)) * int(hop_sec * SR)
    else:
        s = int(start_s * SR)
    s = int(np.clip(s, 0, len(x) - n))
    return x[s:s + n], s / SR


def mono(x):
    return x[:, 0] if x.ndim == 2 else x


def rms_dbfs(x):
    r = np.sqrt(np.mean(np.square(x)) + 1e-20)
    return float(20 * np.log10(max(r, 1e-12)))


def peak_dbfs(x):
    return float(20 * np.log10(max(float(np.abs(x).max()), 1e-12)))


def crest_db(x):
    return peak_dbfs(x) - rms_dbfs(x)


def shape_lsd_db(a, b, sr=SR):
    """Log-spectral RMSE (dB) between two 5 s windows, level-neutral: each
    window is RMS-scaled to 0.1 first, so this is shape distance only —
    level distance is reported separately."""
    n = min(len(a), len(b))

    def S(x):
        x = x[:n]
        r = np.sqrt(np.mean(np.square(x)) + 1e-20)
        _, _, s = ss.stft(x * (0.1 / max(r, 1e-12)), fs=sr,
                          nperseg=2048, noverlap=1024)
        return 20 * np.log10(np.abs(s) + 1e-9)
    return float(np.sqrt(np.mean(np.square(S(a) - S(b)))))


class BakeOrchestrator:
    def __init__(self, model_dir=None):
        from agents.genesis import GenesisAgent
        self.genesis = GenesisAgent(model_dir or MODEL_DIR)
        self.genesis.load()
        self.meta = self.genesis.meta['perf']

    def triage(self, x):
        """Purity thresholds on the input window. Detection only so far:
        the declipper port is file-based and the bake is in-memory, so a
        triggered declip is reported as needed but not applied yet."""
        m = mono(x)
        peak = peak_dbfs(m)
        return {
            'peak_dbfs': round(peak, 1),
            'rms_dbfs': round(rms_dbfs(m), 1),
            'crest_db': round(crest_db(m), 1),
            'declip_needed': peak > -0.2,
            'declip_applied': False,
        }

    def bake(self, in_path, ref_path, out_dir, start_s=None):
        a_in, _ = load_audio_48k(in_path)
        a_ref, _ = load_audio_48k(ref_path)
        win_in, s_in = pick_window(a_in, start_s)
        win_ref, s_ref = pick_window(a_ref, start_s)

        tri = self.triage(win_in)
        mono_in, mono_ref = mono(win_in), mono(win_ref)

        knobs = self.genesis.predict_knobs(mono_in, mono_ref)
        ir = self.genesis.synthesize_ir(knobs)

        prop = np.stack([self.genesis.convolve(win_in[:, 0], ir)], axis=1)
        if win_in.shape[1] > 1:
            prop = np.stack([self.genesis.convolve(win_in[:, c], ir)
                             for c in range(win_in.shape[1])], axis=1)
        mono_prop = mono(prop)

        lsd_in = shape_lsd_db(mono_in, mono_ref)
        lsd_prop = shape_lsd_db(mono_prop, mono_ref)
        report = {
            'in_path': str(in_path),
            'ref_path': str(ref_path),
            'window': {'in_start_s': s_in, 'ref_start_s': s_ref},
            'triage': tri,
            'triage_note': ('declip flagged: port wiring pending'
                            if tri['declip_needed'] else 'clean'),
            'lsd': {
                'in_vs_ref_db': round(lsd_in, 2),
                'prop_vs_ref_db': round(lsd_prop, 2),
                'gap_closed': round(1.0 - lsd_prop / max(lsd_in, 1e-9), 4),
            },
            'level': {
                'in_rms_dbfs': round(rms_dbfs(mono_in), 1),
                'prop_rms_dbfs': round(rms_dbfs(mono_prop), 1),
                'ref_rms_dbfs': round(rms_dbfs(mono_ref), 1),
            },
            'model': {'stage': int(self.meta['stage']),
                      'held_mae': float(self.meta['held_mae']),
                      'const_mae': float(self.meta['const_mae']),
                      'unseen_ir_mae': float(self.meta['unseen_ir_mae'])},
            'knobs': self.genesis.knob_report(knobs),
            'ir_samples': int(len(ir)),
        }

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_dir / 'processed.wav'), np.clip(prop, -1, 1), SR,
                 subtype=CLIP_SUBTYPE)
        sf.write(str(out_dir / 'ir.wav'), ir, SR, subtype=CLIP_SUBTYPE)
        with open(out_dir / 'bake.json', 'w') as f:
            json.dump(report, f, indent=1)
        return report
