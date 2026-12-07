#!/usr/bin/env python3
"""bake_selftest.py — offline proof that the baked genesis app path lives.

Three checks, in order of independence:

  1. model checks  — agents/genesis loads the packed stage; neutral knobs
                     synthesize a passthrough IR; predictions on noise are
                     finite and inside [0, 1].
  2. bake checks   — full orchestrator bake on a synthetic self-pair: outputs
                     exist, the IR renders, the report closes.
  3. corpus checks — optional, when the real artifacts are present: the
                     controlled pair (clip vs its own processed twin) must
                     reproduce the demo's knob prediction to <=0.02 MAE, and
                     the cross-voice zone probe is re-measured and printed.

    ./local/venv/bin/python scripts/bake_selftest.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

REPO = Path(__file__).resolve().parent.parent
SR = 48000
CORPUS = Path.home() / 'Music' / 'audio-clips'
DEMO_KNOBS = Path.home() / '.cache' / 'faurge' / 'demo' / 'knobs.json'
STAGE_DIR = Path.home() / 'Downloads' / 'lit2_staged_s4'
MODEL_DIR = REPO / 'models' / 'genesis' / 'lit2-s4'


def wt(path, x):
    sf.write(str(path), x, SR, subtype='PCM_16')


def check_model():
    from agents.genesis import GenesisAgent, neutral_knobs
    ag = GenesisAgent(MODEL_DIR).load()
    ir = ag.synthesize_ir(neutral_knobs())
    assert np.isclose(np.abs(ir).max(), 1.0), "neutral IR peak not 1.0"
    rng = np.random.RandomState(0)
    k = ag.predict_knobs(rng.standard_normal(240000) * 0.1,
                         rng.standard_normal(240000) * 0.1)
    assert k.shape == (19,) and np.all(k >= 0) and np.all(k <= 1), f"{k}"
    assert all(np.isfinite(k))
    assert len(ag.knob_report(k)) == 19
    peak_at = int(np.abs(ir).argmax())
    print(f"  model checks: OK (neutral IR {len(ir)} samples, "
          f"peak@{peak_at / SR * 1000:.2f} ms)")


def check_bake():
    from core.bake_orchestrator import BakeOrchestrator
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        rng = np.random.RandomState(1)
        wt(t / 'in.wav', rng.standard_normal(int(6 * SR)) * 0.08)
        r = BakeOrchestrator(MODEL_DIR).bake(str(t / 'in.wav'),
                                             str(t / 'in.wav'), str(t / 'out'))
        got, _ = sf.read(str(t / 'out' / 'processed.wav'), always_2d=True)
        assert got.shape[0] == 240000, f"processed {got.shape[0]}"
        assert (t / 'out' / 'ir.wav').exists()
        import wave
        wave.open(str(t / 'out' / 'processed.wav')).close()
        assert len(sf.read(str(t / 'out' / 'ir.wav'))[0]) > 500
        assert r['knobs'] and all(np.isfinite(k['value']) for k in r['knobs'])
        print(f"  bake checks: OK (peak {r['triage']['peak_dbfs']} dBFS, "
              f"IR {r['ir_samples']} samples, {len(r['knobs'])} knob rows)")


def knobs_entry(e):
    return np.array([float(v) for v in e['tone']] + [float(v) for v in e['echo']]
                    + [float(e['predelay']), float(e['drive']), float(e['mix']),
                       float(e.get('tail_level', 0.0)),
                       float(e.get('t60', 0.0))], dtype=np.float32)


def check_corpus():
    if not (CORPUS / 'f1_script1_cleanraw.wav').exists() or not STAGE_DIR.exists():
        print("  corpus checks: SKIPPED (no local corpus or stage dir)")
        return
    from core.bake_orchestrator import BakeOrchestrator, load_audio_48k, \
        pick_window, mono
    from agents.genesis import GenesisAgent
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        man = json.load(open(STAGE_DIR / 'ir_manifest.json'))
        kc = knobs_entry(man['held']['held_03'])
        a, _ = load_audio_48k(CORPUS / 'f1_script1_cleanraw.wav')
        win, s_in = pick_window(a, start_s=10.0)
        wt(t / 'ref.wav', GenesisAgent(MODEL_DIR).load().convolve(
            mono(win), GenesisAgent(MODEL_DIR).load().synthesize_ir(kc)))
        orch = BakeOrchestrator(MODEL_DIR)
        r = orch.bake(str(CORPUS / 'f1_script1_cleanraw.wav'),
                      str(t / 'ref.wav'), str(t / 'out'), start_s=s_in)
        pred = np.array([k['value'] for k in r['knobs']])
        if DEMO_KNOBS.exists():
            demo = json.load(open(DEMO_KNOBS))['pred']
            mae = float(np.abs(pred - np.array(demo)).mean())
            print(f"  corpus parity: {'OK' if mae <= 0.02 else 'FAIL'} "
                  f"(pred MAE vs demo {mae:.4f}, gate <=0.02)")
        else:
            print(f"  corpus parity: hard to judge (no demo baseline); "
                  f"MAE vs true held_03 {float(np.abs(pred - kc).mean()):.4f}")
        zone = orch.bake(str(CORPUS / 'f1_script1_cleanraw.wav'),
                         str(CORPUS / 'm5_script1_cleanraw.wav'),
                         str(t / 'out_b'), start_s=s_in)
        l = zone['lsd']
        print(f"  zone probe (f1→m5, same windows): in→ref {l['in_vs_ref_db']} dB"
              f" → prop {l['prop_vs_ref_db']} dB "
              f"(closed {l['gap_closed'] * 100:+.0f}%)")


def main():
    print("bake selftest")
    check_model()
    check_bake()
    check_corpus()
    print("done")


if __name__ == '__main__':
    main()
