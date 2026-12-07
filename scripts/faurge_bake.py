#!/usr/bin/env python3
"""faurge_bake.py — offline bake CLI: input file + reference file → processed.

Fabian's bake as a command (core/bake_orchestrator.py): one 5 s window each,
triage detection, genesis knobs for the (input, reference) pair, IR render,
convolve, and a report of how much of the input→reference spectral gap the
bake closed.

    ./local/venv/bin/python scripts/faurge_bake.py \
        --in ~/Music/audio-clips/f1_script1_cleanraw.wav \
        --ref ~/Music/audio-clips/<reference>.wav --out ~/.cache/faurge/bake
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.bake_orchestrator import BakeOrchestrator, MODEL_DIR


def fmt_report(r):
    lines = []
    w = r['window']
    lines.append(f"window: in @{w['in_start_s']:.1f}s  ref @{w['ref_start_s']:.1f}s"
                 f"  ({r['ir_samples']} samples IR)")
    t = r['triage']
    lines.append(f"triage: peak {t['peak_dbfs']} dBFS  rms {t['rms_dbfs']} dBFS"
                 f"  crest {t['crest_db']} dB  ({r['triage_note']})")
    l = r['lsd']
    lines.append(f"shape gap: input→ref {l['in_vs_ref_db']:.2f} dB"
                 f"  →  proposal {l['prop_vs_ref_db']:.2f} dB"
                 f"  (gap closed {l['gap_closed'] * 100:.0f}%)")
    lv = r['level']
    lines.append(f"levels: in {lv['in_rms_dbfs']} dBFS  prop {lv['prop_rms_dbfs']}"
                 f" dBFS  ref {lv['ref_rms_dbfs']} dBFS")
    m = r['model']
    lines.append(f"model: lit2 stage {m['stage']}  held MAE {m['held_mae']}"
                 f" (constant {m['const_mae']})   unseen-IR {m['unseen_ir_mae']}")
    lines.append(f"{'axis':16s} {'value':>7s} {'human':>9s}")
    for k in r['knobs']:
        lines.append(f"{k['name']:16s} {k['value']:7.3f} {k['human']:>9s}")
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--ref', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--start', type=float, default=None,
                    help='window start in s (default: loudest 5s window)')
    ap.add_argument('--model-dir', default=str(MODEL_DIR))
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args()

    orch = BakeOrchestrator(args.model_dir)
    r = orch.bake(args.inp, args.ref, args.out, start_s=args.start)
    if not args.quiet:
        print(fmt_report(r))
    print(f"\nwrote {args.out}")
    for f in sorted(Path(args.out).iterdir()):
        print(f"  {f.name}")


if __name__ == '__main__':
    main()
