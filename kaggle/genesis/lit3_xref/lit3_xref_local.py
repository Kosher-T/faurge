#!/usr/bin/env python3
"""lit3_xref_local.py — run the lit3_xref cells in order on a local corpus.

Same cells as lit3_xref.ipynb (no Kaggle, no repo imports on the cells' side;
the vendored synth + eyes are inside the notebook directory). Everything is
small-scale by default; numbers are plumbing, not science.

    ./local/venv/bin/python kaggle/genesis/lit3_xref/lit3_xref_local.py \
        --pristine /home/itorousa/Music/audio-clips \
        --out /tmp/opencode/lit3_local

Tune with env or flags; see README. Not packer-verified.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

CELLS = Path(__file__).resolve().parent

ORDER = ['00_paste.py', 'cell_1.py', 'cell_2.py', 'cell_3.py',
         'cell_4.py', 'cell_5.py', 'cell_6.py']

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pristine', default='/home/itorousa/Music/audio-clips')
    ap.add_argument('--out', default='/tmp/opencode/lit3_xref_local')
    ap.add_argument('--stage-in', default='')
    ap.add_argument('--warm-start', action='store_true')
    ap.add_argument('--pairs-per-ir', type=int, default=1)
    ap.add_argument('--n-train-irs', type=int, default=8)
    ap.add_argument('--n-held-irs', type=int, default=2)
    ap.add_argument('--held-eval-n', type=int, default=8)
    ap.add_argument('--windows-per-take', type=int, default=2)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--no-ir-fraction', type=float, default=0.10)
    args = ap.parse_args()

    ns = {'np': np, 'torch': torch, 'Path': Path,
          'PRISTINE': Path(args.pristine),
          'STAGE_IN': Path(args.stage_in) if args.stage_in else Path(''),
          'STAGE_OUT': Path(args.out), 'STAGE': 1,
          'WARM_START': bool(args.warm_start),
          'N_TRAIN_IRS': args.n_train_irs, 'N_HELD_IRS': args.n_held_irs,
          'PAIRS_PER_IR': args.pairs_per_ir, 'NO_IR_FRACTION': args.no_ir_fraction,
          'HELD_EVAL_N': args.held_eval_n, 'WINDOWS_PER_TAKE': args.windows_per_take,
          'EPOCHS': args.epochs, 'PATIENCE': max(5, args.epochs // 2),
          'BATCH_SIZE': 32, 'RNG_SEED': 7}

    for name in ORDER:
        src = CELLS / name
        t = time.time()
        exec(compile(src.read_text(), str(src), 'exec'), ns)
        print(f"--- {name} done in {time.time()-t:.1f}s", flush=True)
    print("LOCAL SMOKE OK (plumbing only)")

if __name__ == '__main__':
    main()
