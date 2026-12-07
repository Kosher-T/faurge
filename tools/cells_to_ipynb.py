#!/usr/bin/env python3
"""cells_to_ipynb.py — assemble cell_#.py files into a runnable .ipynb.

The repo convention for Kaggle runs is one directory holding both the plain
cells (reviewable, diffable) and the notebook (uploadable). This script builds
the notebook from the cells so the two can never drift: the .ipynb is always
regenerated, never hand-edited.

Usage:
    python3 tools/cells_to_ipynb.py kaggle/genesis/lit2_eyes_hands/ [--name NAME]

Reads cell_1.py ... cell_N.py in order (numeric), plus an optional 00_paste.py
whose contents go in the FIRST cell (the synth twins the notebook needs pasted
in — kept as a file so it is versioned, not retyped). Writes NAME.ipynb
(default: <dirname>.ipynb) beside them. stdlib only (json).

Each .py file becomes one code cell, verbatim. A leading `# ===...` banner
comment becomes the cell's markdown header automatically? No — deliberate
choice: what you see in the .py IS the cell. Headings live in the comments,
as they already do.
"""
import hashlib
import json
import re
import sys
from pathlib import Path


def _check_vendored(paste, root):
    """Refuse to build on a stale vendored copy.

    00_paste.py carries a `# VENDORED-FROM: <repo-relpath>  md5: <hex>` marker
    naming the file it was copied from. If the source changed since the copy,
    the notebook would silently ship a stale synth — so fail loudly instead.
    """
    head = '\n'.join(paste.read_text().splitlines()[:20])
    m = re.search(r'# VENDORED-FROM:\s*(\S+)\s+md5:\s*([0-9a-f]{32})', head)
    if not m:
        return
    rel, want = m.group(1), m.group(2)
    cur = root
    while cur != cur.parent and not (cur / '.git').exists():
        cur = cur.parent
    src = cur / rel
    assert src.exists(), f"vendored source missing: {rel} (from {paste.name})"
    got = hashlib.md5(src.read_bytes()).hexdigest()
    assert got == want, (
        f"STALE VENDOR: {paste.name} was copied from {rel} at md5 {want}, but "
        f"{rel} is now {got}. Re-copy the source below the header and rebuild.")


def build(d, name=None):
    d = Path(d)
    cells_src = sorted(d.glob('cell_*.py'),
                       key=lambda p: int(re.search(r'cell_(\d+)', p.stem).group(1)))
    assert cells_src, f"no cell_*.py in {d}"
    nb_cells = []
    paste = d / '00_paste.py'
    if paste.exists():
        _check_vendored(paste, d)
        nb_cells.append({"cell_type": "code", "execution_count": None,
                         "metadata": {}, "outputs": [],
                         "source": paste.read_text().splitlines(keepends=True)})
    for i, p in enumerate(cells_src, start=1):
        _check_vendored(p, d)   # no-op unless the cell carries a marker
        src = p.read_text()
        nb_cells.append({"cell_type": "code", "execution_count": None,
                         "metadata": {}, "outputs": [],
                         "source": src.splitlines(keepends=True)})
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3",
                                      "language": "python", "name": "python3"},
                        "language_info": {"name": "python", "version": "3.12"}},
          "cells": nb_cells}
    out = d / ((name or d.name) + '.ipynb')
    out.write_text(json.dumps(nb, indent=1))
    # validate: reload + confirm every cell round-trips byte-identical
    back = json.loads(out.read_text())
    expect = ([paste.read_text()] if paste.exists() else []) + \
             [p.read_text() for p in cells_src]
    got = [''.join(c['source']) for c in back['cells']]
    assert got == expect, "round-trip mismatch — notebook does not match cells"
    print(f"{out.name}: {len(back['cells'])} cells "
          f"({sum(len(c['source']) for c in back['cells'])} lines), round-trip OK")
    return out


if __name__ == '__main__':
    args = sys.argv[1:]
    name = None
    if '--name' in args:
        i = args.index('--name')
        name = args[i + 1]
        args = args[:i] + args[i + 2:]
    build(args[0], name)
