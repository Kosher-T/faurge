#!/usr/bin/env python3
"""vendor_cell.py — copy a cell into another notebook dir, with a drift guard.

Usage:
    python3 tools/vendor_cell.py <src.py> <dst_dir>/<dst_name>.py

Writes dst = header + verbatim src. The header carries a
`VENDORED-FROM: <repo-rel>  md5: <hex>` marker; tools/cells_to_ipynb.py refuses
to build a notebook whose vendored cell no longer matches its source. That is
the whole point: a vendored cell is a copy, and a copy that silently rots is
worse than no copy.

Re-run this after editing the source, then rebuild the notebook.
"""
import hashlib
import re
import sys
from pathlib import Path


def repo_root(start):
    cur = Path(start).resolve()
    while cur != cur.parent and not (cur / '.git').exists():
        cur = cur.parent
    return cur


def vendor(src, dst, note=''):
    src, dst = Path(src), Path(dst)
    root = repo_root(src.parent if src.is_dir() else src.parent)
    rel = str(src.resolve().relative_to(root))
    text = src.read_text()
    md5 = hashlib.md5(text.encode()).hexdigest()
    extra = f"#\n# {note}\n" if note else ''
    header = f"""# ══════════════════════════════════════════════════════════════════════
# VENDORED CELL — READ THIS BEFORE EDITING.
# ══════════════════════════════════════════════════════════════════════
# This cell is a COPY of {rel}, baked in so the notebook is self-contained.
# The two must never drift:
#   - source of truth is ALWAYS {rel} — edit it, never this.
#   - after editing it, re-run: python3 tools/vendor_cell.py {rel} {dst}
#   - tools/cells_to_ipynb.py refuses to build if the fingerprint below does
#     not match the source. That check is the whole reason this header exists.
{extra}# VENDORED-FROM: {rel}  md5: {md5}
# ══════════════════════════════════════════════════════════════════════

"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(header + text)
    print(f"{dst}: vendored {rel} (md5 {md5}, {len((header+text).splitlines())} lines)")
    return dst


if __name__ == '__main__':
    assert len(sys.argv) >= 3, __doc__
    vendor(sys.argv[1], sys.argv[2],
           note=sys.argv[3] if len(sys.argv) > 3 else '')