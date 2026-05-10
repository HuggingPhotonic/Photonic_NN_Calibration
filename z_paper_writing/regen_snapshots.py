#!/usr/bin/env python3
"""regen_snapshots.py — refresh main_labels_snapshot.tex and
supp_labels_snapshot.tex from the latest .aux files.

When to run
-----------
After you change a \\label{...} or section/figure/table numbering in
sn-article.tex or sn-supplementary.tex (locally or on Overleaf), the
partner document's snapshot becomes stale: cross-document refs may show
the old number.

Workflow
--------
1. Edit sn-article.tex / sn-supplementary.tex.
2. Locally rebuild .aux files with the four-pass cross-ref loop:
       latexmk -pdf sn-supplementary.tex
       latexmk -pdf sn-article.tex
       latexmk -pdf sn-supplementary.tex
       latexmk -pdf sn-article.tex
   (xr-hyper is commented out in those .tex files, so the inner refs are
   resolved by the existing snapshots; only the .aux files themselves
   need updating.)
3. Run this script:
       python3 regen_snapshots.py
   It rewrites main_labels_snapshot.tex and supp_labels_snapshot.tex.
4. Re-upload the project (or just the two snapshot files) to Overleaf.

Why not use xr-hyper directly on Overleaf
-----------------------------------------
xr-hyper relies on reading the partner document's .aux at compile time.
Overleaf only compiles the Main Document — it never refreshes the
partner's .aux automatically — and TeXLive package interactions in the
Overleaf sandbox occasionally cause silent xr-hyper failures (all
cross-doc refs become "??"). Embedding the labels statically removes
that whole class of failure.
"""

from __future__ import annotations

import datetime
import re
import sys
from pathlib import Path

JOBS = [
    # (aux_file,                snapshot_file,             rebuild_cmd_for_doc)
    ("sn-article.aux",          "main_labels_snapshot.tex", "sn-article.tex"),
    ("sn-supplementary.aux",    "supp_labels_snapshot.tex", "sn-supplementary.tex"),
]


def aux_to_snapshot(aux_path: Path, snapshot_path: Path, source_doc: str) -> int:
    """Return number of \\newlabel entries written, or -1 on failure."""
    if not aux_path.exists():
        print(f"ERROR: {aux_path} not found. Rebuild it with:")
        print(f"   latexmk -pdf {source_doc}")
        return -1

    raw = aux_path.read_bytes()
    # Strip ASCII control bytes except \t \n \r — protects against accidental
    # ANSI escapes that would crash the LaTeX parser with "Unicode character ^^[".
    cleaned = bytes(b for b in raw if b >= 0x20 or b in (0x09, 0x0A, 0x0D))
    text = cleaned.decode("utf-8", errors="replace")

    newlabels = re.findall(
        r"^\\newlabel\{[^}]+\}\{.*\}\s*$", text, flags=re.MULTILINE
    )
    if not newlabels:
        print(f"WARN: no \\newlabel entries found in {aux_path}")

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    bar = "% " + "=" * 64
    lines = [
        bar,
        f"% {snapshot_path.name}",
        "%",
        f"% Auto-generated from {aux_path.name} on {now}.",
        "% Allows the partner document to compile cleanly on Overleaf without",
        "% relying on xr-hyper or runtime .aux lookup.",
        "%",
        "% Each \\@newl@bel{r}{NAME}{TUPLE} call mirrors what xr-hyper would",
        f"% inject if it could read {aux_path.name}.",
        "%",
        f"% Regenerate via:  python3 regen_snapshots.py",
        bar,
        "\\makeatletter",
    ]
    for line in newlabels:
        rewritten = re.sub(r"^\\newlabel\{", r"\\@newl@bel{r}{", line)
        lines.append(rewritten)
    lines.append("\\makeatother")
    lines.append("\\endinput")

    snapshot_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Sanity: ensure no control bytes leaked through
    out_bytes = snapshot_path.read_bytes()
    leak = [(i, b) for i, b in enumerate(out_bytes)
            if b < 0x20 and b not in (0x09, 0x0A, 0x0D)]
    if leak:
        print(f"WARN: {snapshot_path} has {len(leak)} control bytes (will break LaTeX)")
        return -1

    return len(newlabels)


def main() -> int:
    here = Path(__file__).parent.resolve()
    print(f"Regenerating cross-document label snapshots in {here}\n")

    failures = 0
    for aux, snap, source in JOBS:
        n = aux_to_snapshot(here / aux, here / snap, source)
        if n < 0:
            failures += 1
        else:
            print(f"  {aux:30s}  ->  {snap:32s}  ({n:3d} labels)")

    if failures:
        print(f"\n{failures} snapshot(s) failed to refresh.")
        return 1

    print("\nAll snapshots regenerated. Upload the two .tex files (and the")
    print("snapshot files) to Overleaf, or re-upload the whole project.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
