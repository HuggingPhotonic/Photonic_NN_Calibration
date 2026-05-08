#!/usr/bin/env bash
#
# export_overleaf.sh — package z_paper_writing/ for Overleaf upload.
#
# Strategy
# --------
# We use `git archive` against HEAD to produce a zip that contains exactly
# the tracked source files and nothing else. This guarantees:
#   • no `out/` directory (latexmk's local build dir, ignored by git)
#   • no stale .aux / .log / .bbl / .blg / .out / .synctex.gz at the root
#   • no .vscode/ or other editor cruft
#   • no untracked scratch files
#
# By default the zip captures whatever is in the latest commit. If you have
# uncommitted edits to .tex sources you want to ship, commit them first
# (or pass --include-uncommitted to bundle the working tree via tar).
#
# Usage
# -----
#   bash scripts/export_overleaf.sh                  # ship HEAD (recommended)
#   bash scripts/export_overleaf.sh --include-uncommitted
#                                                    # ship working-tree state
#
# Output
# ------
#   overleaf_upload.zip  in the repo root.
#
# Upload to Overleaf via "New Project" → "Upload Project" → drop the zip.
# Overleaf will compile sn-article.tex / sn-supplementary.tex / cover_letter.tex
# directly; no .latexmkrc is needed inside Overleaf, but we ship it so the
# project compiles identically locally and on Overleaf.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUT_ZIP="overleaf_upload.zip"
SUBDIR="z_paper_writing"

INCLUDE_UNCOMMITTED=0
for arg in "$@"; do
    case "$arg" in
        --include-uncommitted)
            INCLUDE_UNCOMMITTED=1
            ;;
        -h|--help)
            sed -n '2,30p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

if [[ ! -d "$SUBDIR" ]]; then
    echo "ERROR: $SUBDIR/ not found at $REPO_ROOT" >&2
    exit 1
fi

rm -f "$OUT_ZIP"

if [[ "$INCLUDE_UNCOMMITTED" -eq 1 ]]; then
    echo "[export] Bundling working-tree state (includes uncommitted edits)..."
    # Build a temporary tarball of the working tree restricted to z_paper_writing/,
    # honouring .gitignore so out/ and *.aux etc. are excluded.
    TMP_LIST="$(mktemp)"
    trap 'rm -f "$TMP_LIST"' EXIT

    # All tracked files + currently-untracked-but-not-ignored files under z_paper_writing/.
    # `git ls-files --others --exclude-standard` respects .gitignore.
    {
        git ls-files -- "$SUBDIR"
        git ls-files --others --exclude-standard -- "$SUBDIR"
    } | sort -u > "$TMP_LIST"

    if ! command -v zip >/dev/null 2>&1; then
        echo "ERROR: 'zip' command not found. Install with: brew install zip" >&2
        exit 1
    fi

    # Read filenames safely (NUL-delimited) and pass to zip via -@.
    zip -q "$OUT_ZIP" -@ < "$TMP_LIST"
else
    echo "[export] Bundling HEAD commit (tracked files only)..."
    git archive --format=zip --output="$OUT_ZIP" HEAD -- "$SUBDIR"
fi

if [[ ! -s "$OUT_ZIP" ]]; then
    echo "ERROR: $OUT_ZIP was not created or is empty." >&2
    exit 1
fi

SIZE=$(du -h "$OUT_ZIP" | cut -f1)
COUNT=$(unzip -l "$OUT_ZIP" | tail -1 | awk '{print $2}')

echo ""
echo "[export] Created: $OUT_ZIP"
echo "         Size:    $SIZE"
echo "         Files:   $COUNT"
echo ""
echo "Sanity check — out/ should NOT appear below:"
unzip -l "$OUT_ZIP" | grep -E "(^|/)out/" || echo "  ✓ no out/ directory inside the zip"
echo ""
echo "Upload to Overleaf:"
echo "  1. Open https://www.overleaf.com/project"
echo "  2. New Project → Upload Project → select $OUT_ZIP"
echo "  3. After upload, set Main Document to z_paper_writing/sn-article.tex"
echo "     (or sn-supplementary.tex / cover_letter.tex as needed)"
