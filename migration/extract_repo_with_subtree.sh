#!/usr/bin/env bash
set -euo pipefail

# Usage: ./extract_repo_with_subtree.sh <subdir> <out-dir>
# Example: ./extract_repo_with_subtree.sh cobac-experiments /tmp/cobac-repo

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <subdir-path> <output-repo-dir>"
  exit 2
fi

SUBDIR="$1"
OUTDIR="$2"

echo "Creating subtree branch for $SUBDIR"
git subtree split -P "$SUBDIR" -b "split-$(basename $SUBDIR)"

echo "Cloning into $OUTDIR"
git clone . "$OUTDIR" --no-local --no-hardlinks
(
  cd "$OUTDIR"
  git checkout "split-$(basename $SUBDIR)" || exit 1
  git branch -m main || true
)

echo "Created repository in $OUTDIR. You may delete branch split-$(basename $SUBDIR) in the original repo with: git branch -D split-$(basename $SUBDIR)"
