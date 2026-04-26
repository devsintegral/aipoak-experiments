#!/usr/bin/env bash
set -euo pipefail

echo "This script moves known experiment directories into experiments/ using git mv."

if [ ! -d "experiments" ]; then
  echo "Creating experiments/"
  mkdir -p experiments
fi

for d in cobac-experiments context-models; do
  if [ -d "$d" ]; then
    echo "Moving $d -> experiments/$d"
    git mv "$d" "experiments/$d" || { echo "git mv failed for $d; aborting"; exit 1; }
  else
    echo "Directory $d not found; skipping"
  fi
done

echo "Run: git status && git commit -m 'Move experiments into experiments/' && git push"
