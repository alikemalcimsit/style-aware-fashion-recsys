#!/usr/bin/env bash
# Full re-evaluation under the two stricter candidate settings (see hmrec.data.split).
# Assumes all images are downloaded: python scripts/download_images.py --all
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=.venv/bin/python
MODELS="pop itemknn clipknn lightgcn hybrid mm-both mm-text mm-both-nodrop"

$PY scripts/extract_clip.py --all
for mode in active catalog; do
  [ -d "data/processed/test_${mode}" ] || $PY scripts/prepare_data.py --candidates "$mode"
  $PY scripts/run_experiments.py --candidates "$mode" --tag "$mode" --models $MODELS
done
