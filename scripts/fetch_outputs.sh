#!/usr/bin/env bash
# Download the trained weights saved by the Kaggle notebook into outputs/models/.
# Needs the Kaggle CLI (pip install kaggle) and an API token in ~/.kaggle/kaggle.json.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
kaggle kernels output shanmukhkola/neopixel-split-person-presence-recognition -p "$tmp"
mkdir -p outputs/models
find "$tmp" -name '*.pt' -path '*models*' -exec cp {} outputs/models/ \;
rm -rf "$tmp"
ls -lh outputs/models
