#!/bin/bash
set -e
ROOT_DIR="../datasets"
mkdir -p "$ROOT_DIR"
echo "SAFE-Reg does not redistribute dataset archives."
echo "Download each dataset from its official source listed in DATASET_LICENSES.md."
echo "Place and preprocess the files according to dataset/README.md."
