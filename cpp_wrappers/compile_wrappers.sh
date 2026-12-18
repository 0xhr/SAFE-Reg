#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for extension in cpp_subsampling cpp_neighbors; do
  (cd "$extension" && python setup.py build_ext --inplace)
done
