#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
EXPERIMENT_ID="${1:-safereg}"
DATA_ROOT="${DATA_ROOT:-../datasets}"

python test.py \
  --dataset 3DMatch 3DLoMatch Scannetpp_iphone Scannetpp_faro TIERS KITTI WOD KAIST MIT ETH Oxford \
  --root_dir "$DATA_ROOT" \
  --experiment_id "$EXPERIMENT_ID" \
  --backend_profile current \
  --structroute_enabled \
  --oracle_veto_tau 0.01 \
  --scale_reliability \
  --scale_reliability_mode fasc \
  --scale_reliability_tau_M 0.04 \
  --verbose
