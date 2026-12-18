#!/usr/bin/env bash
# Run in a fresh environment with a matching NVIDIA toolkit and C++ compiler.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-cu124}" in
  cu124) toolkit=12.4; repo=LucasColas; commit=cc9068764276c039921b940260a2a44b178a7f7d ;;
  cu118) toolkit=11.8; repo=erikwijmans; commit=b5ceb6d9ca0467ea34beb81023f96ee82228f626 ;;
  *) echo "Usage: $0 [cu124|cu118]" >&2; exit 2 ;;
esac
python -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,11), "Use Python 3.10 or 3.11"'
if ! nvcc --version | grep -Fq "release $toolkit,"; then
  echo "Install CUDA $toolkit and put its nvcc on PATH." >&2
  exit 1
fi
export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
python -m pip install torch==2.6.0 --index-url "https://download.pytorch.org/whl/${1:-cu124}"
python -m pip install -r requirements.txt ninja wheel 'setuptools<81'
python -c 'import torch; assert torch.cuda.is_available(), "A visible NVIDIA GPU is required"'
# Build the extension for the installed GPU, without touching existing checkouts.
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$(python -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability())')}"
python -m pip install --no-build-isolation \
  "git+https://github.com/$repo/Pointnet2_PyTorch.git@$commit#subdirectory=pointnet2_ops_lib"
python -c 'import torch; from pointnet2_ops import pointnet2_utils as ops; print(ops.furthest_point_sample(torch.rand(1, 32, 3, device="cuda"), 4))'
