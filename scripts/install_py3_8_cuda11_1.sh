#!/usr/bin/env bash
echo "Python 3.8 / CUDA 11.1 cannot run the current PyTorch 2.6 release." >&2
echo "Use Python 3.11 with scripts/install_cuda.sh or follow the CPU quick start in README.md." >&2
exit 2
