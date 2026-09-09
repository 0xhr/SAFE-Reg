<div align="center">
  <h1>SAFE-Reg</h1>
  <p><strong>Reliable zero-shot point cloud registration across diverse scenes</strong></p>
  <p>
    <a href="https://github.com/0xhr/SAFE-Reg"><img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"></a>
  </p>
</div>

SAFE-Reg extends [BUFFER-X](https://github.com/MIT-SPARK/BUFFER-X) with a robust
estimator, structure-aware descriptor routing (StructRoute), and reliability-aware
hypothesis re-ranking. This repository is the flattened paper-release snapshot and
includes the final checkpoints used for evaluation.

## Installation

Clone the repository and run the installer matching your CUDA/Python environment:

```bash
git clone https://github.com/0xhr/SAFE-Reg.git
cd SAFE-Reg
./scripts/install_py3_10_cuda11_8.sh
```

Alternative installers for Python 3.8/CUDA 11.1 and Python 3.11/CUDA 12.4 are
available in `scripts/`.

The Python-only runtime dependencies are also listed in `requirements.txt` for
users who manage PyTorch, CUDA, KNN-CUDA, and PointNet2 separately.

Compile the point-cloud wrappers after installing dependencies:

```bash
./cpp_wrappers/compile_wrappers.sh
```

## Data

Place datasets in a directory adjacent to the repository, or pass a custom path
with `--root_dir`. Dataset layouts and ScanNet++ preprocessing instructions are in
[`dataset/README.md`](dataset/README.md).

```text
parent/
  SAFE-Reg/
  datasets/
    ThreeDMatch/
    tiers_indoor/
    kitti/
    WOD/
    helipr_kaist05/
    kimera-multi/
    ETH/
    newer-college/
```

## Evaluation

The final weights are included in `snapshot/safereg`. A single-dataset evaluation
can be run with:

```bash
python test.py \
  --dataset 3DLoMatch \
  --root_dir ../datasets \
  --experiment_id safereg \
  --backend_profile current \
  --structroute_enabled \
  --oracle_veto_tau 0.01 \
  --scale_reliability \
  --scale_reliability_mode fasc \
  --scale_reliability_tau_M 0.04 \
  --verbose
```

Run the complete cross-dataset evaluation with:

```bash
DATA_ROOT=../datasets ./scripts/eval_all.sh
```

The paper-release defaults already enable the complete SAFE-Reg pipeline. The
explicit flags above document the exact evaluation protocol and make experiment
logs self-describing.

## Final paper configuration

| Component | Setting |
| --- | --- |
| Robust estimator | `backend_profile=current` |
| StructRoute | enabled |
| StructRoute cues | curvature, planarity, density, residual |
| StructRoute curvature normalization | `tau_c^route = 0.01` |
| Reliability-aware re-ranking | FASC |
| Conflict threshold | `tau_C = 0.20` |
| Hypothesis-margin threshold | `tau_M = 0.04` |

The StructRoute normalization `tau_c^route` and re-ranking threshold `tau_M` are
independent quantities. In particular, the final paper result uses `tau_M = 0.04`,
not the earlier `0.05` setting.

## Training

The provided checkpoints are sufficient for evaluation. To train on 3DMatch:

```bash
python train.py --dataset 3DMatch --root_dir ../datasets
```

See `python train.py --help` for component-specific training options.

## Model weights

Checksums for all released checkpoints are listed in
[`MODEL_WEIGHTS.md`](MODEL_WEIGHTS.md).

## Acknowledgements

SAFE-Reg is built on BUFFER-X and retains its model structure, dataset interfaces,
and several third-party components. We thank the BUFFER-X authors and the authors
of the upstream projects acknowledged in their repository. TurboReg is vendored in
`external/TurboReg` with its original license.

## License

This release follows the MIT license included in [`LICENSE`](LICENSE). Third-party
components remain subject to their respective licenses.

## Citation

The SAFE-Reg citation will be added when the paper record is publicly available.
Please also cite BUFFER-X when using this codebase. TurboReg is an optional
backend, disabled by default; cite the TurboReg paper when enabling it. BibTeX
records will be added after the public paper metadata is finalized.
