<h1 align="center"><img src="fig/mark.svg" width="38" height="38" alt="" align="absmiddle"> SAFE-Reg</h1>

<p align="center">
  <strong>Structure-Aware Failure-Evading Zero-Shot<br>
  Point Cloud Registration for Low&#8209;Overlap&nbsp;Scenes</strong>
</p>

<p align="center">
  Heran&nbsp;Hu &nbsp;·&nbsp; Kun&nbsp;Sun &nbsp;·&nbsp; Jiaqi&nbsp;Yang &nbsp;·&nbsp; Wenhe&nbsp;Liu<br>
  <strong>BMVC 2026</strong>
</p>

<p align="center">
  <a href="https://www.bmva-archive.org.uk/bmvc/2026/assets/papers/00366.pdf"><strong>Paper</strong></a> &emsp;
  <a href="https://www.bmva-archive.org.uk/bmvc/2026/assets/supplemental/00366.zip">Supplement</a> &emsp;
  <a href="https://doi.org/10.5244/C.40.83">DOI</a> &emsp;
  <a href="MODEL_WEIGHTS.md">Weights</a> &emsp;
  <a href="PROTOCOL.md">Protocol</a> &emsp;
  <a href="SAFE-Reg.bib">BibTeX</a>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/0xhr/SAFE-Reg/blob/main/examples/registration.ipynb"><img src="fig/colab.svg" alt="Open in Colab"></a>
  <a href="https://github.com/0xhr/SAFE-Reg/actions/workflows/cpu.yml"><img src="https://github.com/0xhr/SAFE-Reg/actions/workflows/cpu.yml/badge.svg?branch=main" alt="CPU registration tests"></a>
</p>

SAFE-Reg estimates the rigid transform between two scans, even when they share little geometry. Here, repeated furniture makes a wrong pose look plausible. Compare how the two scans meet at the back wall.

| Baseline | SAFE-Reg |
| :---: | :---: |
| ![Baseline misaligns the two scans at the walls](fig/baseline.png) | ![SAFE-Reg aligns the room layout across both scans](fig/registered.png) |

*Figure 1 from the paper.* On 3DLoMatch, SAFE-Reg achieved **76.71% RMSE Recall** without target-domain fine-tuning, **2.53 percentage points** above BUFFER-X. [See the evaluation protocol](#benchmark-on-cuda).

[CPU quick start](#cpu-quick-start) · [Your own scans](#register-your-own-scans) · [Method](#method) · [Training](PROTOCOL.md#training-on-3dmatch) · [Citation](#citation)

## CPU quick start

[Open the interactive notebook](examples/registration.ipynb) to rotate the scans and switch between the input and the estimated alignment. All three checkpoints are included. The demo needs no dataset or GPU.

**Local setup** · Python 3.11 on Linux or a Mac with Apple silicon.

```bash
git clone --depth 1 https://github.com/0xhr/SAFE-Reg.git
cd SAFE-Reg
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python demo.py
```

The demo generates a room, applies a known rigid motion and recovers a **4 × 4 source-to-target matrix**. Look for a translation close to `[0.15, -0.08, 0.02]` metres and near-zero rotation and translation errors. This full-overlap example checks your installation. The images above come from the paper.

<details>
<summary>Installation checks and common issues</summary>

- On headless Linux, Open3D may require the system libraries `libgl1` and `libgomp1`.
- If a model stage fails to load, compare its [SHA-256 checksum](MODEL_WEIGHTS.md) with the released file.
- Run the CPU tests to check checkpoint loading, sampling, routing, re-ranking and end-to-end registration.

```bash
python -m unittest discover -s tests -v
```

</details>

## Register your own scans

Supply two PLY or PCD files in **metres**, source first. No initial pose or ground truth is required.

```bash
# Indoor scans
python demo.py source.ply target.ply --output transform.txt --aligned aligned.ply

# Gravity-aligned outdoor LiDAR
python demo.py scan1.pcd scan2.pcd --scene outdoor --output lidar.txt
```

For column vectors, **x_target = R x_source + t**. Overlay `aligned.ply` on the original **target** to check the result. The default configuration is 3DMatch indoors and KITTI outdoors. The CPU demo uses 128 anchors for the built-in pair and 384 for your files. Increase `--anchors` for denser sampling.

## Method

**StructRoute** compares curvature, planarity, density and fitting residual across scales to decide where local geometry should refine a global descriptor. **Ambiguity-aware re-ranking** discounts repeated votes for a pose when the leading hypotheses are close and their evidence conflicts.

![SAFE-Reg pipeline showing descriptor routing, hypothesis generation and pose re-ranking](fig/SAFE-Reg.png)

[Model implementation](models/BUFFERX.py) · [Equations and ablations](PROTOCOL.md) · [Two-stage training](PROTOCOL.md#training-on-3dmatch)

## Benchmark on CUDA

Table 1 of the [BMVC paper](https://doi.org/10.5244/C.40.83) reports the following results after training on 3DMatch and testing on 3DLoMatch.

| Method | RMSE Recall ↑ | Gain |
| :--- | ---: | ---: |
| BUFFER-X | 74.18% | — |
| **SAFE-Reg** | **76.71%** | **+2.53 pp** |

The released weights are unchanged. We have not rerun the full benchmark with this code. See the [implementation notes](PROTOCOL.md) for differences from earlier snapshots.

**1. Install** in a fresh Python 3.11 environment on Linux with an NVIDIA GPU, CUDA Toolkit 12.4 (`nvcc` on PATH), Git and a compatible C++ compiler. The installer builds PointNet2 in the active environment. For CUDA 11.8, use `./scripts/install_cuda.sh cu118` instead.

```bash
./scripts/install_cuda.sh
python demo.py --device cuda
```

**2. Prepare [3DLoMatch](dataset/README.md#2-3dlomatch)** under `../datasets/ThreeDMatch/`. Check one pair first, then run the full split.

```bash
python test.py --dataset 3DLoMatch --root_dir ../datasets --max_samples 1 --verbose
python test.py --dataset 3DLoMatch --root_dir ../datasets
```

**3. Read the full-run RMSE Recall** averaged over scenes. A one-pair run checks execution only. With all [eleven benchmarks](dataset/README.md) prepared, run `DATA_ROOT=../datasets ./scripts/eval_all.sh`.

## Citation

If you use SAFE-Reg, please cite the [BMVC 2026 paper](https://doi.org/10.5244/C.40.83). [BibTeX file](SAFE-Reg.bib) or use GitHub’s **Cite this repository** menu.

```bibtex
@inproceedings{hu2026safereg,
  title     = {{SAFE-Reg}: Structure-Aware Failure-Evading Zero-Shot Point Cloud Registration for Low-Overlap Scenes},
  author    = {Hu, Heran and Sun, Kun and Yang, Jiaqi and Liu, Wenhe},
  booktitle = {Proceedings of the British Machine Vision Conference 2026},
  publisher = {British Machine Vision Association},
  year      = {2026},
  doi       = {10.5244/C.40.83},
  url       = {https://doi.org/10.5244/C.40.83}
}
```

## Credits and license

SAFE-Reg builds on [BUFFER-X](https://github.com/MIT-SPARK/BUFFER-X) (ICCV 2025). Please cite the upstream work as appropriate. [TurboReg](external/TurboReg) is optional and disabled by default.

[MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Dataset terms](DATASET_LICENSES.md)
