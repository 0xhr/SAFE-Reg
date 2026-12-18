# SAFE-Reg

**Structure-Aware Failure-Evading Zero-Shot Point Cloud Registration for Low-Overlap Scenes**

Heran Hu, Kun Sun, Jiaqi Yang, Wenhe Liu · **BMVC 2026**

[Paper](https://www.bmva-archive.org.uk/bmvc/2026/assets/papers/00366.pdf) · [Supplement](https://www.bmva-archive.org.uk/bmvc/2026/assets/supplemental/00366.zip) · [DOI](https://doi.org/10.5244/C.40.83) · [Weights](MODEL_WEIGHTS.md) · [Protocol](PROTOCOL.md) · [BibTeX](SAFE-Reg.bib)

SAFE-Reg estimates a rigid transformation between two 3D scans. Repeated walls or furniture can give a wrong pose many votes. **StructRoute** uses local geometry to refine global descriptors. **Ambiguity-aware re-ranking** discounts redundant global votes when the leading poses have similar scores.

## Try it on CPU

The repository includes all three checkpoints. The demo generates a synthetic pair locally and prints the 4×4 source-to-target matrix and its errors. It needs no dataset, GPU, compiler or model download.

```bash
git clone https://github.com/0xhr/SAFE-Reg.git
cd SAFE-Reg
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 -r requirements.txt
python demo.py
```

On Linux without a GPU, install the CPU wheel first to skip the CUDA libraries:
`python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu`.
On headless Linux, Open3D may require `libgl1` and `libgomp1`.

### Register your own scans

```bash
python demo.py source.ply target.ply --output transform.txt --aligned aligned.ply
python demo.py scan1.pcd scan2.pcd --scene outdoor --output lidar.txt
```

Use PLY or PCD scans in metres. The default is the 3DMatch indoor configuration. For gravity-aligned outdoor LiDAR, use the KITTI configuration with `--scene outdoor`. For a column vector, **x_target = R x_source + t**. No initial pose or ground truth is required. Overlay `aligned.ply` on the target in a point cloud viewer to check the estimate. The CPU demo uses 128 anchors for the synthetic example and 384 for your own files. Increase `--anchors` for denser sampling. The synthetic example has full overlap and is a functional check only.

![SAFE-Reg pipeline with cross-scale descriptor routing and ambiguity-aware pose selection](fig/SAFE-Reg.png)

## Benchmark on CUDA

Use a fresh Python 3.11 environment on Linux with an NVIDIA GPU, CUDA Toolkit 12.4 (`nvcc` on PATH), Git and a compatible C++ compiler. The installer uses the active environment and builds PointNet2. It does not install system packages.

```bash
./scripts/install_cuda.sh
python demo.py --device cuda
python test.py --dataset 3DLoMatch --root_dir ../datasets --max_samples 1 --verbose
python test.py --dataset 3DLoMatch --root_dir ../datasets
```

Prepare [the dataset layout](dataset/README.md) before running `test.py`. The root should contain `ThreeDMatch/`. Use `DATA_ROOT=../datasets ./scripts/eval_all.sh` only if you have all eleven benchmarks. For CUDA 11.8, the alternative installer is `./scripts/install_cuda.sh cu118`.

**Published results** (Table 1, train on 3DMatch):

| Method | 3DLoMatch RMSE Recall |
| --- | ---: |
| BUFFER-X | 74.18% |
| SAFE-Reg | **76.71%** |

These measurements come from the paper. The released weights are unchanged. We have not rerun the full benchmark with this code. See the [implementation notes](PROTOCOL.md) for the evaluation protocol, training instructions and differences from earlier snapshots.

## Check your installation

```bash
python -m unittest discover -s tests -v
```

The tests cover both routing and re-ranking, checkpoint loading, sampling and a CPU registration with a known transformation. See [weight checksums](MODEL_WEIGHTS.md) if loading fails.

## Citation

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

Built on [BUFFER-X](https://github.com/MIT-SPARK/BUFFER-X) (ICCV 2025). Please cite the upstream work as appropriate. [TurboReg](external/TurboReg) is optional and disabled by default.

[MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Dataset terms](DATASET_LICENSES.md)
