# SAFE-Reg dataset preparation

This page documents the generalization benchmark datasets used by SAFE-Reg. The
dataset interfaces and preprocessing pipeline are inherited from BUFFER-X.

This document provides an overview of the datasets used in our experiments. The datasets are categorized into indoor and outdoor datasets. Each entry includes brief instructions and expected folder structures for proper use.

You can click the links below to jump to each dataset section.

## Quick Start

There is no one-command download for all datasets. SAFE-Reg does not mirror
dataset archives: download each dataset from its official source (see
[`DATASET_LICENSES.md`](../DATASET_LICENSES.md)), then run the preprocessing and
layout instructions below. The helper script only creates the target directory
and prints this policy.

```bash
./scripts/download_all_data.sh
```

Prepare only the datasets you plan to evaluate. Expected layout:

```
├── SAFE-Reg/
└── datasets/
    ├── ThreeDMatch/
    ├── tiers_indoor/
    ├── kitti/
    ├── WOD/
    ├── helipr_kaist05/
    ├── kimera-multi/
    ├── ETH/
    └── newer-college/
```

For ScanNet++ iPhone and Faro datasets, please follow the instructions in their respective sections below.

## 🛠️ How to Parse ScanNet++ Datasets

Due to dataset sharing policies (i.e., redistribution of modified files by third parties is not allowed), we are unable to provide the preprocessed ScanNet++ iPhone and FARO data. Please download the raw ScanNet++ dataset directly from the official source and run our preprocessing scripts.

Place the downloaded ScanNet++ dataset into the `datasets` directory. The expected folder structure is as follows:

```
├── SAFE-Reg/
└── datasets/
    └── scannetpp/
        └── scannet-plusplus/
            └── data/
                ├── 0a5c013435/
                │   ├── iphone/
                │   └── scans/
                └── ...
```

Setup your **own virtual environment** (e.g., `conda create -n scannetpp_process python=3.x` or setting your Nvidia Docker env.) and then install the required libraries.
Then run the following commands to set up the environment.

```bash
cd dataset/scannetpp
./env_setup.sh
```

Then run the preprocessing script to generate the required data structure:

```bash
./scannetpp_iphone_process.sh
./scannetpp_faro_process.sh
```

This process takes a very long time — approximately 6 to 10 hours depending on your hardware. Please ensure you have enough time and resources before starting.

______________________________________________________________________

## 📂 Additional Explanations About Datasets

### 📌 Indoor Datasets

- [1. 3DMatch](#1-3dmatch)
- [2. 3DLoMatch](#2-3dlomatch)
- [3. ScanNet++ iPhone](#3-scannet-iphone)
- [4. ScanNet++ Faro](#4-scannet-faro)
- [5. TIERS](#5-tiers)

### 📌 Outdoor Datasets

- [6. KITTI](#6-kitti)
- [7. Waymo Open Dataset](#7-waymo-open-dataset)
- [8. KAIST](#8-kaist)
- [9. MIT](#9-mit)
- [10. ETH](#10-eth)
- [11. Oxford](#11-oxford)

## Indoor Datasets

### (1) 3DMatch

Following [Predator](https://github.com/prs-eth/OverlapPredator.git), training expects the processed 3DMatch training set (subsampled fragments with voxel size of 1.5cm and their ground truth transformation matrices).

The structure should be as follows:

```
datasets/
└── ThreeDMatch/
    ├── train/
    │   ├── 7-scenes-chess/
    │   ├── ...
    │   ├── 3DMatch_train_overlap.pkl
    │   ├── train_3dmatch.txt
    │   └── val_3dmatch.txt
    └── test/
        ├── 3DLoMatch/
        └── 3DMatch/
```

### (2) 3DLoMatch

The loader uses the same fragments for both benchmarks. For each scene, place
`cloud_bin_<id>.ply` in `ThreeDMatch/test/3DMatch/fragments/<scene>/`.
Place `gt.log` and `gt.info` in `ThreeDMatch/test/3DLoMatch/<scene>/` for 3DLoMatch
or `ThreeDMatch/test/3DMatch/gt_result/<scene>/` for 3DMatch.
See [the loader](threedmatch.py) for the eight expected scene names.

### (3) ScanNet++ iPhone

After running the preprocessing script, the structure should be as follows:

```
datasets/
└── Scannetpp_iphone/
    └── test/
        ├── 0a5c013435/
        │   └── iphone/
        │       ├── tsdf/
        │       │   ├── cloud_bin_0.ply
        │       │   └── ...
        │       └── gt.log
        └── ...
```

### (4) ScanNet++ Faro

After running the preprocessing script, the structure should be as follows:

```
datasets/
└── scannetpp/
    └── scannet-plusplus/data/
        ├── 0a5c013435/
        │   └── scans/
        │       ├── gt.log
        │       ├── trans_faro_1800x900_scanner_0.ply
        │       └── ...
        └── ...
```

### (5) TIERS

The original dataset is available at the official [TIERS GitHub repository](https://github.com/TIERS/tiers-lidars-dataset). In our experiments, we only use the indoor sequences from the TIERS dataset.
The structure should be as follows:

```
datasets/
└── TIERS/
    ├── tiers_indoor06/
    │   ├── os0_128/
    │   │   ├── scans/
    │   │   │   ├── 000000.pcd
    │   │   │   └── ...
    │   │   └── poses_kitti.txt
    │   ├── os1_64/
    │   └── vel16/
    ├── tiers_indoor08/
    ├── tiers_indoor09/
    ├── tiers_indoor10/
    └── tiers_indoor11/
```

## Outdoor Datasets

### (6) KITTI

The structure should be as follows:

```
datasets/
└── kitti/
    └── dataset/
        ├── pose/
        │   ├── 00.txt
        │   └── ...
        └── sequences/
            ├── 00/
            └── ...
```

### (7) Waymo Open Dataset

Following [EYOC](https://github.com/liuQuan98/EYOC), training expects the processed WOD dataset.
The structure should be as follows:

```
datasets/
└── WOD/
    └── test/
        └── sequences/
            ├── 2601205676330128831_4880_000_4900_000/
            │   ├── scans/
            │   │   ├── 000000.bin
            │   │   └── ...
            │   └── poses.txt
            └── ...
```

### (8) KAIST

This dataset is derived from the **HeliPR dataset**, using only the **KAIST sequence** for our experiments. The original HeliPR dataset can be downloaded from the [official website](https://sites.google.com/view/heliprdataset).
The structure should be as follows:

```
datasets/
└── helipr_kaist05/
    ├── Aeva/
    │   ├── velodyne/
    │   │   ├── 000000.bin
    │   │   └── ...
    │   ├── calib.txt
    │   └── poses.txt
    ├── Avia/
    └── Ouster/
```

### (9) MIT

This dataset is derived from the Kimera-Multi dataset, using only the **MIT sequence** for our experiments. The original dataset can be downloaded from the [official website](https://github.com/MIT-SPARK/Kimera-Multi).
The structure should be as follows:

```
datasets/
└── kimera-multi/
    └── acl_jackal/
        ├── scans/
        │   ├── 000000.pcd
        │   └── ...
        ├── kimera_multi1_map.pcd
        ├── poses_kitti.txt
        └── poses_tum.txt
```

### (10) ETH

The structure should be as follows:

```
datasets/
└── ETH/
    ├── gazebo_summer/
    ├── gazebo_winter/
    ├── wood_autmn/
    └── wood_summer/
```

### (11) Oxford

This dataset is based on the [Newer College Dataset](https://ori-drs.github.io/newer-college-dataset/). We use selected sequences from the dataset for evaluation.
The structure should be as follows:

```
datasets/
└── newer-college/
    ├── 01_short_experiments/
    │   ├── scans/
    │   │   ├── 000000.pcd
    │   │   └── ...
    │   ├── 01_short_experiments_map.pcd
    │   ├── poses_kitti.txt
    │   └── poses_tum.txt
    ├── 05_quad_with_dynamics/
    └── 07_parkland_mound/
```
