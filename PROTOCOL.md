# SAFE-Reg implementation notes

The [BMVC paper](https://doi.org/10.5244/C.40.83) and [Appendices A and C](https://www.bmva-archive.org.uk/bmvc/2026/assets/supplemental/00366.zip) define the default protocol. The current history includes Eq. (9) in the initial commit. For comparisons with copies downloaded before the history rewrite, the [September snapshot](https://github.com/0xhr/SAFE-Reg/tree/92a5d880b8a92beff296af1ef2f9e8daf4b66e95) (`92a5d88`) used an additional planarity factor in the local reliability score.

## Following a pair through the model

1. [Patch geometry](models/patch_embedder.py) uses ascending eigenvalues of the valid-point covariance. Curvature is the smallest eigenvalue divided by the trace plus epsilon. Planarity is the middle minus the smallest eigenvalue, divided by the largest plus epsilon. Density counts nonzero samples divided by capacity. Residual is the square root of the smallest eigenvalue.
2. [StructRoute](models/BUFFERX.py) shares FPS anchors across scales. The four signed inputs in Eq. (2), in checkpoint order, are curvature difference divided by 0.01, planarity difference, density difference and relative residual difference. All are local minus global. The routing temperature is 1 and the residual coefficient is 0.5. The historical names `oracle_gate` and `oracle_veto` refer to this learned gate. Inference uses no ground-truth poses.
3. **Re-ranking** uses only **three** cues for Eq. (9). Local reliability is clipped positive curvature gain divided by 0.02 (clip after division), times density, divided by (1 + residual / 0.05). Parent aggregation averages the top four children, counting ties separately. The descriptor margin scale is 0.05 and the redundancy reference count is 8.
4. Average the eight highest parent-pair risks (or all available risks). Penalize only global inliers when conflict exceeds 0.20 **and** the relative score gap is below 0.04. The FASC checkpoint sets the sigmoid-bounded penalty to approximately 0.3222, in [0.001, 0.5]. Missing or incompatible stages now raise an error.
5. **3DMatch / 3DLoMatch** use the same 0.10 m mask for ranking and RANSAC input. Each of five poses receives up to 10,000 iterations. Skip candidates with fewer than three inliers and verify each result on all correspondences. Trimmed point-to-plane ICP uses the sample's first voxel size v, radii 3v and 2v, and up to 50 iterations. The separate inherited pose refinisher is disabled. Accept ICP only if fitness stays at least 90% of the original and RMSE stays within 110%. Outdoor benchmarks retain their own matching settings.

## Evaluation

```bash
python test.py --dataset 3DLoMatch --root_dir ../datasets --verbose
python test.py --dataset 3DLoMatch --root_dir ../datasets --structroute_disabled
python test.py --dataset 3DLoMatch --root_dir ../datasets --scale_reliability_disabled
```

The latter two commands switch off individual modules at inference. They do not retrain ablations. Partial runs only measure success under RTE/RRE thresholds. For Table 1 use the **full-run RMSE Recall** averaged over scenes under the official 0.2 m criterion. Results are in `logs/test/<experiment_id>/` and `scene_recall/<experiment_id>/`. The evaluator now counts eligible ground-truth pairs at row zero and rejects duplicate results. Previously a zero sentinel also masked the first row when it was eligible. The first voxelized input is capped at 30,000 points. Seed 123 is applied per benchmark. Parallel sampling and RANSAC can still vary.

## Training on 3DMatch

Start from the [BUFFER-X](https://github.com/MIT-SPARK/BUFFER-X) 3DMatch backbone. Supply the full upstream stage state dictionaries under `snapshot/bufferx/Desc/best.pth` and `snapshot/bufferx/Pose/best.pth` with the original module prefixes. Use fresh experiment names.

```bash
python train.py --dataset 3DMatch --root_dir ../datasets --train_structroute \
  --structroute_backbone_experiment_id bufferx --experiment_id routed
python train.py --dataset 3DMatch --root_dir ../datasets --train_fasc \
  --fasc_backbone_experiment_id routed --experiment_id calibrated
python test.py --dataset 3DLoMatch --root_dir ../datasets --experiment_id 3DMatch/calibrated
```

The first stage jointly updates the descriptor, gate and adapter with 4 × descriptor loss + equivariance loss. The second freezes these modules and the pose network, and learns one scalar via the top-five ranking loss (margin 2). Both use Adam at 0.001, with weight decay 1e-6 and 1e-4 respectively. The older `--train_structroute_only` flag freezes the descriptor and is an ablation. Bare `train.py` trains backbone stages from scratch.

These commands describe the corrected training path. The published checkpoints have not been retrained. CPU tests do not establish CUDA performance or reproduce the benchmark table.
