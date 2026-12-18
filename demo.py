"""Register two point clouds (metres), or run a self-contained CPU example."""

import argparse
from pathlib import Path

import os
import sys

# The macOS PyTorch and Open3D wheels bundle separate OpenMP runtimes.
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import open3d as o3d
import torch

from config import make_cfg
from models.BUFFERX import BufferX
from utils.checkpoints import load_stage
from utils.tools import sphericity_based_voxel_analysis


def example():
    """A floor, two walls and an asymmetric cluster of curved surfaces."""
    rng = np.random.default_rng(123)
    xyz = rng.uniform([0, 0, 0], [3, 2, 1.5], size=(6000, 3))
    for axis in range(3):
        xyz[axis * 1500 : (axis + 1) * 1500, axis] = 0
    for i, center in enumerate([[1, 1, 0.3], [2.1, 0.6, 0.4], [0.4, 1.6, 0.8]]):
        pts = xyz[4500 + 500 * i : 5000 + 500 * i]
        normals = rng.standard_normal(pts.shape)
        pts[:] = center + (0.2 + 0.08 * i) * normals / np.linalg.norm(
            normals, axis=1, keepdims=True
        )
    transform = np.eye(4)
    transform[:3, :3] = o3d.geometry.get_rotation_matrix_from_xyz([0.0, 0.0, 0.18])
    transform[:3, 3] = [0.15, -0.08, 0.02]
    target = xyz @ transform[:3, :3].T + transform[:3, 3]
    return [
        o3d.geometry.PointCloud(o3d.utility.Vector3dVector(x)) for x in (xyz, target)
    ], transform


@torch.no_grad()
def register(clouds, device, anchors, scene="indoor"):
    cfg = make_cfg({"indoor": "3DMatch", "outdoor": "KITTI"}[scene])
    cfg.stage = "test"
    torch.manual_seed(cfg.data.manual_seed)
    np.random.seed(cfg.data.manual_seed)
    o3d.utility.random.seed(cfg.data.manual_seed)
    if any(len(c.points) < 3 or not np.isfinite(c.points).all() for c in clouds):
        raise ValueError("Both clouds need at least three finite points.")
    voxel, _, _ = sphericity_based_voxel_analysis(*clouds)
    points = []
    for cloud in clouds:
        xyz = np.asarray(cloud.voxel_down_sample(voxel).points)
        if len(xyz) > cfg.data.max_numPts:
            xyz = xyz[np.random.choice(len(xyz), cfg.data.max_numPts, replace=False)]
        points.append(torch.tensor(xyz, dtype=torch.float32, device=device))
    count = min(map(len, points))
    if count < 16:
        raise ValueError("Too few points after voxelization. Check cloud units and density.")
    cfg.patch.num_fps = min(count, anchors)
    cfg.patch.num_points_radius_estimate = min(count, cfg.patch.num_points_radius_estimate)
    model = BufferX(cfg)
    for stage in ("Desc", "Pose", "FASC"):
        load_stage(model, Path(__file__).parent / "snapshot/safereg", stage)
    model.to(device).eval()
    pose, _ = model(
        dict(
            src_fds_pcd=points[0],
            tgt_fds_pcd=points[1],
            first_voxel_size=voxel,
            is_aligned_to_global_z=cfg.patch.is_aligned_to_global_z,
        )
    )
    return pose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clouds", nargs="*", help="Source and target PLY/PCD paths, in that order")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--anchors", type=int, help="FPS anchors (CPU: 128 synthetic / 384 real, CUDA: 1500)"
    )
    parser.add_argument(
        "--scene",
        choices=["indoor", "outdoor"],
        default="indoor",
        help="Use outdoor for gravity-aligned LiDAR scans",
    )
    parser.add_argument("--aligned", type=Path, help="Save the transformed source as PLY or PCD")
    parser.add_argument("--output", type=Path, help="Write the 4x4 source-to-target matrix")
    args = parser.parse_args()
    if len(args.clouds) not in (0, 2):
        parser.error("Provide either two clouds or no paths for the synthetic example")
    if args.anchors is not None and args.anchors < 16:
        parser.error("Use at least 16 anchors")
    if not args.clouds and args.scene != "indoor":
        parser.error("The built-in example is indoors. Supply two paths for --scene outdoor.")
    if args.aligned and args.aligned.suffix.lower() not in (".ply", ".pcd"):
        parser.error("--aligned expects a .ply or .pcd file")
    inputs = {Path(path).resolve() for path in args.clouds}
    outputs = [path.resolve() for path in (args.output, args.aligned) if path]
    if inputs.intersection(outputs) or len(outputs) != len(set(outputs)):
        parser.error("Use distinct input, matrix and aligned cloud paths")
    if any(not path.is_file() for path in inputs):
        parser.error("Source and target must both be readable files")
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    elif not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")
    if args.clouds:
        clouds = [o3d.io.read_point_cloud(path) for path in args.clouds]
        truth = None
    else:
        clouds, truth = example()
    default_anchors = 1500 if args.device == "cuda" else (384 if args.clouds else 128)
    pose = register(clouds, args.device, args.anchors or default_anchors, args.scene)
    if not np.isfinite(pose).all():
        raise RuntimeError("The solver returned a non-finite pose. Check the cloud geometry.")
    if np.allclose(pose, np.eye(4)):
        print(
            "Identity estimate: the solver may have found no valid pose. Inspect the overlap.",
            file=sys.stderr,
        )
    print("Source to target (metres):")
    print(np.array2string(pose, precision=6, suppress_small=True))
    if truth is not None:
        print(f"Translation error: {np.linalg.norm(pose[:3, 3] - truth[:3, 3]):.6f} m")
        cosine = (np.trace(pose[:3, :3] @ truth[:3, :3].T) - 1) / 2
        print(f"Rotation error: {np.degrees(np.arccos(np.clip(cosine, -1, 1))):.6f} deg")
    if args.output:
        np.savetxt(args.output, pose)
    if args.aligned:
        aligned = clouds[0].transform(pose)
        if not o3d.io.write_point_cloud(str(args.aligned), aligned):
            raise OSError(f"Could not save {args.aligned}")


if __name__ == "__main__":
    main()
