import argparse
import os
import sys
import logging
import time
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import numpy as np
import open3d as o3d
import copy
from functools import partial
from utils.timer import Timer
from utils.SE3 import compute_rte, compute_rre
from utils.tools import evaluate_registration, read_trajectory, read_trajectory_info, setup_logger
from config import make_cfg
from dataset.dataloader import collate_fn_descriptor
from dataset.dataloader import get_dataloader
from models.BUFFERX import BufferX
from tabulate import tabulate
from tqdm import tqdm


def configure_test_backend(cfg, args, logger):
    profile = args.backend_profile

    if profile == "current":
        logger.info("Test backend profile: current")
        return

    match_cfg = getattr(cfg, "match", None)
    test_cfg = getattr(cfg, "test", None)

    if profile == "baseline":
        if match_cfg is not None:
            if hasattr(match_cfg, "use_sds"):
                match_cfg.use_sds = False
            if hasattr(match_cfg, "multi_hyp_k"):
                match_cfg.multi_hyp_k = 1
            if hasattr(match_cfg, "scoring_dist_th"):
                match_cfg.scoring_dist_th = match_cfg.dist_th
            if hasattr(match_cfg, "multi_ransac_k"):
                match_cfg.multi_ransac_k = 1
            if hasattr(match_cfg, "use_turboreg"):
                match_cfg.use_turboreg = False
        if test_cfg is not None and hasattr(test_cfg, "icp_refine"):
            test_cfg.icp_refine = False
        logger.info("Test backend profile: baseline")
        return

    if profile == "multi_ransac":
        if match_cfg is not None:
            if hasattr(match_cfg, "use_sds"):
                match_cfg.use_sds = False
            if hasattr(match_cfg, "multi_hyp_k"):
                match_cfg.multi_hyp_k = 5
            if hasattr(match_cfg, "scoring_dist_th"):
                match_cfg.scoring_dist_th = match_cfg.dist_th
            if hasattr(match_cfg, "multi_ransac_k"):
                match_cfg.multi_ransac_k = 5
            if hasattr(match_cfg, "use_turboreg"):
                match_cfg.use_turboreg = False
        if test_cfg is not None and hasattr(test_cfg, "icp_refine"):
            test_cfg.icp_refine = True
        logger.info("Test backend profile: multi_ransac")
        return

    raise ValueError(f"Unknown backend profile: {profile}")


def log_backend_settings(cfg, logger):
    parts = [
        f"pose_refine={getattr(cfg.test, 'pose_refine', False)}",
        f"icp_refine={getattr(cfg.test, 'icp_refine', False)}",
        f"use_sds={getattr(cfg.match, 'use_sds', False)}",
        f"multi_hyp_k={getattr(cfg.match, 'multi_hyp_k', 1)}",
        f"multi_ransac_k={getattr(cfg.match, 'multi_ransac_k', 1)}",
        f"use_turboreg={getattr(cfg.match, 'use_turboreg', False)}",
    ]
    logger.info("Backend settings: " + ", ".join(parts))


def configure_oracle_veto(cfg, args, logger):
    oracle_cfg = getattr(getattr(cfg, "test", None), "oracle_veto", None)
    if oracle_cfg is None:
        return

    if getattr(args, "structroute_enabled", False):
        args.oracle_veto_enabled = True
    if getattr(args, "structroute_disabled", False):
        args.oracle_veto_disabled = True

    if args.oracle_veto_enabled:
        oracle_cfg.enabled = True
    if args.oracle_veto_disabled:
        oracle_cfg.enabled = False
    if args.oracle_veto_tau is not None:
        oracle_cfg.tau = float(args.oracle_veto_tau)
    if args.oracle_veto_replace_keys is not None:
        oracle_cfg.replace_keys = list(args.oracle_veto_replace_keys)
    oracle_veto_cues = getattr(args, "oracle_veto_cues", None)
    if oracle_veto_cues is not None:
        oracle_cfg.cues = list(oracle_veto_cues)

    logger.info(
        "StructRoute settings: "
        f"enabled={getattr(oracle_cfg, 'enabled', False)}, "
        f"tau={getattr(oracle_cfg, 'tau', None)}, "
        f"replace_keys={getattr(oracle_cfg, 'replace_keys', None)}, "
        f"cues={getattr(oracle_cfg, 'cues', None)}"
    )


def is_dfat_global_dataset_supported(dataset_name):
    return dataset_name in ("3DMatch", "3DLoMatch", "KITTI")


def configure_dfat_global(cfg, args, logger):
    dfat_cfg = getattr(getattr(cfg, "test", None), "dfat_global", None)
    if dfat_cfg is None:
        return

    if args.dfat_global:
        dfat_cfg.enabled = True
    if args.dfat_global_disabled:
        dfat_cfg.enabled = False
    if args.dfat_cache_root is not None:
        dfat_cfg.cache_root = args.dfat_cache_root
    if args.dfat_global_max_points is not None:
        dfat_cfg.max_points = int(args.dfat_global_max_points)
    if args.dfat_global_strict:
        dfat_cfg.strict = True
    if args.dfat_global_non_strict:
        dfat_cfg.strict = False
    if getattr(args, "dfat_global_keep_native", False):
        dfat_cfg.keep_native_global = True
    if getattr(args, "dfat_global_replace_native", False):
        dfat_cfg.keep_native_global = False
    if getattr(args, "dfat_structure_reliability_disabled", False):
        dfat_cfg.structure_reliability_enabled = False
    if getattr(args, "dfat_structure_reliability", False):
        dfat_cfg.structure_reliability_enabled = True

    if getattr(dfat_cfg, "enabled", False):
        dataset_name = getattr(getattr(cfg, "data", None), "dataset", "")
        if not is_dfat_global_dataset_supported(dataset_name):
            logger.warning(
                "DFAT global cache is not implemented for dataset "
                f"{dataset_name}; testing will keep the native BUFFER-X descriptor path."
            )
        else:
            oracle_cfg = getattr(getattr(cfg, "test", None), "oracle_veto", None)
            if oracle_cfg is not None and getattr(oracle_cfg, "enabled", False):
                logger.info(
                    "DFAT global descriptors and oracle_veto are both enabled; "
                    "oracle_veto will calibrate DFAT structure reliability when the "
                    "native global branch is replaced, or fuse the native branch when kept."
                )

    logger.info(
        "DFAT global settings: "
        f"enabled={getattr(dfat_cfg, 'enabled', False)}, "
        f"cache_root={getattr(dfat_cfg, 'cache_root', None)}, "
        f"max_points={getattr(dfat_cfg, 'max_points', None)}, "
        f"project_dim={getattr(dfat_cfg, 'project_dim', None)}, "
        f"strict={getattr(dfat_cfg, 'strict', None)}, "
        f"keep_native_global={getattr(dfat_cfg, 'keep_native_global', False)}, "
        f"structure_reliability_enabled={getattr(dfat_cfg, 'structure_reliability_enabled', True)}"
    )


def filter_stage_state_dict(state_dict, stage):
    valid_keys = [stage]
    if stage == "Desc":
        valid_keys.extend(["oracle_gate", "desc_adapter"])
    return {k: v for k, v in state_dict.items() if any(s in k for s in valid_keys)}


def assert_gate_desc_loaded(filtered_dict, model_path):
    has_gate = any("oracle_gate" in k for k in filtered_dict)
    assert has_gate, f"GateDesc checkpoint is missing oracle_gate weights: {model_path}"


def configure_scale_reliability(cfg, args, logger):
    scale_cfg = getattr(cfg, "scale_reliability", None)
    if scale_cfg is None:
        return

    if args.scale_reliability:
        scale_cfg.enabled = True
    if args.scale_reliability_disabled:
        scale_cfg.enabled = False
    if args.scale_reliability_mode is not None:
        scale_cfg.mode = str(args.scale_reliability_mode)
    if args.scale_reliability_q_max is not None:
        scale_cfg.Q_max = float(args.scale_reliability_q_max)
    if args.scale_reliability_tau_rho is not None:
        scale_cfg.tau_rho = float(args.scale_reliability_tau_rho)
    if args.scale_reliability_tau_hf is not None:
        scale_cfg.tau_hf = float(args.scale_reliability_tau_hf)
    if args.scale_reliability_lambda_scale is not None:
        scale_cfg.lambda_scale = float(args.scale_reliability_lambda_scale)
    if args.scale_reliability_gamma_scale is not None:
        scale_cfg.gamma_scale = float(args.scale_reliability_gamma_scale)
    if args.scale_reliability_beta_scale is not None:
        scale_cfg.beta_scale = float(args.scale_reliability_beta_scale)
    if args.scale_reliability_eta_scale is not None:
        scale_cfg.eta_scale = float(args.scale_reliability_eta_scale)
    if args.scale_reliability_temperature is not None:
        scale_cfg.temperature = float(args.scale_reliability_temperature)
    if args.scale_reliability_global_min_weight is not None:
        scale_cfg.global_min_weight = float(args.scale_reliability_global_min_weight)
    if args.scale_reliability_local_max_boost is not None:
        scale_cfg.local_max_boost = float(args.scale_reliability_local_max_boost)
    if args.scale_reliability_local_max_weight is not None:
        scale_cfg.local_max_weight = float(args.scale_reliability_local_max_weight)
    if args.scale_reliability_alpha_max is not None:
        scale_cfg.alpha_max = float(args.scale_reliability_alpha_max)
    if args.scale_reliability_penalty_alpha is not None:
        scale_cfg.penalty_alpha = float(args.scale_reliability_penalty_alpha)
    if args.scale_reliability_gate_topk is not None:
        scale_cfg.gate_topk = int(args.scale_reliability_gate_topk)
    if args.scale_reliability_tau_C is not None:
        scale_cfg.tau_C = float(args.scale_reliability_tau_C)
    if args.scale_reliability_tau_M is not None:
        scale_cfg.tau_M = float(args.scale_reliability_tau_M)
    if args.scale_reliability_tau_margin is not None:
        scale_cfg.tau_margin = float(args.scale_reliability_tau_margin)
    if args.scale_reliability_tau_count is not None:
        scale_cfg.tau_count = float(args.scale_reliability_tau_count)
    if getattr(args, "scale_reliability_cues", None) is not None:
        cues = set(args.scale_reliability_cues)
        scale_cfg.use_curvature = "curvature" in cues
        scale_cfg.use_planarity = "planarity" in cues
        scale_cfg.use_density = "density" in cues
        scale_cfg.use_residual = "residual" in cues

    logger.info(
        "Scale reliability settings: "
        f"enabled={getattr(scale_cfg, 'enabled', False)}, "
        f"mode={getattr(scale_cfg, 'mode', None)}, "
        f"use_test_time={getattr(scale_cfg, 'use_test_time', None)}, "
        f"Q_max={getattr(scale_cfg, 'Q_max', None)}, "
        f"tau_rho={getattr(scale_cfg, 'tau_rho', None)}, "
        f"tau_hf={getattr(scale_cfg, 'tau_hf', None)}, "
        f"lambda_scale={getattr(scale_cfg, 'lambda_scale', None)}, "
        f"gamma_scale={getattr(scale_cfg, 'gamma_scale', None)}, "
        f"beta_scale={getattr(scale_cfg, 'beta_scale', None)}, "
        f"eta_scale={getattr(scale_cfg, 'eta_scale', None)}, "
        f"temperature={getattr(scale_cfg, 'temperature', None)}, "
        f"global_min_weight={getattr(scale_cfg, 'global_min_weight', None)}, "
        f"local_max_boost={getattr(scale_cfg, 'local_max_boost', None)}, "
        f"local_max_weight={getattr(scale_cfg, 'local_max_weight', None)}, "
        f"use_q_hf={getattr(scale_cfg, 'use_q_hf', None)}, "
        f"use_q_amb={getattr(scale_cfg, 'use_q_amb', None)}, "
        f"cues={{'curvature': {getattr(scale_cfg, 'use_curvature', True)}, "
        f"'planarity': {getattr(scale_cfg, 'use_planarity', False)}, "
        f"'density': {getattr(scale_cfg, 'use_density', True)}, "
        f"'residual': {getattr(scale_cfg, 'use_residual', True)}}}, "
        f"use_parent_budget={getattr(scale_cfg, 'use_parent_budget', None)}, "
        f"alpha_max={getattr(scale_cfg, 'alpha_max', None)}, "
        f"penalty_alpha={getattr(scale_cfg, 'penalty_alpha', None)}, "
        f"gate_topk={getattr(scale_cfg, 'gate_topk', None)}, "
        f"tau_C={getattr(scale_cfg, 'tau_C', None)}, "
        f"tau_M={getattr(scale_cfg, 'tau_M', None)}"
    )


def log_scale_role_mapping(cfg, logger):
    active_scale_indices = getattr(getattr(cfg, "test", None), "scale_indices", None)
    if active_scale_indices is None:
        active_scale_indices = list(range(cfg.patch.num_scales))
    else:
        active_scale_indices = sorted(set(int(idx) for idx in active_scale_indices))
    role_parts = [f"global={active_scale_indices[0]}"]
    if len(active_scale_indices) > 2:
        role_parts.append(f"middle={active_scale_indices[1]}")
    role_parts.append(f"local={active_scale_indices[-1]}")
    logger.info("Scale role mapping: " + ", ".join(role_parts))


# 辅助可视化函数
def draw_registration_result_blocking(source, target, transformation, window_name="Registration Result"):
    """
    可视化点云配准结果（阻塞式，带保存功能）
    
    Args:
        source: Open3D PointCloud对象（源点云）
        target: Open3D PointCloud对象（目标点云）
        transformation: 4x4变换矩阵
        window_name: 窗口标题
    
    Returns:
        tuple: (transformed_source, target) 用于保存
    """
    source_temp = copy.deepcopy(source)
    target_temp = copy.deepcopy(target)
    source_temp.paint_uniform_color([1, 0.706, 0])    # 橙色
    target_temp.paint_uniform_color([0, 0.651, 0.929]) # 蓝色
    source_temp.transform(transformation)
    
    # 阻塞式可视化（用户可以关闭窗口继续）
    o3d.visualization.draw_geometries(
        [source_temp, target_temp],
        window_name=window_name,
        width=1024,
        height=768
    )
    
    return source_temp, target_temp


def draw_registration_result_with_keys(source, target, keys, transformation):
    """
    可视化点云配准结果，带关键点显示
    
    Args:
        source: Open3D PointCloud对象
        target: Open3D PointCloud对象
        keys: 关键点坐标 (N, 3)
        transformation: 4x4变换矩阵
    """
    keys_pc = o3d.geometry.PointCloud()
    keys_pc.points = o3d.utility.Vector3dVector(keys)
    source_temp = copy.deepcopy(source)
    target_temp = copy.deepcopy(target)
    source_temp.paint_uniform_color([1, 0.706, 0])
    target_temp.paint_uniform_color([0, 0.651, 0.929])
    keys_pc.paint_uniform_color([1, 0, 0])  # 红色关键点
    source_temp.transform(transformation)
    o3d.visualization.draw_geometries([keys_pc, source_temp, target_temp],
                                      window_name="Registration with Keypoints")


def setup_dual_logger(log_file, name="test"):
    """设置双输出 logger：同时输出到文件和控制台"""
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    # 文件 handler
    fh = logging.FileHandler(log_file, mode="a")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)

    # 控制台 handler（这样后台也能看到）
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(ch)

    return logger


def move_to_cuda(data):
    if torch.is_tensor(data):
        return data.cuda()
    if isinstance(data, dict):
        return {key: move_to_cuda(value) for key, value in data.items()}
    if isinstance(data, list):
        return [move_to_cuda(value) for value in data]
    if isinstance(data, tuple):
        return tuple(move_to_cuda(value) for value in data)
    return data

def evaluate_existing_logs(cfg, experiment_id, dataset_name, timestr, logger):
    if cfg.data.dataset == "3DMatch":
        if cfg.data.benchmark == "3DMatch":
            gtpath = cfg.data.root / "test" / cfg.data.benchmark / "gt_result"
        elif cfg.data.benchmark == "3DLoMatch":
            gtpath = cfg.data.root / "test" / cfg.data.benchmark
        scenes = sorted(os.listdir(gtpath))
        scene_names = [os.path.join(gtpath, ele) for ele in scenes]
        rmse_recall = []

        scene_recall_path = f"scene_recall/{experiment_id}/{timestr}.txt"
        os.makedirs(f"scene_recall/{experiment_id}", exist_ok=True)
        with open(scene_recall_path, "w") as f:
            for idx, scene in enumerate(scene_names):
                gt_pairs, gt_traj = read_trajectory(os.path.join(scene, "gt.log"))
                n_fragments, gt_traj_cov = read_trajectory_info(os.path.join(scene, "gt.info"))

                est_path = os.path.join(
                    f"logs/log_{cfg.data.benchmark}", scenes[idx], f"{timestr}.log"
                )
                est_pairs, est_traj = read_trajectory(est_path)
                temp_precision, temp_recall, c_flag, errors = evaluate_registration(
                    n_fragments, est_traj, est_pairs, gt_pairs, gt_traj, gt_traj_cov
                )
                rmse_recall.append(temp_recall)
                f.write(f"{scene}\t{temp_recall:.8f}\n")

        rmse_recall = np.array(rmse_recall).mean()
        logger.info(f"RMSE Recall (3DMatch Evaluation): {rmse_recall:.8f}")
        return rmse_recall
    return None

def run(args, timestr, experiment_id, dataset_name):
    log_file = f"logs/test/{experiment_id}/{dataset_name}_{timestr}.log"
    failed_log_file = f"logs/test/{experiment_id}/{dataset_name}_{timestr}_failed.md"
    os.makedirs(f"logs/test/{experiment_id}", exist_ok=True)
    logger = setup_dual_logger(log_file, name=f"test_{dataset_name}")
    logger.info(f"========== Start testing on {dataset_name} ==========")
    logger.info(f"Experiment ID: {experiment_id}")
    logger.info(f"Log file: {log_file}")
    logger.info(f"Failed samples log: {failed_log_file}")
    
    # 用于记录失败样本
    failed_samples = []
    visualized_count = 0  # 记录已可视化的失败案例数量
    
    # 诊断数据导出目录（如果启用）
    diag_dir = None
    if args.dump_intermediate:
        from utils.test_diagnostic import extract_buffer_x_intermediate_results, export_diagnostic_sample
        diag_dir = f"diagnostics/{dataset_name}_{timestr}"
        os.makedirs(diag_dir, exist_ok=True)
        logger.info(f"Diagnostic data will be saved to {diag_dir}")

    # Load dataset-specific config
    cfg = make_cfg(dataset_name, args.root_dir)
    cfg[cfg.data.dataset] = cfg.copy()
    cfg.stage = "test"
    if args.scale_indices is not None:
        cfg.test.scale_indices = args.scale_indices
    if args.num_workers_override is not None:
        cfg.train.num_workers = int(args.num_workers_override)

    configure_test_backend(cfg, args, logger)

    # Set TurboReg from command line argument
    if args.use_turboreg:
        cfg.match.use_turboreg = True
        logger.info("TurboReg GPU registration enabled (--use_turboreg)")

    configure_oracle_veto(cfg, args, logger)
    configure_dfat_global(cfg, args, logger)
    configure_scale_reliability(cfg, args, logger)
    log_backend_settings(cfg, logger)
    log_scale_role_mapping(cfg, logger)

    if getattr(args, "eval_existing_logs_only", False):
        logger.info("Evaluation mode: existing logs only")
        recall = evaluate_existing_logs(cfg, experiment_id, dataset_name, timestr, logger)
        logger.info(f"\n---------------Results for {dataset_name}---------------")
        logger.info("Recall: skipped (existing logs only)")
        logger.info("RTE: skipped (existing logs only)")
        logger.info("RRE: skipped (existing logs only)")
        return recall, 0.0, 0.0, 0.0, 0.0

    # Initialize model
    # TODO(hlim): If `cfg` specifies a different model, the model can be changed.
    # We might need an option to fix the model across all scenes.
    model = BufferX(cfg)
    # Load model weights
    load_stages = list(cfg.train.all_stage)
    fasc_model_path = f"snapshot/{experiment_id}/FASC/best.pth"
    if (
        getattr(cfg.scale_reliability, "enabled", False)
        and getattr(cfg.scale_reliability, "mode", None) == "fasc"
        and os.path.exists(fasc_model_path)
    ):
        load_stages.append("FASC")
    for stage in load_stages:
        model_path = f"snapshot/{experiment_id}/{stage}/best.pth"
        state_dict = torch.load(model_path, map_location="cuda")
        new_dict = filter_stage_state_dict(state_dict, stage)
        if stage == "Desc" and getattr(cfg.test.oracle_veto, "enabled", False):
            assert_gate_desc_loaded(new_dict, model_path)
        model.load_state_dict(new_dict, strict=False)
        logger.info(f"Loaded {stage} model from {model_path}")

    # Model Parameter Info
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total number of trainable parameters: {total_params / 1e6:.2f}M")

    model = model.cuda()
    if args.data_parallel:
        model = nn.DataParallel(model, device_ids=[0])
    model.eval()

    # Load test dataset
    load_dataset = "3DMatch" if dataset_name == "3DLoMatch" else dataset_name
    test_loader = get_dataloader(
        dataset=load_dataset,
        split="test",
        config=cfg,
        shuffle=False,
        num_workers=cfg.train.num_workers,
    )

    selected_sample_indices = None
    if args.sample_indices:
        selected_sample_indices = sorted(set(int(i) for i in args.sample_indices))
        dataset_len = len(test_loader.dataset)
        selected_sample_indices = [i for i in selected_sample_indices if i < dataset_len]
        if len(selected_sample_indices) == 0:
            raise ValueError("No selected sample indices remain after filtering by dataset length")
        test_loader = DataLoader(
            dataset=Subset(test_loader.dataset, selected_sample_indices),
            batch_size=cfg.train.batch_size,
            shuffle=False,
            num_workers=cfg.train.num_workers,
            collate_fn=partial(collate_fn_descriptor, config=cfg),
            drop_last=False,
        )

    logger.info(f"Test set size: {len(test_loader.dataset)}")
    logger.info(f"Number of batches: {len(test_loader)}")
    if args.scale_indices is None:
        logger.info("Active scales: all")
    else:
        logger.info(f"Active scales: {args.scale_indices}")
    if args.max_samples is not None:
        logger.info(f"Will test only first {min(len(test_loader), args.max_samples)} samples")
    if selected_sample_indices is not None:
        logger.info(f"Selected sample indices: {selected_sample_indices}")
    sample_metrics_path = None
    sample_metrics_fp = None
    if args.save_sample_metrics:
        sample_metrics_path = f"logs/test/{experiment_id}/{dataset_name}_{timestr}_sample_metrics.jsonl"
        sample_metrics_fp = open(sample_metrics_path, "w", encoding="utf-8")
        logger.info(f"Sample metrics will be saved to {sample_metrics_path}")
    data_timer, model_timer = Timer(), Timer()

    # Run test
    overall_time = None
    with torch.no_grad():
        states = []
        total_batches = len(test_loader)
        loop_limit = total_batches
        if args.max_samples is not None:
            loop_limit = min(loop_limit, args.max_samples)
            logger.info(f"Limiting traversal to first {loop_limit} samples (--max_samples)")
        if selected_sample_indices is not None:
            num_batch = len(selected_sample_indices)
            selected_sample_index_set = None
        else:
            num_batch = loop_limit
            selected_sample_index_set = None
        data_iter = iter(test_loader)
        logger.info(f"Starting inference loop...")

        processed_count = 0
        for i in range(loop_limit):
            data_timer.tic()
            data_source = next(data_iter)
            data_timer.toc()
            original_sample_index = (
                selected_sample_indices[i]
                if selected_sample_indices is not None
                else i
            )
            data_source = move_to_cuda(data_source)

            model_timer.tic()
            
            # === NEW: Support diagnostic mode (v3.0) ===
            need_diagnostics = args.dump_intermediate or (sample_metrics_fp is not None)
            if need_diagnostics:
                # Ensure data is on CUDA (pointnet2_ops requires GPU)
                data_source['src_fds_pcd'] = data_source['src_fds_pcd'].cuda()
                data_source['tgt_fds_pcd'] = data_source['tgt_fds_pcd'].cuda()
                
                # Request diagnostic pack from model
                result = model.module.forward(data_source, return_diagnostics=True) if hasattr(model, 'module') else model(data_source, return_diagnostics=True)
                
                if isinstance(result, dict):
                    # Diagnostic pack returned
                    trans_est = result['trans_est']
                    times = result['times']
                    diagnostic_pack = result
                else:
                    # Fallback to legacy tuple
                    trans_est, times = result
                    diagnostic_pack = None
            else:
                trans_est, times = model(data_source)
                diagnostic_pack = None
            
            model_timer.toc()

            trans_est = trans_est if trans_est is not None else np.eye(4)

            if cfg.data.dataset == "3DMatch":
                scene = data_source["src_id"].split("/")[-2]
                src_id = data_source["src_id"].split("/")[-1].split("_")[-1]
                tgt_id = data_source["tgt_id"].split("/")[-1].split("_")[-1]
                logpath = f"logs/log_{cfg.data.benchmark}/{scene}"
                if not os.path.exists(logpath):
                    os.makedirs(logpath)
                # write the transformation matrix into .log file for evaluation.
                with open(os.path.join(logpath, f"{timestr}.log"), "a+") as f:
                    trans = np.linalg.inv(trans_est)
                    s1 = f"{src_id}\t {tgt_id}\t  1\n"
                    f.write(s1)
                    f.write(f"{trans[0, 0]}\t {trans[0, 1]}\t {trans[0, 2]}\t {trans[0, 3]}\t \n")
                    f.write(f"{trans[1, 0]}\t {trans[1, 1]}\t {trans[1, 2]}\t {trans[1, 3]}\t \n")
                    f.write(f"{trans[2, 0]}\t {trans[2, 1]}\t {trans[2, 2]}\t {trans[2, 3]}\t \n")
                    f.write(f"{trans[3, 0]}\t {trans[3, 1]}\t {trans[3, 2]}\t {trans[3, 3]}\t \n")

            ####### Evaluation #######
            rte_thresh, rre_thresh = cfg.test.rte_thresh, cfg.test.rre_thresh
            trans = data_source["relt_pose"].cpu().numpy()
            rte = compute_rte(trans_est, trans)
            rre = compute_rre(trans_est, trans)
            is_success = rte < rte_thresh and rre < rre_thresh
            states.append([is_success, rte, rre])
            if sample_metrics_fp is not None:
                sample_metrics = {
                    "sample_index": int(original_sample_index),
                    "dataset": dataset_name,
                    "src_id": data_source.get("src_id"),
                    "tgt_id": data_source.get("tgt_id"),
                    "success": bool(is_success),
                    "rte": float(rte),
                    "rre": float(rre),
                    "active_scales": list(args.scale_indices) if args.scale_indices is not None else None,
                    "backend_profile": args.backend_profile,
                }
                if diagnostic_pack is not None:
                    scale_debug = diagnostic_pack.get("scale_debug", [])
                    sample_metrics["scale_debug"] = scale_debug
                    sample_metrics["best_hypothesis_idx"] = diagnostic_pack["hypotheses"].get(
                        "best_hypothesis_idx"
                    )
                    sample_metrics["raw_best_hypothesis_idx"] = diagnostic_pack["hypotheses"].get(
                        "raw_best_hypothesis_idx"
                    )
                    scale_rel_info = diagnostic_pack.get("scale_reliability")
                    if isinstance(scale_rel_info, dict):
                        sample_metrics["Q_mean"] = scale_rel_info.get("q_mean")
                        sample_metrics["Q_std"] = scale_rel_info.get("q_std")
                        sample_metrics["Q_max"] = scale_rel_info.get("q_max")
                        sample_metrics["Q_hf_mean"] = scale_rel_info.get("Q_hf_mean")
                        sample_metrics["Q_hf_std"] = scale_rel_info.get("Q_hf_std")
                        sample_metrics["Q_hf_max"] = scale_rel_info.get("Q_hf_max")
                        sample_metrics["Q_amb_mean"] = scale_rel_info.get("Q_amb_mean")
                        sample_metrics["Q_amb_std"] = scale_rel_info.get("Q_amb_std")
                        sample_metrics["Q_amb_max"] = scale_rel_info.get("Q_amb_max")
                        sample_metrics["pi_l_mean"] = scale_rel_info.get("pi_l_mean")
                        sample_metrics["pi_m_mean"] = scale_rel_info.get("pi_m_mean")
                        sample_metrics["pi_g_mean"] = scale_rel_info.get("pi_g_mean")
                        sample_metrics["parent_vote_mass_before_mean"] = scale_rel_info.get(
                            "parent_vote_mass_before_mean"
                        )
                        sample_metrics["parent_vote_mass_after_mean"] = scale_rel_info.get(
                            "parent_vote_mass_after_mean"
                        )
                        sample_metrics["top_hypothesis_score_before_weighting"] = scale_rel_info.get(
                            "top_hypothesis_score_before_weighting"
                        )
                        sample_metrics["top_hypothesis_score_after_weighting"] = scale_rel_info.get(
                            "top_hypothesis_score_after_weighting"
                        )
                        sample_metrics["top_hypothesis_score_base"] = scale_rel_info.get(
                            "top_hypothesis_score_base"
                        )
                        sample_metrics["top_hypothesis_safe_fasc_penalty"] = scale_rel_info.get(
                            "top_hypothesis_safe_fasc_penalty"
                        )
                        sample_metrics["safe_fasc_gate"] = scale_rel_info.get("safe_fasc_gate")
                        sample_metrics["safe_fasc_conflict_C"] = scale_rel_info.get(
                            "safe_fasc_conflict_C"
                        )
                        sample_metrics["safe_fasc_margin_M"] = scale_rel_info.get(
                            "safe_fasc_margin_M"
                        )
                        sample_metrics["safe_fasc_num_parent_pairs"] = scale_rel_info.get(
                            "safe_fasc_num_parent_pairs"
                        )
                        sample_metrics["risk_active_ratio"] = scale_rel_info.get(
                            "risk_active_ratio"
                        )
                        sample_metrics["selected_hypothesis_changed"] = int(
                            diagnostic_pack["hypotheses"].get("best_hypothesis_idx")
                            != diagnostic_pack["hypotheses"].get("raw_best_hypothesis_idx")
                        )
                        sample_metrics["selected_hypothesis_changed_ratio"] = float(
                            sample_metrics["selected_hypothesis_changed"]
                        )
                    gate_means = []
                    gate_active = []
                    for scale_info in scale_debug:
                        scale_idx = scale_info.get("requested_scale_idx")
                        if scale_idx is not None:
                            sample_metrics[f"scale{int(scale_idx)}_num_mutual_matches"] = scale_info.get(
                                "num_mutual_matches"
                            )
                        gate_info = scale_info.get("oracle_veto_count")
                        if isinstance(gate_info, dict):
                            if gate_info.get("src_gate_mean") is not None:
                                gate_means.append(float(gate_info["src_gate_mean"]))
                            if gate_info.get("tgt_gate_mean") is not None:
                                gate_means.append(float(gate_info["tgt_gate_mean"]))
                            if gate_info.get("src_gate_active") is not None:
                                gate_active.append(int(gate_info["src_gate_active"]))
                            if gate_info.get("tgt_gate_active") is not None:
                                gate_active.append(int(gate_info["tgt_gate_active"]))
                        rel_info = scale_info.get("scale_reliability")
                        if isinstance(rel_info, dict):
                            if scale_info.get("scale_role") == "global":
                                sample_metrics["global_weight_mean"] = rel_info.get("weight_mean")
                                sample_metrics["global_weight_min"] = rel_info.get("weight_min")
                            elif scale_info.get("scale_role") == "local":
                                sample_metrics["local_weight_mean"] = rel_info.get("weight_mean")
                    sample_metrics["gate_mean"] = (
                        float(np.mean(gate_means)) if len(gate_means) > 0 else None
                    )
                    sample_metrics["gate_active"] = (
                        int(sum(gate_active)) if len(gate_active) > 0 else None
                    )
                sample_metrics_fp.write(json.dumps(sample_metrics, ensure_ascii=True) + "\n")

            # 记录失败样本（保存点云数据用于后续可视化）
            if not is_success:
                src_path = data_source.get("src_id", data_source.get("src_path", f"sample_{original_sample_index}_src"))
                tgt_path = data_source.get("tgt_id", data_source.get("tgt_path", f"sample_{original_sample_index}_tgt"))
                
                # 保存失败样本的所有必要信息
                failure_info = {
                    "index": original_sample_index,
                    "src": src_path,
                    "tgt": tgt_path,
                    "rte": rte,
                    "rre": rre,
                    "rte_thresh": rte_thresh,
                    "rre_thresh": rre_thresh,
                    "trans_est": trans_est.copy(),
                    "trans_gt": trans.copy(),
                }
                
                # 如果启用可视化，保存点云数据
                if args.visualize:
                    src_pcd_tensor = data_source["src_fds_pcd"]
                    tgt_pcd_tensor = data_source["tgt_fds_pcd"]
                    
                    if src_pcd_tensor.dim() == 3:
                        failure_info["src_pcd"] = src_pcd_tensor.squeeze(0).cpu().numpy()
                        failure_info["tgt_pcd"] = tgt_pcd_tensor.squeeze(0).cpu().numpy()
                    else:
                        failure_info["src_pcd"] = src_pcd_tensor.cpu().numpy()
                        failure_info["tgt_pcd"] = tgt_pcd_tensor.cpu().numpy()
                
                failed_samples.append(failure_info)
                
                if args.verbose:
                    logger.info(f"{original_sample_index}th fragment failed, RRE: {rre:.4f}, RTE: {rte:.4f}")

            # 导出诊断数据（如果启用）
            if args.dump_intermediate and diag_dir is not None:
                try:
                    # === NEW: Use diagnostic_pack if available (v3.0) ===
                    if diagnostic_pack is not None:
                        export_diagnostic_sample(
                            original_sample_index, data_source, trans_est, None, diag_dir, dataset_name, 
                            diagnostic_pack=diagnostic_pack
                        )
                    else:
                        # Legacy path (v1.0/v2.0)
                        intermediate = extract_buffer_x_intermediate_results(model, data_source, cfg)
                        export_diagnostic_sample(original_sample_index, data_source, trans_est, intermediate, diag_dir, dataset_name)
                except Exception as e:
                    import traceback
                    logger.warning(f"Failed to export diagnostic for sample {original_sample_index}: {e}")
                    logger.warning(traceback.format_exc())
            
            curr_time = np.array([data_timer.diff, model_timer.diff, *times])
            if overall_time is None:
                overall_time = curr_time
            else:
                overall_time += curr_time
            torch.cuda.empty_cache()
            processed_count += 1
            if selected_sample_index_set is not None and processed_count >= num_batch:
                logger.info("Selected sample indices completed; stopping traversal.")
                break

            # 每10次迭代输出一次进度（不管是否 verbose）
            if processed_count % 10 == 0 or processed_count == 1 or processed_count == num_batch:
                temp_states = np.array(states)
                temp_recall = temp_states[:, 0].sum() / temp_states.shape[0]
                success_mask = temp_states[:, 0] == 1
                temp_te = temp_states[success_mask, 1].mean() if success_mask.sum() > 0 else 0
                temp_re = temp_states[success_mask, 2].mean() if success_mask.sum() > 0 else 0

                progress_pct = processed_count / num_batch * 100
                log_prefix = f"[{processed_count}/{num_batch}] ({progress_pct:.1f}%)"
                log_metrics = f"Recall: {temp_recall:.4f} RTE: {temp_te:.4f} RRE: {temp_re:.4f}"
                log_timing = f"Data: {data_timer.diff:.3f}s Model: {model_timer.diff:.3f}s"

                logger.info(f"{log_prefix} {log_metrics} | {log_timing}")

            # 详细模式下，每100次迭代输出更多信息
            if (processed_count % 100 == 0 or processed_count == num_batch) and args.verbose:
                logger.info(f"    -> Success count: {int(temp_states[:, 0].sum())}/{len(temp_states)}")

        if sample_metrics_fp is not None:
            sample_metrics_fp.close()

    # 测试结束后统一可视化失败案例
    if args.visualize and len(failed_samples) > 0:
        logger.info(f"\n{'='*70}")
        logger.info(f"Testing completed. Found {len(failed_samples)} failure cases.")
        logger.info(f"Starting visualization...")
        logger.info(f"{'='*70}\n")
        
        # 随机选择起始点，然后连续显示
        visualize_count = min(len(failed_samples), args.max_visualize) if args.max_visualize else len(failed_samples)
        start_idx = np.random.randint(0, max(1, len(failed_samples) - visualize_count + 1))
        logger.info(f"Randomly selected start index: {start_idx} (will show {visualize_count} cases)\n")
        
        for idx, failure in enumerate(failed_samples[start_idx:start_idx + visualize_count]):
            try:
                i = failure["index"]
                rte = failure["rte"]
                rre = failure["rre"]
                src_path = failure["src"]
                tgt_path = failure["tgt"]
                trans_est = failure["trans_est"]
                trans_gt = failure["trans_gt"]
                src_pcd_np = failure["src_pcd"]
                tgt_pcd_np = failure["tgt_pcd"]
                
                # 转换为Open3D点云
                src_pcd = o3d.geometry.PointCloud()
                src_pcd.points = o3d.utility.Vector3dVector(src_pcd_np)
                tgt_pcd = o3d.geometry.PointCloud()
                tgt_pcd.points = o3d.utility.Vector3dVector(tgt_pcd_np)
                
                logger.info(f"\n[{idx+1}/{visualize_count}] Visualizing failure case (Sample {i})")
                logger.info(f"  RTE: {rte:.4f} | RRE: {rre:.4f}")
                
                # 先显示GT，再显示估计结果
                gt_title = f"[{idx+1}/{visualize_count}] Ground Truth - Sample {i}"
                draw_registration_result_blocking(src_pcd, tgt_pcd, trans_gt, window_name=gt_title)
                
                est_title = f"[{idx+1}/{visualize_count}] FAILED Estimation - Sample {i} | RTE:{rte:.3f} RRE:{rre:.2f}"
                draw_registration_result_blocking(src_pcd, tgt_pcd, trans_est, window_name=est_title)
                
                logger.info(f"  ✓ Completed")
                
            except Exception as e:
                logger.warning(f"Failed to visualize sample {failure['index']}: {e}")
        
        logger.info(f"\nVisualization completed.\n")
    
    # 写入失败样本日志
    logger.info(f"Writing {len(failed_samples)} failed samples to {failed_log_file}")
    with open(failed_log_file, "w", encoding="utf-8") as f:
        f.write(f"# Failed Samples Report\n\n")
        f.write(f"- **Dataset**: {dataset_name}\n")
        f.write(f"- **Experiment ID**: {experiment_id}\n")
        f.write(f"- **Time**: {timestr}\n")
        f.write(f"- **Total samples**: {num_batch}\n")
        f.write(f"- **Failed samples**: {len(failed_samples)}\n")
        f.write(f"- **Success rate**: {(num_batch - len(failed_samples)) / num_batch * 100:.2f}%\n\n")
        f.write(f"## Thresholds\n\n")
        if failed_samples:
            f.write(f"- RTE threshold: {failed_samples[0]['rte_thresh']}\n")
            f.write(f"- RRE threshold: {failed_samples[0]['rre_thresh']}\n\n")
        f.write(f"## Failed Sample List\n\n")
        f.write(f"| Index | RTE | RRE | Source Path | Target Path |\n")
        f.write(f"|-------|-----|-----|-------------|-------------|\n")
        for sample in failed_samples:
            f.write(f"| {sample['index']} | {sample['rte']:.4f} | {sample['rre']:.4f} | `{sample['src']}` | `{sample['tgt']}` |\n")
        f.write(f"\n---\n")
        f.write(f"\n## Summary by Error Type\n\n")
        rte_only_fail = sum(1 for s in failed_samples if s['rte'] >= s['rte_thresh'] and s['rre'] < s['rre_thresh'])
        rre_only_fail = sum(1 for s in failed_samples if s['rre'] >= s['rre_thresh'] and s['rte'] < s['rte_thresh'])
        both_fail = sum(1 for s in failed_samples if s['rte'] >= s['rte_thresh'] and s['rre'] >= s['rre_thresh'])
        f.write(f"- RTE only failed: {rte_only_fail}\n")
        f.write(f"- RRE only failed: {rre_only_fail}\n")
        f.write(f"- Both failed: {both_fail}\n")

    states = np.array(states)
    recall = states[:, 0].sum() / states.shape[0]
    rte_mean = states[states[:, 0] == 1, 1].mean()
    rre_mean = states[states[:, 0] == 1, 2].mean()

    # 3DMatch RMSE评估（只在完整测试时执行，使用--max_samples时跳过）
    rmse_recall = None
    if cfg.data.dataset == "3DMatch" and args.max_samples is None and args.sample_indices is None:
        rmse_recall = evaluate_existing_logs(cfg, experiment_id, dataset_name, timestr, logger)

    # logger.info summary
    logger.info(f"\n---------------Results for {dataset_name}---------------")
    logger.info(f"Recall: {recall:.8f}")
    if cfg.data.dataset == "3DMatch":
        if rmse_recall is not None:
            logger.info(f"RMSE Recall (3DMatch Evaluation): {np.array(rmse_recall).mean():.8f}")
            recall = np.array(rmse_recall).mean()
        else:
            logger.info(f"RMSE Recall: Skipped (using --max_samples, partial test)")
    logger.info(f"RTE: {rte_mean * 100:.8f}")
    logger.info(f"RRE: {rre_mean:.8f}")

    average_times = overall_time / num_batch
    logger.info(f"Average data_time: {average_times[0]:.4f}s ")
    logger.info(f"Average model_time: {average_times[1]:.4f}s ")
    if sample_metrics_path is not None:
        logger.info(f"Sample metrics saved to {sample_metrics_path}")

    return recall, rte_mean, rre_mean, average_times[0], average_times[1]


if __name__ == "__main__":
    # Argument parser
    parser = argparse.ArgumentParser(
        description="Generalized Testing Script for Registration Models"
    )
    parser.add_argument(
        "--root_dir", type=str, default="../datasets", help="Root directory for all datasets"
    )

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        nargs="+",
        choices=[
            "3DMatch",
            "3DLoMatch",
            "Scannetpp_iphone",
            "Scannetpp_faro",
            "TIERS",
            "KITTI",
            "WOD",
            "MIT",
            "KAIST",
            "ETH",
            "Oxford",
        ],
        help="Dataset to test on",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="If set, print detailed progress messages during testing",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum number of samples to test (default: test all samples)",
    )
    parser.add_argument(
        "--experiment_id",
        type=str,
        default=None,
        help="Optional experiment ID (default: uses config.test.experiment_id)",
    )
    parser.add_argument(
        "--timestr_override",
        type=str,
        default=None,
        help="Override the timestamp used for log file names.",
    )
    parser.add_argument(
        "--num_workers_override",
        type=int,
        default=None,
        help="Override dataloader workers for testing.",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Enable interactive visualization of failure cases (blocks until window is closed)",
    )
    parser.add_argument(
        "--max_visualize",
        type=int,
        default=None,
        help="Maximum number of failure cases to visualize (default: unlimited if --visualize is set)",
    )
    parser.add_argument(
        "--dump_intermediate",
        action="store_true",
        help="Export diagnostic data"
    )
    parser.add_argument(
        "--use_turboreg",
        action="store_true",
        help="Use TurboReg GPU for registration (requires turboreg_gpu module)"
    )
    parser.add_argument(
        "--backend_profile",
        type=str,
        default="current",
        choices=["current", "baseline", "multi_ransac"],
        help="Test backend profile. 'baseline' disables backend enhancements; 'multi_ransac' enables the indoor multi-RANSAC test pipeline explicitly.",
    )
    parser.add_argument(
        "--oracle_veto_enabled",
        action="store_true",
        help="Enable oracle high-frequency veto during testing if supported by the config/model.",
    )
    parser.add_argument(
        "--oracle_veto_disabled",
        action="store_true",
        help="Disable oracle high-frequency veto during testing if supported by the config/model.",
    )
    parser.add_argument(
        "--structroute_enabled",
        action="store_true",
        help="Alias for enabling StructRoute during testing.",
    )
    parser.add_argument(
        "--structroute_disabled",
        action="store_true",
        help="Alias for disabling StructRoute during testing.",
    )
    parser.add_argument(
        "--oracle_veto_tau",
        type=float,
        default=None,
        help="Override the StructRoute curvature normalization scale.",
    )
    parser.add_argument(
        "--oracle_veto_replace_keys",
        nargs="+",
        default=None,
        help="Override oracle veto replacement keys, e.g. desc equi R rand_axis patches.",
    )
    parser.add_argument(
        "--oracle_veto_cues",
        nargs="+",
        default=None,
        choices=[
            "none",
            "all4",
            "hackel_all",
            "all",
            "curvature",
            "planarity",
            "density",
            "residual",
            "sum",
            "omnivariance",
            "eigenentropy",
            "anisotropy",
            "linearity",
            "surface_variation",
            "sphericity",
            "scattering",
        ],
        help="Structural cues supplied to the StructRoute routing MLP.",
    )
    parser.add_argument(
        "--dfat_global",
        action="store_true",
        help=(
            "Use DFAT coarse descriptor cache as the global descriptor source. "
            "By default DFAT replaces the native global branch; GateDesc can still "
            "calibrate DFAT structure reliability."
        ),
    )
    parser.add_argument(
        "--dfat_global_disabled",
        action="store_true",
        help="Disable DFAT global descriptor cache even if enabled in config.",
    )
    parser.add_argument(
        "--dfat_cache_root",
        type=str,
        default=None,
        help=(
            "Root of DFAT per-pair cache. 3DMatch expects scene subfolders; "
            "KITTI accepts flat '<drive>_<src>_<tgt>.npz' files or drive subfolders. "
            "Datasets without a DFAT cache adapter fall back to native BUFFER-X descriptors."
        ),
    )
    parser.add_argument(
        "--dfat_global_max_points",
        type=int,
        default=None,
        help="Maximum DFAT coarse points per fragment before matching. Default comes from config.",
    )
    parser.add_argument(
        "--dfat_global_strict",
        action="store_true",
        help="Raise an error when a DFAT cache file is missing.",
    )
    parser.add_argument(
        "--dfat_global_non_strict",
        action="store_true",
        help="Fall back to BUFFER-X global descriptor when a DFAT cache file is missing.",
    )
    parser.add_argument(
        "--dfat_global_keep_native",
        action="store_true",
        help=(
            "Keep the native BUFFER-X global descriptor branch when DFAT global is enabled. "
            "This runs the older parallel-branch variant."
        ),
    )
    parser.add_argument(
        "--dfat_global_replace_native",
        action="store_true",
        help="Use the legacy DFAT behavior: replace the native global descriptor branch.",
    )
    parser.add_argument(
        "--dfat_structure_reliability",
        action="store_true",
        help="Enable GateDesc-style local structure reliability calibration for DFAT global.",
    )
    parser.add_argument(
        "--dfat_structure_reliability_disabled",
        action="store_true",
        help="Disable GateDesc-style local structure reliability calibration for DFAT global.",
    )
    parser.add_argument(
        "--scale_indices",
        type=int,
        nargs="+",
        default=None,
        help="Subset of scale indices to use at test time. Default uses all scales. For 3-scale runs: 0=g, 1=m, 2=l.",
    )
    parser.add_argument(
        "--scale_reliability",
        action="store_true",
        help="Enable scale-disagreement reliability calibration during testing.",
    )
    parser.add_argument(
        "--scale_reliability_disabled",
        action="store_true",
        help="Disable scale-disagreement reliability calibration during testing.",
    )
    parser.add_argument(
        "--scale_reliability_mode",
        type=str,
        default=None,
        choices=[
            "fasc",
            "scale_penalty_global",
            "scale_redistribution",
            "scale_softmax_redistribution",
        ],
        help="Override the scale reliability calibration mode.",
    )
    parser.add_argument(
        "--scale_reliability_q_max",
        type=float,
        default=None,
        help="Override Q clamp max for scale reliability.",
    )
    parser.add_argument(
        "--scale_reliability_tau_rho",
        type=float,
        default=None,
        help="Override tau_rho for scale reliability residual confidence.",
    )
    parser.add_argument(
        "--scale_reliability_tau_hf",
        type=float,
        default=None,
        help="Override Safe-FASC high-frequency normalization tau.",
    )
    parser.add_argument(
        "--scale_reliability_lambda_scale",
        type=float,
        default=None,
        help="Override lambda_scale for global penalty.",
    )
    parser.add_argument(
        "--scale_reliability_gamma_scale",
        type=float,
        default=None,
        help="Override gamma_scale for local boost.",
    )
    parser.add_argument(
        "--scale_reliability_beta_scale",
        type=float,
        default=None,
        help="Override beta_scale for softmax redistribution.",
    )
    parser.add_argument(
        "--scale_reliability_eta_scale",
        type=float,
        default=None,
        help="Override eta_scale for FASC ambiguity penalty.",
    )
    parser.add_argument(
        "--scale_reliability_temperature",
        type=float,
        default=None,
        help="Override FASC scale softmax temperature.",
    )
    parser.add_argument(
        "--scale_reliability_global_min_weight",
        type=float,
        default=None,
        help="Override the minimum global correspondence weight.",
    )
    parser.add_argument(
        "--scale_reliability_local_max_boost",
        type=float,
        default=None,
        help="Override the maximum local correspondence boost.",
    )
    parser.add_argument(
        "--scale_reliability_local_max_weight",
        type=float,
        default=None,
        help="Override FASC maximum local scale probability.",
    )
    parser.add_argument(
        "--scale_reliability_alpha_max",
        type=float,
        default=None,
        help="Override FASC parent budget alpha max.",
    )
    parser.add_argument(
        "--scale_reliability_penalty_alpha",
        type=float,
        default=None,
        help="Override Safe-FASC global ambiguity penalty strength.",
    )
    parser.add_argument(
        "--scale_reliability_gate_topk",
        type=int,
        default=None,
        help="Override Safe-FASC conflict top-k.",
    )
    parser.add_argument(
        "--scale_reliability_tau_C",
        "--scale_reliability_tau_c",
        dest="scale_reliability_tau_C",
        type=float,
        default=None,
        help="Override Safe-FASC pair conflict gate threshold.",
    )
    parser.add_argument(
        "--scale_reliability_tau_M",
        "--scale_reliability_tau_m",
        dest="scale_reliability_tau_M",
        type=float,
        default=None,
        help="Override Safe-FASC baseline margin gate threshold.",
    )
    parser.add_argument(
        "--scale_reliability_tau_margin",
        type=float,
        default=None,
        help="Override FASC descriptor ambiguity margin threshold.",
    )
    parser.add_argument(
        "--scale_reliability_tau_count",
        type=float,
        default=None,
        help="Override FASC vote redundancy count threshold.",
    )
    parser.add_argument(
        "--scale_reliability_cues",
        nargs="+",
        choices=["curvature", "planarity", "density", "residual"],
        default=None,
        help="Restrict Safe-FASC structural cues used in Q. Eq. (9) uses curvature, density and residual.",
    )
    parser.add_argument(
        "--sample_indices",
        type=int,
        nargs="+",
        default=None,
        help="Specific test sample indices to evaluate. Default evaluates the full traversal.",
    )
    parser.add_argument(
        "--save_sample_metrics",
        action="store_true",
        help="Save per-sample metrics as JSONL under logs/test/<experiment_id>/.",
    )
    parser.add_argument(
        "--eval_existing_logs_only",
        action="store_true",
        help="Skip inference and evaluate existing registration logs only.",
    )
    parser.add_argument(
        "--data_parallel",
        action="store_true",
        help="Wrap the model in nn.DataParallel during testing.",
    )
    args = parser.parse_args()

    timestr = args.timestr_override if args.timestr_override else time.strftime("%m%d%H%M")
    experiment_id = args.experiment_id if args.experiment_id else "safereg"
    results = []

    for dataset_name in tqdm(args.dataset):
        recall, rte_mean, rre_mean, avg_data_time, avg_model_time = run(
            args, timestr, experiment_id, dataset_name
        )

        results.append(
            [
                dataset_name,
                f"{recall:.4f}",
                f"{rte_mean * 100:.4f}",
                f"{rre_mean:.4f}",
                f"{avg_data_time:.4f}s",
                f"{avg_model_time:.4f}s",
            ]
        )

    print("\n\033[1;32m========== Final Results Summary ==========")
    headers = ["Scene", "Recall", "RTE (cm)", "RRE (deg)", "Avg data t", "Avg model t"]
    print(tabulate(results, headers=headers, tablefmt="grid"), "\033[0m")



#export TORCH_CUDA_ARCH_LIST="8.0;8.6"
# python test.py --dataset Oxford --experiment_id safereg --visualize
# --max_samples 50 --max_visualize 50
# python test.py --dataset Oxford --experiment_id safereg --dump_intermediate --verbose
