import os
import shutil
import subprocess

import torch
import time
import argparse
import copy
import numpy as np
from torch import optim

from dataset.dataloader import get_dataloader
from models.BUFFERX import BufferX
from trainer import Trainer
from utils.tools import setup_logger

# Import dataset-specific config
from config import make_cfg


def resolve_snapshot_root(dataset, experiment_id):
    candidates = [
        os.path.join("snapshot", dataset, experiment_id),
        os.path.join("snapshot", experiment_id),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


def filter_stage_state_dict(state_dict, stage):
    valid_keys = [stage]
    if stage == "Desc":
        valid_keys.extend(["oracle_gate", "desc_adapter"])
    return {k: v for k, v in state_dict.items() if any(s in k for s in valid_keys)}


def filter_compatible_state_dict(model, state_dict, logger):
    model_state = model.state_dict()
    compatible = {}
    skipped = []
    for key, value in state_dict.items():
        if key not in model_state:
            compatible[key] = value
            continue
        if tuple(model_state[key].shape) == tuple(value.shape):
            compatible[key] = value
        else:
            skipped.append((key, tuple(value.shape), tuple(model_state[key].shape)))
    for key, src_shape, dst_shape in skipped:
        logger.info(
            f"Skipped incompatible checkpoint tensor {key}: checkpoint={src_shape}, model={dst_shape}"
        )
    return compatible


def assert_gate_desc_loaded(filtered_dict, weight_path):
    has_gate = any("oracle_gate" in k for k in filtered_dict)
    assert has_gate, f"GateDesc checkpoint is missing oracle_gate weights: {weight_path}"


def structroute_enabled(cfg):
    oracle_cfg = getattr(getattr(cfg, "test", None), "oracle_veto", None)
    return bool(getattr(oracle_cfg, "enabled", False))


def apply_plain_backend(cfg):
    match_cfg = getattr(cfg, "match", None)
    test_cfg = getattr(cfg, "test", None)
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


def git_commit_hash():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
    except Exception:
        return "unknown"


def set_module_trainability(model, module_names, trainable):
    for module_name in module_names:
        module = getattr(model, module_name)
        for p in module.parameters():
            p.requires_grad = trainable


def collect_trainable_parameters(model, module_names):
    params = []
    for module_name in module_names:
        module = getattr(model, module_name)
        params.extend([p for p in module.parameters() if p.requires_grad])
    return params


def log_trainable_state(model, logger):
    trainable_modules = []
    frozen_modules = []
    for name, module in model.named_children():
        params = list(module.parameters())
        if not params:
            continue
        trainable = sum(p.numel() for p in params if p.requires_grad)
        total = sum(p.numel() for p in params)
        if trainable > 0:
            trainable_modules.append(f"{name}({trainable}/{total})")
        else:
            frozen_modules.append(f"{name}({total})")
    num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"trainable_modules = {trainable_modules}")
    logger.info(f"frozen_modules = {frozen_modules}")
    logger.info(f"num_trainable_params = {num_trainable_params}")


class Args(object):
    def __init__(self, cfg, logger):
        self.cfg = cfg
        self.logger = logger
        self.model = BufferX(cfg)

        if cfg.stage == "FASC":
            backbone_root = getattr(cfg.train, "fasc_backbone_root", cfg.snapshot_root)
            for modname in ["Desc", "Pose"]:
                weight_path = os.path.join(backbone_root, modname, "best.pth")
                if not os.path.exists(weight_path):
                    raise FileNotFoundError(
                        f"FASC training requires frozen {modname} weights: {weight_path}"
                    )
                state_dict = torch.load(weight_path)
                new_dict = filter_stage_state_dict(state_dict, modname)
                if modname == "Desc" and structroute_enabled(cfg):
                    assert_gate_desc_loaded(new_dict, weight_path)
                new_dict = filter_compatible_state_dict(self.model, new_dict, logger)
                self.model.load_state_dict(new_dict, strict=False)
                logger.info(f"Loaded frozen {modname} from {weight_path}\n")

            for p in self.model.parameters():
                p.requires_grad = False
            for p in self.model.FASC.parameters():
                p.requires_grad = True
            self.parameter = list(self.model.FASC.parameters())
            logger.info(
                "Ambiguity-aware re-ranking training: BUFFER-X Desc/Pose, matcher, "
                "and hypothesis generation are frozen."
            )
        elif getattr(cfg.train, "structroute_only", False):
            backbone_root = getattr(cfg.train, "structroute_backbone_root", cfg.snapshot_root)
            for modname in ["Desc", "Pose"]:
                weight_path = os.path.join(backbone_root, modname, "best.pth")
                if not os.path.exists(weight_path):
                    raise FileNotFoundError(
                        f"StructRoute-only training requires frozen {modname} weights: {weight_path}"
                    )
                state_dict = torch.load(weight_path)
                new_dict = filter_stage_state_dict(state_dict, modname)
                new_dict = filter_compatible_state_dict(self.model, new_dict, logger)
                self.model.load_state_dict(new_dict, strict=False)
                logger.info(f"Loaded frozen {modname} from {weight_path}\n")

            for p in self.model.parameters():
                p.requires_grad = False
            set_module_trainability(self.model, ["oracle_gate", "desc_adapter"], True)
            self.parameter = collect_trainable_parameters(
                self.model, ["oracle_gate", "desc_adapter"]
            )
            logger.info(
                "StructRoute-only training: BUFFER-X Desc/Pose are frozen; "
                "only StructRoute gate/adapter are trainable."
            )
        else:
            self.parameter = self.model.get_parameter()

            # Load pre-trained weights and freeze unnecessary modules
            left_stage = copy.deepcopy(cfg.train.all_stage)
            left_stage.remove(cfg.stage)

            if cfg.train.pretrain_model:
                state_dict = torch.load(cfg.train.pretrain_model)
                self.model.load_state_dict(state_dict)
                logger.info(f"Loaded pretrained model from {cfg.train.pretrain_model}\n")

            for modname in left_stage:
                weight_path = os.path.join(cfg.snapshot_root, modname, "best.pth")
                if os.path.exists(weight_path):
                    state_dict = torch.load(weight_path)
                    new_dict = filter_stage_state_dict(state_dict, modname)
                    if modname == "Desc" and structroute_enabled(cfg):
                        assert_gate_desc_loaded(new_dict, weight_path)
                    new_dict = filter_compatible_state_dict(self.model, new_dict, logger)
                    self.model.load_state_dict(new_dict, strict=False)
                    logger.info(f"Loaded {modname} from {weight_path}\n")

                # Freeze parameters of the loaded module
                for p in getattr(self.model, modname).parameters():
                    p.requires_grad = False

        log_trainable_state(self.model, logger)

        # Optimizer
        if cfg.stage == "FASC":
            decay_params = []
            no_decay_params = []
            model_for_params = self.model.module if hasattr(self.model, "module") else self.model
            for name, param in model_for_params.FASC.named_parameters():
                if not param.requires_grad:
                    continue
                if "raw_alpha" in name:
                    no_decay_params.append(param)
                else:
                    decay_params.append(param)
            param_groups = []
            if decay_params:
                param_groups.append({"params": decay_params, "weight_decay": cfg.optim.weight_decay})
            if no_decay_params:
                param_groups.append({"params": no_decay_params, "weight_decay": 0.0})
            self.optimizer = optim.Adam(param_groups, lr=cfg.optim.lr[cfg.stage])
        else:
            self.optimizer = optim.Adam(
                self.parameter, lr=cfg.optim.lr[cfg.stage], weight_decay=cfg.optim.weight_decay
            )
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=cfg.optim.lr_decay)
        self.scheduler_interval = cfg.optim.scheduler_interval[cfg.stage]

        # GPU setup
        self.model = self.model.cuda()
        self.model = torch.nn.DataParallel(self.model, device_ids=[0])

        # Dataloader
        self.train_loader = get_dataloader(
            dataset=cfg.data.dataset,
            split="train",
            config=cfg,
            shuffle=True,
            num_workers=cfg.train.num_workers,
        )
        self.val_loader = get_dataloader(
            dataset=cfg.data.dataset,
            split="val",
            config=cfg,
            shuffle=False,
            num_workers=cfg.train.num_workers,
        )

        logger.info(f"Training set size: {len(self.train_loader.dataset)}")
        logger.info(f"Validation set size: {len(self.val_loader.dataset)}")

        # Snapshot paths
        self.save_dir = os.path.join(cfg.snapshot_root, cfg.stage)
        self.tboard_dir = cfg.tensorboard_root

        # Evaluation interval
        self.evaluate_interval = 1


if __name__ == "__main__":
    # Argument parser
    parser = argparse.ArgumentParser(
        description="Generalized Training Script for Registration Models"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["3DMatch", "KITTI"],
        help="Dataset to train on (3DMatch or KITTI)",
    )
    parser.add_argument(
        "--root_dir", type=str, default="../datasets", help="Root directory for all datasets"
    )
    parser.add_argument(
        "--experiment_id",
        type=str,
        default=None,
        help="Optional experiment ID for snapshot/tensorboard output directories",
    )
    oracle_group = parser.add_mutually_exclusive_group()
    oracle_group.add_argument(
        "--oracle_veto_enabled",
        "--structroute_enabled",
        dest="oracle_veto_enabled",
        action="store_true",
        help="Enable StructRoute during training (overrides config.test.oracle_veto.enabled).",
    )
    oracle_group.add_argument(
        "--oracle_veto_disabled",
        "--structroute_disabled",
        dest="oracle_veto_disabled",
        action="store_true",
        help="Disable StructRoute during training (overrides config.test.oracle_veto.enabled).",
    )
    parser.add_argument(
        "--plain_backend",
        action="store_true",
        help="Use the plain BUFFER-X backend profile for training (no SDS, Multi-RANSAC, TurboReg, or ICP refinement).",
    )
    parser.add_argument(
        "--train_structroute_only",
        action="store_true",
        help="Train only the StructRoute gate/adapter with frozen BUFFER-X Desc/Pose.",
    )
    parser.add_argument(
        "--structroute_backbone_experiment_id",
        type=str,
        default="safereg",
        help="Experiment ID that provides frozen Desc/Pose weights for StructRoute-only training.",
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
        help="Structural cues supplied to the StructRoute routing MLP during training.",
    )
    parser.add_argument(
        "--train_fasc",
        action="store_true",
        help="Train only the ambiguity-aware re-ranking calibrator with frozen BUFFER-X backbone.",
    )
    parser.add_argument(
        "--fasc_backbone_experiment_id",
        type=str,
        default="safereg",
        help="Experiment ID that provides frozen Desc/Pose weights for FASC training.",
    )
    parser.add_argument(
        "--fasc_epochs",
        type=int,
        default=5,
        help="Number of epochs for FASC-only training.",
    )
    parser.add_argument(
        "--fasc_max_iter",
        type=int,
        default=None,
        help="Optional max iterations per epoch for FASC-only training.",
    )
    parser.add_argument(
        "--fasc_lr",
        type=float,
        default=1e-3,
        help="Learning rate for FASC scalar calibration parameters.",
    )
    args = parser.parse_args()

    timestr = time.strftime("%m%d%H%M")
    log_dir = f"logs/train/{args.dataset}"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{timestr}.log")
    logger = setup_logger(log_file)

    logger.info(f"Starting training on {args.dataset}...")
    logger.info(f"git_commit = {git_commit_hash()}")
    logger.info("no ground-truth oracle is used at test time by this training script")
    # Load dataset-specific config
    cfg = make_cfg(args.dataset, root_dir=args.root_dir)
    cfg[cfg.data.dataset] = cfg.copy()
    cfg.stage = "train"
    if args.plain_backend or args.train_fasc or args.train_structroute_only:
        apply_plain_backend(cfg)
        logger.info("Applied plain BUFFER-X backend profile for training.")
    if args.train_fasc:
        cfg.train.all_stage = ["FASC"]
        cfg.train.epoch = int(args.fasc_epochs)
        if args.fasc_max_iter is not None:
            cfg.train.max_iter = int(args.fasc_max_iter)
        cfg.optim.lr["FASC"] = float(args.fasc_lr)
        cfg.optim.weight_decay = 1e-4
        cfg.scale_reliability.enabled = True
        cfg.scale_reliability.mode = "fasc"
        cfg.scale_reliability.use_test_time = True
        cfg.scale_reliability.use_parent_budget = False
        cfg.train.fasc_backbone_root = resolve_snapshot_root(
            args.dataset, args.fasc_backbone_experiment_id
        )
        logger.info(
            "Ambiguity-aware re-ranking training settings: "
            f"backbone_root={cfg.train.fasc_backbone_root}, "
            f"epochs={cfg.train.epoch}, max_iter={cfg.train.max_iter}, "
            f"lr={cfg.optim.lr['FASC']}, weight_decay={cfg.optim.weight_decay}"
        )
    if args.train_structroute_only:
        cfg.train.all_stage = ["Desc"]
        cfg.train.structroute_only = True
        cfg.train.structroute_backbone_root = resolve_snapshot_root(
            args.dataset, args.structroute_backbone_experiment_id
        )
        logger.info(
            "StructRoute-only training settings: "
            f"backbone_root={cfg.train.structroute_backbone_root}, "
            f"epochs={cfg.train.epoch}, max_iter={cfg.train.max_iter}, "
            f"lr={cfg.optim.lr['Desc']}, weight_decay={cfg.optim.weight_decay}"
        )
    oracle_cfg = getattr(getattr(cfg, "test", None), "oracle_veto", None)
    if oracle_cfg is not None:
        if args.oracle_veto_enabled:
            oracle_cfg.enabled = True
        if args.oracle_veto_disabled:
            oracle_cfg.enabled = False
        if args.oracle_veto_cues is not None:
            oracle_cfg.cues = list(args.oracle_veto_cues)
        logger.info(
            "StructRoute settings: "
            f"enabled={getattr(oracle_cfg, 'enabled', False)}, "
            f"mode={getattr(oracle_cfg, 'mode', None)}, "
            f"alpha={getattr(oracle_cfg, 'alpha', None)}, "
            f"temperature={getattr(oracle_cfg, 'temperature', None)}, "
            f"cues={getattr(oracle_cfg, 'cues', None)}"
        )
    if getattr(cfg.scale_reliability, "enabled", False):
        logger.info(
            "Ambiguity-aware re-ranking settings: "
            f"enabled={getattr(cfg.scale_reliability, 'enabled', False)}, "
            f"mode={getattr(cfg.scale_reliability, 'mode', None)}, "
            f"tau_C={getattr(cfg.scale_reliability, 'tau_C', None)}, "
            f"tau_M={getattr(cfg.scale_reliability, 'tau_M', None)}, "
            f"gate_topk={getattr(cfg.scale_reliability, 'gate_topk', None)}, "
            f"train_topk={getattr(cfg.scale_reliability, 'train_topk', None)}"
        )
    log_backend_settings(cfg, logger)

    # Generate experiment ID
    if args.experiment_id:
        experiment_id = args.experiment_id
    elif cfg.train.pretrain_model:
        experiment_id = cfg.train.pretrain_model.split("/")[1]
    else:
        experiment_id = time.strftime("%m%d%H%M")
    if args.train_fasc:
        target_snapshot_root = f"snapshot/{args.dataset}/{experiment_id}"
        for modname in ["Desc", "Pose"]:
            src_path = os.path.join(cfg.train.fasc_backbone_root, modname, "best.pth")
            dst_dir = os.path.join(target_snapshot_root, modname)
            dst_path = os.path.join(dst_dir, "best.pth")
            os.makedirs(dst_dir, exist_ok=True)
            if not os.path.exists(dst_path):
                shutil.copy2(src_path, dst_path)
                logger.info(f"Copied frozen {modname} backbone to {dst_path}")
    if args.train_structroute_only:
        target_snapshot_root = f"snapshot/{args.dataset}/{experiment_id}"
        for modname in ["Pose"]:
            src_path = os.path.join(cfg.train.structroute_backbone_root, modname, "best.pth")
            dst_dir = os.path.join(target_snapshot_root, modname)
            dst_path = os.path.join(dst_dir, "best.pth")
            os.makedirs(dst_dir, exist_ok=True)
            if not os.path.exists(dst_path):
                shutil.copy2(src_path, dst_path)
                logger.info(f"Copied frozen {modname} backbone to {dst_path}")

    # Set seed
    if cfg.data.manual_seed is not None:
        np.random.seed(cfg.data.manual_seed)
        torch.manual_seed(cfg.data.manual_seed)
        torch.cuda.manual_seed_all(cfg.data.manual_seed)
    else:
        logger.warning("Warning: No seed setting!!!")

    dataset = args.dataset
    # Training loop
    for stage in cfg.train.all_stage:
        cfg.stage = stage
        cfg.snapshot_root = f"snapshot/{dataset}/{experiment_id}"
        cfg.tensorboard_root = f"tensorboard/{experiment_id}/{cfg.stage}"

        args = Args(cfg, logger)
        trainer = Trainer(args)
        trainer.train()
