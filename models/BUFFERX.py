import torch
import torch.nn as nn
import torch.nn.functional as F
import models.patchnet as pn
from models.patch_embedder import MiniSpinNet
import pointnet2_ops.pointnet2_utils as pnt2
from knn_cuda import KNN
from utils.SE3 import transform, integrate_trans
from einops import rearrange
import kornia.geometry.conversions as Convert
import open3d as o3d
from utils.common import make_open3d_point_cloud
from utils.timer import Timer
from utils.sds import select_best_hypothesis_sds
import numpy as np
import copy

# TurboReg GPU (C++ implementation) - must import torch before turboreg_gpu
try:
    import turboreg_gpu
    TURBOREG_AVAILABLE = True
except ImportError:
    TURBOREG_AVAILABLE = False


class EquiMatch(nn.Module):
    def __init__(self, config):
        super(EquiMatch, self).__init__()
        self.azi_n = config.patch.azi_n
        init_index = np.arange(self.azi_n)
        index_list = []
        for i in range(self.azi_n):
            cur_index = np.concatenate([init_index[self.azi_n - i :], init_index[: self.azi_n - i]])
            index_list.append(cur_index)
        self.index_list = np.array(index_list)

    def forward(self, Des1, Des2):
        [B, C, K, L] = Des1.shape
        index_list = torch.from_numpy(self.index_list).to(Des1.device)
        Des1 = Des1[:, :, :, torch.reshape(index_list, [-1])].reshape(
            [Des1.shape[0], Des1.shape[1], Des1.shape[2], self.azi_n, self.azi_n]
        )
        Des1 = rearrange(Des1, "b c k n l -> b c n k l").reshape([B, C, -1, K * L])
        Des2 = Des2.reshape([B, C, K * L])
        cor = torch.einsum("bfag,bfg->ba", Des1, Des2)
        return cor


class CostVolume(nn.Module):
    def __init__(self, config):
        super(CostVolume, self).__init__()
        self.azi_n = config.patch.azi_n
        init_index = np.arange(self.azi_n)
        index_list = []
        for i in range(self.azi_n):
            cur_index = np.concatenate([init_index[self.azi_n - i :], init_index[: self.azi_n - i]])
            index_list.append(cur_index)
        self.index_list = np.array(index_list)
        self.conv = pn.CostNet(inchan=32, dim=20)

    def forward(self, Des1, Des2):
        """
        Input
            - Des1: [B, C, K, L]
            - Des2: [B, C, K, L]
        Output:
            -
        """
        index_list = torch.from_numpy(self.index_list).to(Des1.device)
        Des1 = Des1[:, :, :, torch.reshape(index_list, [-1])].reshape(
            [Des1.shape[0], Des1.shape[1], Des1.shape[2], self.azi_n, self.azi_n]
        )
        Des1 = rearrange(Des1, "b c k n l -> b c n k l")
        Des2 = Des2.unsqueeze(2)
        cost = Des1 - Des2
        cost = self.conv(cost).squeeze()
        prob = F.softmax(cost, dim=-1)
        ind = torch.sum(prob * torch.arange(0, self.azi_n)[None].to(prob.device), dim=-1)
        return ind


class SafeFASCCalibrator(nn.Module):
    def __init__(self, config):
        super(SafeFASCCalibrator, self).__init__()
        scale_rel_cfg = getattr(config, "scale_reliability", {})
        self.alpha_min = float(scale_rel_cfg.get("penalty_alpha_min", 0.001))
        self.alpha_max = float(scale_rel_cfg.get("alpha_max", 0.5))
        self.raw_alpha = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def penalty_alpha(self):
        alpha_span = max(self.alpha_max - self.alpha_min, 1e-6)
        return self.alpha_min + alpha_span * torch.sigmoid(self.raw_alpha)


STRUCTROUTE_BASE_CUES = ("curvature", "planarity", "density", "residual")
STRUCTROUTE_HACKEL_CUES = (
    "sum",
    "omnivariance",
    "eigenentropy",
    "anisotropy",
    "planarity",
    "linearity",
    "surface_variation",
    "sphericity",
)
STRUCTROUTE_ALL_CUES = STRUCTROUTE_BASE_CUES + STRUCTROUTE_HACKEL_CUES


def normalize_structroute_cues(cues):
    if cues is None:
        return list(STRUCTROUTE_BASE_CUES)
    if isinstance(cues, str):
        cues = [cues]
    normalized = []
    for cue in cues:
        cue = str(cue).strip()
        if not cue or cue == "none":
            continue
        if cue == "all4":
            for name in STRUCTROUTE_BASE_CUES:
                if name not in normalized:
                    normalized.append(name)
            continue
        if cue == "hackel_all":
            for name in STRUCTROUTE_HACKEL_CUES:
                if name not in normalized:
                    normalized.append(name)
            continue
        if cue == "all":
            for name in STRUCTROUTE_ALL_CUES:
                if name not in normalized:
                    normalized.append(name)
            continue
        if cue == "scattering":
            cue = "sphericity"
        if cue not in STRUCTROUTE_ALL_CUES:
            raise ValueError(f"Unsupported StructRoute cue: {cue}")
        if cue not in normalized:
            normalized.append(cue)
    return normalized


class BufferX(nn.Module):
    def __init__(self, config):
        super(BufferX, self).__init__()
        self.config = config
        self.config.stage = config.stage

        self.Desc = MiniSpinNet(config)
        self.Pose = CostVolume(config)
        # equivariant feature matching
        self.equi_match = EquiMatch(config)
        self.FASC = SafeFASCCalibrator(config)
        oracle_cfg = getattr(getattr(config, "test", None), "oracle_veto", {})
        gate_hidden_dim = oracle_cfg.get("hidden_dim", 16)
        self.oracle_alpha = float(oracle_cfg.get("alpha", 1.0))
        self.oracle_temperature = float(oracle_cfg.get("temperature", 1.0))
        self.oracle_adapter_enabled = bool(oracle_cfg.get("adapter_enabled", False))
        self.oracle_cues = normalize_structroute_cues(
            oracle_cfg.get("cues", list(STRUCTROUTE_BASE_CUES))
        )
        self.oracle_gate_input_dim = len(self.oracle_cues)
        # MiniSpinNet descriptor shape is [num_kpts, 32].
        desc_dim = 32
        self.desc_adapter = nn.Sequential(
            nn.LayerNorm(desc_dim),
            nn.Linear(desc_dim, desc_dim),
        )
        self.oracle_gate = nn.Sequential(
            nn.Linear(self.oracle_gate_input_dim, gate_hidden_dim),
            nn.ReLU(True),
            nn.Linear(gate_hidden_dim, 1),
        )
        scale_rel_cfg = getattr(config, "scale_reliability", {})
        self.scale_reliability_q_max = float(scale_rel_cfg.get("Q_max", 2.0))
        self.scale_reliability_tau_rho = float(scale_rel_cfg.get("tau_rho", 0.05))
        self.scale_reliability_tau_hf = float(scale_rel_cfg.get("tau_hf", 0.02))
        self.scale_reliability_lambda_scale = float(scale_rel_cfg.get("lambda_scale", 0.5))
        self.scale_reliability_gamma_scale = float(scale_rel_cfg.get("gamma_scale", 0.1))
        self.scale_reliability_beta_scale = float(scale_rel_cfg.get("beta_scale", 0.5))
        self.scale_reliability_eta_scale = float(scale_rel_cfg.get("eta_scale", 1.0))
        self.scale_reliability_temperature = float(scale_rel_cfg.get("temperature", 1.0))
        self.scale_reliability_global_min_weight = float(
            scale_rel_cfg.get("global_min_weight", 0.8)
        )
        self.scale_reliability_local_max_boost = float(
            scale_rel_cfg.get("local_max_boost", 1.2)
        )
        self.scale_reliability_local_max_weight = float(scale_rel_cfg.get("local_max_weight", 0.6))
        self.scale_reliability_use_q_hf = bool(scale_rel_cfg.get("use_q_hf", True))
        self.scale_reliability_use_q_amb = bool(scale_rel_cfg.get("use_q_amb", True))
        self.scale_reliability_use_curvature = bool(scale_rel_cfg.get("use_curvature", True))
        self.scale_reliability_use_planarity = bool(scale_rel_cfg.get("use_planarity", False))
        self.scale_reliability_use_density = bool(scale_rel_cfg.get("use_density", True))
        self.scale_reliability_use_residual = bool(scale_rel_cfg.get("use_residual", True))
        self.scale_reliability_use_parent_budget = bool(
            scale_rel_cfg.get("use_parent_budget", True)
        )
        self.scale_reliability_q_hf_topk = int(scale_rel_cfg.get("q_hf_topk", 4))
        self.scale_reliability_tau_margin = float(scale_rel_cfg.get("tau_margin", 0.05))
        self.scale_reliability_tau_count = float(scale_rel_cfg.get("tau_count", 16.0))
        self.scale_reliability_alpha_max = float(scale_rel_cfg.get("alpha_max", 0.5))
        self.scale_reliability_budget_eps = float(scale_rel_cfg.get("budget_eps", 1e-6))
        self.scale_reliability_penalty_alpha = float(scale_rel_cfg.get("penalty_alpha", 0.05))
        self.scale_reliability_penalty_alpha_max = float(
            scale_rel_cfg.get("penalty_alpha_max", 0.05)
        )
        self.scale_reliability_gate_topk = int(scale_rel_cfg.get("gate_topk", 8))
        self.scale_reliability_tau_C = float(scale_rel_cfg.get("tau_C", 0.20))
        self.scale_reliability_tau_M = float(scale_rel_cfg.get("tau_M", 0.04))
        self.scale_reliability_train_topk = int(scale_rel_cfg.get("train_topk", 5))
        self.scale_reliability_lambda_reg = float(scale_rel_cfg.get("lambda_reg", 0.01))

    def cal_so2_gt(self, src, tgt, gt_trans, integer=True, aug_rotation=None):
        _, _, s_rand_axis, s_R, _ = (
            src["desc"],
            src["equi"],
            src["rand_axis"],
            src["R"],
            src["patches"],
        )
        _, _, _, t_R, _ = (
            tgt["desc"],
            tgt["equi"],
            tgt["rand_axis"],
            tgt["R"],
            tgt["patches"],
        )
        # calculate gt lable in SO(2)
        t_rand_axis = torch.matmul(s_rand_axis[:, None], gt_trans[:3, :3].transpose(-1, -2))
        s_rand_axis = torch.matmul(s_rand_axis[:, None], s_R)
        t_rand_axis = torch.matmul(t_rand_axis, t_R)
        if aug_rotation is not None:
            t_rand_axis = t_rand_axis @ aug_rotation.transpose(-1, -2)
        z_axis = torch.zeros_like(t_rand_axis)
        z_axis[:, :, -1] = 1
        proj_t = F.normalize(
            t_rand_axis - torch.sum(t_rand_axis * z_axis, dim=-1, keepdim=True) * z_axis,
            p=2,
            dim=-1,
        )
        s_rand_axis = s_rand_axis.squeeze()
        proj_t = proj_t.squeeze()
        z_axis = z_axis.squeeze()
        dev_angle = torch.acos(F.cosine_similarity(s_rand_axis, proj_t).clamp(min=-1, max=1))
        sign = torch.sum(torch.cross(s_rand_axis, proj_t) * z_axis, dim=-1) < 0
        dev_angle[sign] = 2 * np.pi - dev_angle[sign]
        if integer:
            lable = torch.round(dev_angle * self.config.patch.azi_n / (2 * np.pi))
            lable[lable == self.config.patch.azi_n] = 0
            lable = lable.type(torch.int64).detach()
        else:
            lable = dev_angle * self.config.patch.azi_n / (2 * np.pi)
            lable[lable == self.config.patch.azi_n] = 0
            lable = lable.detach()
        return lable

    def forward(self, data_source, return_diagnostics=False):
        """
        src_fds_pcd / tgt_fds_pcd:
        - First-level downsampled point clouds via voxelization.
        - Farthest Point Sampling (FPS) is applied on these points to obtain keypoints.
        - Patch descriptors are then computed by sampling neighborhoods from these fds points.
        - During training: downsampled using config-specified voxel size.
        - During testing: voxel size is automatically estimated for each sample.

        src_sds_pcd / tgt_sds_pcd:
        - Second-level downsampled point clouds via voxelization.
        - Used only during training as sampled keypoints for patch-based supervision.
        (e.g., loss, correspondence).
        - Always downsampled using config-specified voxel size.
        
        Args:
            data_source: input data dictionary
            return_diagnostics: if True, return diagnostic data pack (test mode only)
        """

        src_fds_pcd, tgt_fds_pcd = data_source["src_fds_pcd"], data_source["tgt_fds_pcd"]

        if self.config.stage in ["Desc", "Pose"]:
            src_sds_pts, tgt_sds_pts = data_source["src_sds_pcd"], data_source["tgt_sds_pcd"]
            # find positive correspondences
            gt_trans = data_source["relt_pose"]
            match_inds = self.get_matching_indices(
                src_sds_pts, tgt_sds_pts, gt_trans, data_source["voxel_sizes"][0]
            )

            dataset_name = self.config["data"]["dataset"]
            cfg = self.config

            # randomly sample some positive pairs to speed up the training
            if match_inds.shape[0] > self.config.train.pos_num:
                rand_ind = np.random.choice(
                    range(match_inds.shape[0]), self.config.train.pos_num, replace=False
                )
                match_inds = match_inds[rand_ind]
            src_kpt = src_sds_pts[match_inds[:, 0]]
            tgt_kpt = tgt_sds_pts[match_inds[:, 1]]

            if src_kpt.shape[0] == 0 or tgt_kpt.shape[0] == 0:
                print(f"{data_source['src_id']} {data_source['tgt_id']} has no keypts")
                return None
            #######################
            # training descriptor
            #######################
            # calculate feature descriptor
            if dataset_name == "3DMatch":
                center = cfg.patch.des_r
                lower_bound = center * 0.5
                upper_bound = center * 1.5
                std_dev = (upper_bound - lower_bound) / 6
                des_r = np.round(
                    np.clip(np.random.normal(center, std_dev, 1), lower_bound, upper_bound), 2
                )[0]

            elif dataset_name == "KITTI":
                # Define the range of possible values based on the center
                center = cfg.patch.des_r
                if center == 3.0:
                    possible_values = [2.0, 2.5, 3.0, 3.5, 4.0]
                elif center == 0.3:
                    possible_values = [0.2, 0.25, 0.3, 0.35, 0.4]

                # Assign probabilities (optional: uniform probabilities)
                probabilities = [0.2, 0.2, 0.2, 0.2, 0.2]  # Adjust probabilities as needed

                # Select a value from possible_values based on the probabilities
                des_r = np.random.choice(possible_values, p=probabilities)
            else:
                des_r = cfg.patch.des_r

            is_aligned_to_global_z = data_source["is_aligned_to_global_z"]
            src = self.Desc(src_fds_pcd[None], src_kpt[None], des_r, is_aligned_to_global_z)
            if self.config.stage == "Pose":
                # SO(2) augmentation
                tgt = self.Desc(
                    tgt_fds_pcd[None], tgt_kpt[None], des_r, is_aligned_to_global_z, None, True
                )
            else:
                tgt = self.Desc(
                    tgt_fds_pcd[None], tgt_kpt[None], des_r, is_aligned_to_global_z, None
                )
            if self.config.stage == "Desc":
                src, tgt = self.apply_oracle_gate_train(
                    src_fds_pcd, tgt_fds_pcd, src_kpt, tgt_kpt, des_r, src, tgt, is_aligned_to_global_z
                )

            if self.config.stage == "Desc":
                # calc matching score of equivariant feature maps
                equi_score = self.equi_match(src["equi"], tgt["equi"])

                # if number of patches is less than 2, return None
                if src["rand_axis"].shape[0] < 2 or tgt["rand_axis"].shape[0] < 2:
                    print(
                        f"{data_source['src_id']} {data_source['tgt_id']} don't have enough patches"
                    )
                    return None

                # calculate gt lable in SO(2)
                lable = self.cal_so2_gt(src, tgt, gt_trans)

                return {
                    "src_kpt": src_kpt,
                    "tgt_kpt": tgt_kpt,
                    "src_des": src["desc"],
                    "tgt_des": tgt["desc"],
                    "equi_score": equi_score,
                    "gt_label": lable,
                }

            #######################
            # training matching
            #######################
            # predict index of SO(2) rotation
            # only consider part of elements along the elevation to speed up
            if src["rand_axis"].shape[0] < 2 or tgt["rand_axis"].shape[0] < 2:
                print(f"{data_source['src_id']} {data_source['tgt_id']} don't have enough patches")
                return None

            pred_ind = self.Pose(
                src["equi"][:, :, 1 : self.config.patch.ele_n - 1],
                tgt["equi"][:, :, 1 : self.config.patch.ele_n - 1],
            )
            # calculate gt lable in SO(2)
            lable = self.cal_so2_gt(src, tgt, gt_trans, False, aug_rotation=tgt["aug_rotation"])

            if self.config.stage == "Pose":
                return {
                    "pred_ind": pred_ind,
                    "gt_ind": lable,
                }

        else:
            ##################
            # inference
            ##################
            cfg = self.config
            #######################################
            # Geometric bootstrapping
            #######################################

            # Sphericity-based voxelization
            # Note: Sphericity-based voxelization has already been applied in the dataloader.
            src_fds_pcd, tgt_fds_pcd = data_source["src_fds_pcd"], data_source["tgt_fds_pcd"]

            # Density-aware radius estimation
            num_radius_estimation_points = cfg.patch.num_points_radius_estimate
            search_radius_thresholds = cfg.patch.search_radius_thresholds
            num_fps = cfg.patch.num_fps
            num_scales = cfg.patch.num_scales

            assert num_scales == len(
                search_radius_thresholds
            ), f"num_scales {num_scales} != num_thresholds {len(search_radius_thresholds)}"

            # NOTE(hlim): It only takes < ~ 0.0002 sec, which is negligible
            s_pts_flipped, t_pts_flipped = (
                src_fds_pcd[None].transpose(1, 2).contiguous(),
                tgt_fds_pcd[None].transpose(1, 2).contiguous(),
            )
            s_fps_idx = pnt2.furthest_point_sample(src_fds_pcd[None], num_radius_estimation_points)
            t_fps_idx = pnt2.furthest_point_sample(tgt_fds_pcd[None], num_radius_estimation_points)

            kpts1 = pnt2.gather_operation(s_pts_flipped, s_fps_idx).transpose(1, 2).contiguous()
            kpts2 = pnt2.gather_operation(t_pts_flipped, t_fps_idx).transpose(1, 2).contiguous()

            des_r_list = density_aware_radius_estimation(
                src_fds_pcd, kpts1, tgt_fds_pcd, kpts2, thresholds=search_radius_thresholds
            )
            active_scale_indices = self.get_active_scale_indices(len(des_r_list))
            des_r_list = [des_r_list[i] for i in active_scale_indices]
            num_scales = len(des_r_list)

            #################################
            # Multi-scale patch embedder
            #################################
            ss_kpts_raw_list = [None] * num_scales
            tt_kpts_raw_list = [None] * num_scales
            per_scale_debug = []

            # Furthest point sampling
            desc_timer = Timer()
            desc_timer.tic()
            for i, des_r in enumerate(des_r_list):
                s_pts_flipped, t_pts_flipped = (
                    src_fds_pcd[None].transpose(1, 2).contiguous(),
                    tgt_fds_pcd[None].transpose(1, 2).contiguous(),
                )
                s_fps_idx = pnt2.furthest_point_sample(src_fds_pcd[None], num_fps)
                t_fps_idx = pnt2.furthest_point_sample(tgt_fds_pcd[None], num_fps)

                kpts1 = pnt2.gather_operation(s_pts_flipped, s_fps_idx).transpose(1, 2).contiguous()
                kpts2 = pnt2.gather_operation(t_pts_flipped, t_fps_idx).transpose(1, 2).contiguous()
                ss_kpts_raw_list[i] = kpts1
                tt_kpts_raw_list[i] = kpts2

            ss_des_list = [None] * num_scales
            tt_des_list = [None] * num_scales
            is_aligned_to_global_z = data_source["is_aligned_to_global_z"]

            # Multi-scale features by Mini-SpinNet
            for i, des_r in enumerate(des_r_list):
                src = self.Desc(
                    src_fds_pcd[None], ss_kpts_raw_list[i], des_r, is_aligned_to_global_z
                )
                tgt = self.Desc(
                    tgt_fds_pcd[None], tt_kpts_raw_list[i], des_r, is_aligned_to_global_z
                )
                ss_des_list[i] = src
                tt_des_list[i] = tgt
            ss_des_list, tt_des_list, oracle_debug = self.apply_oracle_scale_veto(
                ss_des_list, tt_des_list, active_scale_indices
            )
            scale_rel_debug = self.prepare_scale_reliability_debug(
                ss_des_list,
                tt_des_list,
                ss_kpts_raw_list,
                tt_kpts_raw_list,
                active_scale_indices,
            )
            desc_timer.toc()
            R_list = [None] * num_scales
            t_list = [None] * num_scales
            ss_kpts_list = [None] * num_scales
            tt_kpts_list = [None] * num_scales
            corr_weight_list = [None] * num_scales
            corr_parent_id_list = [None] * num_scales
            corr_parent_q_amb_list = [None] * num_scales
            corr_is_global_list = [None] * num_scales

            #################################
            # Hierachical inlier search
            #################################
            pose_time_total = 0
            # For each scale
            for i, (src_kpts, src, tgt_kpts, tgt) in enumerate(
                zip(ss_kpts_raw_list, ss_des_list, tt_kpts_raw_list, tt_des_list)
            ):
                src_des, src_equi, s_R = src["desc"], src["equi"], src["R"]
                tgt_des, tgt_equi, t_R = tgt["desc"], tgt["equi"], tgt["R"]

                # Intra-scale matching
                s_mids, t_mids = self.mutual_matching(src_des, tgt_des)
                matched_desc_dist = torch.norm(src_des[s_mids] - tgt_des[t_mids], dim=-1)
                (
                    scale_rel_stats,
                    corr_weights,
                    corr_parent_ids,
                    corr_parent_q_amb,
                ) = self.compute_scale_reliability_corr_weights(
                    scale_rel_debug, i, s_mids, t_mids, src_des.device
                )
                scale_role = self.get_scale_role_name(i, num_scales)
                per_scale_debug.append(
                    {
                        "requested_scale_idx": int(active_scale_indices[i]),
                        "scale_role": scale_role,
                        "radius": float(des_r_list[i]),
                        "num_src_kpts": int(src_kpts.shape[1]),
                        "num_tgt_kpts": int(tgt_kpts.shape[1]),
                        "num_mutual_matches": int(len(s_mids)),
                        "mutual_desc_mean": float(matched_desc_dist.mean().item())
                        if len(s_mids) > 0
                        else None,
                        "mutual_desc_median": float(matched_desc_dist.median().item())
                        if len(s_mids) > 0
                        else None,
                        "oracle_veto_count": oracle_debug.get(int(active_scale_indices[i]), 0),
                        "scale_reliability": scale_rel_stats,
                    }
                )

                ss_kpts = src_kpts[0, s_mids]
                ss_equi = src_equi[s_mids]
                ss_R = s_R[s_mids]
                tt_kpts = tgt_kpts[0, t_mids]
                tt_equi = tgt_equi[t_mids]
                tt_R = t_R[t_mids]

                pose_timer = Timer()
                pose_timer.tic()

                # Pairwise transformation estimation
                ind = self.Pose(
                    ss_equi[:, :, 1 : cfg.patch.ele_n - 1], tt_equi[:, :, 1 : cfg.patch.ele_n - 1]
                )
                pose_timer.toc()
                pose_time_total += pose_timer.diff

                # Recover pose
                angle = ind * 2 * np.pi / cfg.patch.azi_n + 1e-6
                angle_axis = torch.zeros_like(ss_kpts)
                angle_axis[:, -1] = 1
                angle_axis = angle_axis * angle[:, None]
                azi_R = Convert.axis_angle_to_rotation_matrix(angle_axis)

                R = tt_R @ azi_R @ ss_R.transpose(-1, -2)
                t = tt_kpts - (R @ ss_kpts.unsqueeze(-1)).squeeze()
                R_list[i] = R
                t_list[i] = t
                ss_kpts_list[i] = ss_kpts
                tt_kpts_list[i] = tt_kpts
                corr_weight_list[i] = corr_weights
                corr_parent_id_list[i] = corr_parent_ids
                corr_parent_q_amb_list[i] = corr_parent_q_amb
                corr_is_global_list[i] = torch.full(
                    (len(s_mids),),
                    scale_role == "global",
                    device=src_des.device,
                    dtype=torch.bool,
                )

            R = torch.cat(R_list, dim=0)
            t = torch.cat(t_list, dim=0)
            ss_kpts = torch.cat(ss_kpts_list, dim=0)
            tt_kpts = torch.cat(tt_kpts_list, dim=0)
            corr_weights = torch.cat(corr_weight_list, dim=0)
            corr_parent_ids = torch.cat(corr_parent_id_list, dim=0)
            corr_parent_q_amb = torch.cat(corr_parent_q_amb_list, dim=0)
            corr_is_global = torch.cat(corr_is_global_list, dim=0)
            corr_parent_q_amb = self.finalize_safe_fasc_parent_pairs(
                scale_rel_debug, corr_parent_ids, corr_weights, corr_parent_q_amb
            )

            # Cross-scale consensus maximization
            tss_kpts = ss_kpts[None] @ R.transpose(-1, -2) + t[:, None]
            diffs = torch.sqrt(torch.sum((tss_kpts - tt_kpts[None]) ** 2, dim=-1))
            thr = (
                torch.sqrt(torch.sum(ss_kpts**2, dim=-1))
                * np.pi
                / cfg.patch.azi_n
                * cfg.match.inlier_th
            )
            sign = diffs < thr[None]
            raw_inlier_num = torch.sum(sign, dim=-1)
            raw_best_ind = torch.argmax(raw_inlier_num).item()
            weighted_consensus, score_debug = self.score_consensus_with_scale_reliability(
                sign,
                corr_weights,
                corr_parent_ids,
                corr_parent_q_amb,
                corr_is_global,
                scale_rel_debug,
                raw_inlier_num,
            )

            # SDS-based hypothesis selection (if enabled)
            use_sds = getattr(cfg.match, 'use_sds', False)
            if use_sds:
                sds_top_k = getattr(cfg.match, 'sds_top_k', 256)
                sds_min_inliers = getattr(cfg.match, 'sds_min_inliers', 10)
                use_sds_coverage = getattr(cfg.match, 'use_sds_coverage', True)
                best_ind, _ = select_best_hypothesis_sds(
                    src_pts=ss_kpts, diffs=diffs, thr=thr,
                    use_coverage=use_sds_coverage,
                    top_k=sds_top_k, min_inliers=sds_min_inliers,
                )
            else:
                best_ind = torch.argmax(weighted_consensus).item()

            # Multi-hypothesis selection: evaluate all hypotheses' raw poses
            # on full correspondence set with fixed threshold
            multi_hyp_k = getattr(cfg.match, 'multi_hyp_k', 1)
            if self.config.stage == "FASC" and not use_sds:
                scoring_th = getattr(cfg.match, 'scoring_dist_th', cfg.match.dist_th)
                fixed_sign = diffs < scoring_th
                fixed_raw_inlier_num = torch.sum(fixed_sign, dim=-1)
                fixed_inlier_num, _, score_components = self.score_consensus_with_scale_reliability(
                    fixed_sign,
                    corr_weights,
                    corr_parent_ids,
                    corr_parent_q_amb,
                    corr_is_global,
                    scale_rel_debug,
                    fixed_raw_inlier_num,
                    return_components=True,
                )
                return self.build_fasc_training_output(
                    R, t, fixed_inlier_num, score_components, data_source
                )
            if multi_hyp_k > 1 and not use_sds:
                scoring_th = getattr(cfg.match, 'scoring_dist_th', cfg.match.dist_th)
                fixed_sign = diffs < scoring_th
                fixed_raw_inlier_num = torch.sum(fixed_sign, dim=-1)
                fixed_score_result = self.score_consensus_with_scale_reliability(
                    fixed_sign,
                    corr_weights,
                    corr_parent_ids,
                    corr_parent_q_amb,
                    corr_is_global,
                    scale_rel_debug,
                    fixed_raw_inlier_num,
                    return_components=False,
                )
                fixed_inlier_num, _ = fixed_score_result
                best_ind = torch.argmax(fixed_inlier_num).item()

            # Overlap verification: verify top-N hypotheses using full-cloud overlap
            verify_top_n = getattr(cfg.match, 'verify_top_n', 0)
            if verify_top_n > 1:
                import time
                from scipy.spatial import cKDTree

                src_np_v = src_fds_pcd.detach().cpu().numpy()
                tgt_np_v = tgt_fds_pcd.detach().cpu().numpy()
                voxel_sz_v = cfg.data.voxel_size_0
                tau_verify = voxel_sz_v * 3  # Overlap distance threshold

                # Subsample source for efficiency (~5K points max)
                stride_v = max(1, len(src_np_v) // 5000)
                src_sub = src_np_v[::stride_v]

                # Select top-N by best available scoring
                if multi_hyp_k > 1 and not use_sds:
                    score_v = fixed_inlier_num
                else:
                    score_v = weighted_consensus
                n_verify = min(verify_top_n, len(score_v))
                top_indices = torch.topk(score_v, n_verify).indices

                # Build target KDTree once (scipy cKDTree — efficient reuse)
                tgt_tree = cKDTree(tgt_np_v)

                R_np_v = R.detach().cpu().numpy()
                t_np_v = t.detach().cpu().numpy()

                best_overlap = -1.0
                t_start = time.time()
                for idx_t in top_indices:
                    if time.time() - t_start > 10.0:  # 10s timeout
                        break
                    idx = idx_t.item()
                    src_transformed_v = (R_np_v[idx] @ src_sub.T).T + t_np_v[idx]
                    dists_v, _ = tgt_tree.query(src_transformed_v, k=1)
                    overlap = np.mean(dists_v < tau_verify)

                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_ind = idx

            inlier_ind = torch.where(sign[best_ind])[0].detach().cpu().numpy()

            # Check registration mode in config
            use_turboreg = getattr(cfg.match, 'use_turboreg', False)

            ransac_timer = Timer()
            ransac_timer.tic()

            if use_turboreg:
                # === TurboReg GPU Registration (Original C++ Implementation) ===
                if not TURBOREG_AVAILABLE:
                    raise RuntimeError(
                        "TurboReg is enabled (--use_turboreg) but turboreg_gpu module is not installed. "
                        "Install it with: cd external/TurboReg/bindings && pip install ."
                    )

                # TurboReg parameters from config or defaults
                max_N = getattr(cfg.match, 'turboreg_max_n', 6000)
                tau_length_consis = getattr(cfg.match, 'turboreg_tau_length', 0.012)
                num_pivot = getattr(cfg.match, 'turboreg_num_pivot', 2000)
                radiu_nms = getattr(cfg.match, 'turboreg_radiu_nms', 0.15)
                tau_inlier = getattr(cfg.match, 'turboreg_tau_inlier', cfg.match.dist_th)
                metric_str = getattr(cfg.match, 'turboreg_metric', 'IN')  # "IN", "MAE", or "MSE"

                # Initialize TurboReg
                reger = turboreg_gpu.TurboRegGPU(
                    max_N,           # max_N: Maximum number of correspondences
                    tau_length_consis,  # tau_length_consis: consistency threshold
                    num_pivot,       # num_pivot: Number of pivot points
                    radiu_nms,       # radiu_nms: Radius for NMS
                    tau_inlier,      # tau_inlier: Inlier threshold for post-refinement
                    metric_str       # eval_metric: "IN" / "MAE" / "MSE"
                )

                # Run TurboReg registration
                # Input: matched keypoints (N, 3) on CUDA
                init_pose = reger.run_reg(ss_kpts, tt_kpts)

                # Convert to numpy if needed
                if isinstance(init_pose, torch.Tensor):
                    init_pose = init_pose.detach().cpu().numpy()
            else:
                # === RANSAC Registration ===
                multi_ransac_k = getattr(cfg.match, 'multi_ransac_k', 1)

                ss_np = ss_kpts.detach().cpu().numpy()
                tt_np = tt_kpts.detach().cpu().numpy()
                pcd0 = make_open3d_point_cloud(ss_np, [1, 0.706, 0])
                pcd1 = make_open3d_point_cloud(tt_np, [0, 0.651, 0.929])

                if multi_ransac_k > 1:
                    # Multi-hypothesis RANSAC: run RANSAC on top-K hypotheses' inlier sets
                    scoring_th = getattr(cfg.match, 'scoring_dist_th', cfg.match.dist_th)
                    fixed_sign = diffs < scoring_th
                    fixed_raw_scores = torch.sum(fixed_sign, dim=-1)
                    fixed_scores, _ = self.score_consensus_with_scale_reliability(
                        fixed_sign,
                        corr_weights,
                        corr_parent_ids,
                        corr_parent_q_amb,
                        corr_is_global,
                        scale_rel_debug,
                        fixed_raw_scores,
                    )
                    k = min(multi_ransac_k, len(fixed_scores))
                    top_k_indices = torch.topk(fixed_scores, k).indices

                    best_ransac_pose = None
                    best_ransac_score = -1
                    iter_per_hyp = max(5000, cfg.match.iter_n // multi_ransac_k)

                    for hyp_idx in top_k_indices:
                        hyp_inlier_ind = torch.where(sign[hyp_idx])[0].detach().cpu().numpy()
                        if len(hyp_inlier_ind) < 3:
                            continue

                        corr = o3d.utility.Vector2iVector(
                            np.array([hyp_inlier_ind, hyp_inlier_ind]).T)
                        result = o3d.pipelines.registration.registration_ransac_based_on_correspondence(
                            pcd0, pcd1, corr,
                            cfg.match.dist_th,
                            o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
                            3,
                            [
                                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(
                                    cfg.match.similar_th),
                                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(
                                    cfg.match.dist_th),
                            ],
                            o3d.pipelines.registration.RANSACConvergenceCriteria(
                                iter_per_hyp, cfg.match.confidence),
                        )

                        # Evaluate RANSAC result on full correspondence set
                        T = result.transformation
                        ransac_R = torch.FloatTensor(T[:3, :3]).cuda()
                        ransac_t = torch.FloatTensor(T[:3, 3]).cuda()
                        transformed = ss_kpts @ ransac_R.T + ransac_t
                        ransac_diffs = torch.sqrt(
                            torch.sum((transformed - tt_kpts) ** 2, dim=-1))
                        ransac_score = torch.sum(ransac_diffs < scoring_th).item()

                        if ransac_score > best_ransac_score:
                            best_ransac_score = ransac_score
                            best_ransac_pose = T

                    init_pose = best_ransac_pose if best_ransac_pose is not None \
                        else np.eye(4)
                else:
                    # Single hypothesis RANSAC (original behavior)
                    corr = o3d.utility.Vector2iVector(np.array([inlier_ind, inlier_ind]).T)
                    result = o3d.pipelines.registration.registration_ransac_based_on_correspondence(
                        pcd0,
                        pcd1,
                        corr,
                        cfg.match.dist_th,
                        o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
                        3,
                        [
                            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(
                                cfg.match.similar_th
                            ),
                            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(
                                cfg.match.dist_th
                            ),
                        ],
                        o3d.pipelines.registration.RANSACConvergenceCriteria(
                            cfg.match.iter_n, cfg.match.confidence
                        ),
                    )
                    init_pose = result.transformation

            ransac_timer.toc()

            if cfg.test.pose_refine is True:
                init_pose_tensor = torch.FloatTensor(init_pose.copy()[None]).cuda()
                pose = self.post_refinement(init_pose_tensor, ss_kpts[None], tt_kpts[None])
                pose = pose[0].detach().cpu().numpy()
            else:
                pose = init_pose

            # Trimmed ICP refinement on overlap subset (post-RANSAC)
            icp_refine = getattr(cfg.test, 'icp_refine', False)
            if icp_refine:
              try:
                import time as _time
                _icp_start = _time.time()
                src_np = src_fds_pcd.detach().cpu().numpy()
                tgt_np = tgt_fds_pcd.detach().cpu().numpy()
                voxel_sz = cfg.data.voxel_size_0
                tau_trim = voxel_sz * 3  # Bidirectional NN trim threshold

                # Transform source using current pose to find overlap region
                src_transformed = (pose[:3, :3] @ src_np.T).T + pose[:3, 3]
                src_trans_pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(src_transformed))
                tgt_pcd_full = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(tgt_np))

                # Vectorized NN distance: src_transformed -> target
                src_to_tgt_dist = np.asarray(src_trans_pcd.compute_point_cloud_distance(tgt_pcd_full))
                src_overlap_mask = src_to_tgt_dist < tau_trim

                # Vectorized NN distance: target -> src_transformed (bidirectional trimming)
                tgt_to_src_dist = np.asarray(tgt_pcd_full.compute_point_cloud_distance(src_trans_pcd))
                tgt_overlap_mask = tgt_to_src_dist < tau_trim

                src_overlap = src_np[src_overlap_mask]
                tgt_overlap = tgt_np[tgt_overlap_mask]

                min_overlap_pts = 500
                if len(src_overlap) > min_overlap_pts and len(tgt_overlap) > min_overlap_pts \
                        and _time.time() - _icp_start < 30:  # 30s timeout guard
                    src_pcd_icp = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(src_overlap))
                    tgt_pcd_icp = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(tgt_overlap))
                    src_pcd_icp.estimate_normals(
                        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_sz * 4, max_nn=30))
                    tgt_pcd_icp.estimate_normals(
                        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_sz * 4, max_nn=30))

                    icp_result = o3d.pipelines.registration.registration_icp(
                        src_pcd_icp, tgt_pcd_icp,
                        max_correspondence_distance=voxel_sz * 2,
                        init=pose,
                        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50)
                    )

                    # Acceptance test: evaluate on overlap subset
                    pre_eval = o3d.pipelines.registration.evaluate_registration(
                        src_pcd_icp, tgt_pcd_icp, voxel_sz * 2, pose)
                    post_eval = o3d.pipelines.registration.evaluate_registration(
                        src_pcd_icp, tgt_pcd_icp, voxel_sz * 2, icp_result.transformation)

                    # Accept ICP only if fitness doesn't drop AND RMSE doesn't increase significantly
                    if post_eval.fitness >= pre_eval.fitness * 0.9 and \
                       (post_eval.inlier_rmse <= pre_eval.inlier_rmse * 1.1 or pre_eval.inlier_rmse == 0):
                        pose = icp_result.transformation
              except Exception:
                pass  # ICP failed, keep RANSAC pose
            times = [desc_timer.diff, pose_time_total, ransac_timer.diff]
            
            # Return diagnostic pack if requested
            if return_diagnostics:
                # Prepare diagnostic data
                filtered_matches = np.column_stack([inlier_ind, inlier_ind])  # Filtered by consensus
                hypothesis_counts = raw_inlier_num.detach().cpu().numpy()
                hypotheses = {
                    'R': R.detach().cpu().numpy(),
                    't': t.detach().cpu().numpy(),
                    'inlier_counts': hypothesis_counts,
                    'weighted_scores': weighted_consensus.detach().cpu().numpy(),
                    'best_hypothesis_idx': best_ind if isinstance(best_ind, int) else best_ind.item(),
                    'raw_best_hypothesis_idx': raw_best_ind,
                    'score_debug': copy.deepcopy(score_debug),
                }
                
                diagnostic_pack = {
                    'trans_est': pose,
                    'times': times,
                    'filtered_matches': filtered_matches,
                    'hypotheses': hypotheses,
                    'ss_kpts': ss_kpts.detach().cpu().numpy(),
                    'tt_kpts': tt_kpts.detach().cpu().numpy(),
                    'active_scale_indices': copy.deepcopy(active_scale_indices),
                    'scale_debug': copy.deepcopy(per_scale_debug),
                    'scale_reliability': self.export_scale_reliability_summary(scale_rel_debug),
                }
                return diagnostic_pack
            
            return pose, times

    def apply_oracle_gate_train(
        self, src_fds_pcd, tgt_fds_pcd, src_kpt, tgt_kpt, des_r, src_pack, tgt_pack, is_aligned_to_global_z
    ):
        if self.config.stage != "Desc":
            return src_pack, tgt_pack
        oracle_cfg = getattr(getattr(self.config, "test", None), "oracle_veto", None)
        if oracle_cfg is None or not getattr(oracle_cfg, "enabled", False):
            return src_pack, tgt_pack
        mode = getattr(oracle_cfg, "mode", "hard")
        if mode not in ("soft_desc", "mlp_desc"):
            return src_pack, tgt_pack

        # Reuse the same fusion logic in training with a tighter local descriptor radius.
        local_r = max(float(des_r) * 0.5, 1e-3)
        src_local = self.Desc(src_fds_pcd[None], src_kpt[None], local_r, is_aligned_to_global_z)
        tgt_local = self.Desc(
            tgt_fds_pcd[None], tgt_kpt[None], local_r, is_aligned_to_global_z, None
        )

        tau = float(getattr(oracle_cfg, "tau", 0.01))
        src_fused, _ = self.soft_gate_fuse_desc(src_pack, src_local, tau, use_mlp=(mode == "mlp_desc"))
        tgt_fused, _ = self.soft_gate_fuse_desc(tgt_pack, tgt_local, tau, use_mlp=(mode == "mlp_desc"))
        return src_fused, tgt_fused

    def get_active_scale_indices(self, num_scales):
        scale_cfg = getattr(getattr(self.config, "test", None), "scale_indices", None)
        if scale_cfg is None:
            return list(range(num_scales))
        active = []
        for idx in scale_cfg:
            idx = int(idx)
            if idx < 0 or idx >= num_scales:
                raise ValueError(f"Scale index {idx} out of range for {num_scales} scales")
            active.append(idx)
        active = sorted(set(active))
        if not active:
            raise ValueError("At least one active scale index is required")
        return active

    @staticmethod
    def get_scale_role_name(list_idx, num_scales):
        if list_idx == 0:
            return "global"
        if list_idx == num_scales - 1:
            return "local"
        return "middle"

    @staticmethod
    def align_values_by_nearest(ref_kpts, aux_kpts, aux_values):
        if ref_kpts.shape[0] == aux_kpts.shape[0] and torch.allclose(ref_kpts, aux_kpts):
            return aux_values
        dists = torch.cdist(ref_kpts.unsqueeze(0), aux_kpts.unsqueeze(0)).squeeze(0)
        nn_idx = torch.argmin(dists, dim=-1)
        return aux_values[nn_idx]

    def compute_scale_disagreement_q(
        self, global_pack, local_pack, ref_kpts, global_kpts, local_kpts
    ):
        tau_rho = max(self.scale_reliability_tau_rho, 1e-6)
        q_max = max(self.scale_reliability_q_max, 0.0)

        global_curvature = self.align_values_by_nearest(
            ref_kpts, global_kpts, global_pack["curvature"]
        )
        local_curvature = self.align_values_by_nearest(ref_kpts, local_kpts, local_pack["curvature"])
        local_planarity = self.align_values_by_nearest(
            ref_kpts, local_kpts, self.compute_planarity(local_pack)
        )
        local_density = self.align_values_by_nearest(
            ref_kpts,
            local_kpts,
            local_pack.get("density_confidence", torch.ones_like(local_pack["curvature"])),
        )
        local_residual = self.align_values_by_nearest(
            ref_kpts, local_kpts, local_pack["residual"]
        )
        rho_conf = 1.0 / (1.0 + local_residual / tau_rho)
        q = torch.ones_like(local_curvature)
        if self.scale_reliability_use_curvature:
            q = q * F.relu(local_curvature - global_curvature)
        if self.scale_reliability_use_planarity:
            q = q * local_planarity
        if self.scale_reliability_use_density:
            q = q * local_density
        if self.scale_reliability_use_residual:
            q = q * rho_conf
        if not (
            self.scale_reliability_use_curvature
            or self.scale_reliability_use_planarity
            or self.scale_reliability_use_density
            or self.scale_reliability_use_residual
        ):
            q = torch.zeros_like(local_curvature)
        return q.clamp_(0.0, q_max)

    @staticmethod
    def assign_to_global_parent(ref_kpts, global_kpts):
        if ref_kpts.shape[0] == global_kpts.shape[0] and torch.allclose(ref_kpts, global_kpts):
            return torch.arange(ref_kpts.shape[0], device=ref_kpts.device, dtype=torch.long)
        dists = torch.cdist(ref_kpts.unsqueeze(0), global_kpts.unsqueeze(0)).squeeze(0)
        return torch.argmin(dists, dim=-1)

    @staticmethod
    def parent_topk_mean(values, parent_ids, num_parents, k):
        if values.numel() == 0:
            return torch.zeros(num_parents, device=values.device, dtype=values.dtype)
        parent_ids = parent_ids.to(device=values.device, dtype=torch.long)
        counts = torch.zeros(num_parents, device=values.device, dtype=values.dtype)
        counts.scatter_add_(0, parent_ids, torch.ones_like(values))

        work = values.clone()
        neg_inf = torch.full_like(work, -float("inf"))
        top_sum = torch.zeros(num_parents, device=values.device, dtype=values.dtype)
        for _ in range(max(int(k), 1)):
            top = torch.full(
                (num_parents,), -float("inf"), device=values.device, dtype=values.dtype
            )
            top.scatter_reduce_(0, parent_ids, work, reduce="amax", include_self=True)
            top = torch.where(torch.isfinite(top), top, torch.zeros_like(top))
            top_sum = top_sum + top
            selected = work == top[parent_ids]
            work = torch.where(selected, neg_inf, work)

        denom = torch.clamp(counts, min=1.0, max=float(max(int(k), 1)))
        return torch.where(counts > 0, top_sum / denom, torch.zeros_like(top_sum))

    def compute_descriptor_ambiguity(self, desc):
        num_desc = desc.shape[0]
        if num_desc < 3:
            return torch.zeros(num_desc, device=desc.device, dtype=desc.dtype)
        dist = torch.cdist(desc.unsqueeze(0), desc.unsqueeze(0)).squeeze(0)
        diag_idx = torch.arange(num_desc, device=desc.device)
        dist[diag_idx, diag_idx] = float("inf")
        nn_dist = torch.topk(dist, k=2, dim=-1, largest=False).values
        margin = nn_dist[:, 1] - nn_dist[:, 0]
        tau_margin = max(self.scale_reliability_tau_margin, 1e-6)
        return (1.0 - margin / tau_margin).clamp(0.0, 1.0)

    def compute_fasc_side_parent_state(self, scale_list, kpts_list):
        global_pack = scale_list[0]
        local_pack = scale_list[-1]
        global_kpts = kpts_list[0][0]
        local_kpts = kpts_list[-1][0]
        num_parents = global_kpts.shape[0]

        parent_ids_per_scale = {}
        for list_idx, kpts in enumerate(kpts_list):
            parent_ids_per_scale[list_idx] = self.assign_to_global_parent(kpts[0], global_kpts)

        local_parent_ids = parent_ids_per_scale[len(kpts_list) - 1]
        global_curv_at_local = self.align_values_by_nearest(
            local_kpts, global_kpts, global_pack["curvature"]
        )
        delta_hf_child = (
            F.relu(local_pack["curvature"] - global_curv_at_local)
            / max(self.scale_reliability_tau_hf, 1e-6)
        ).clamp(0.0, 1.0)
        local_density = local_pack.get(
            "density_confidence", torch.ones_like(local_pack["curvature"])
        )
        rho_conf = 1.0 / (
            1.0 + local_pack["residual"] / max(self.scale_reliability_tau_rho, 1e-6)
        )
        q_hf_child = torch.ones_like(delta_hf_child)
        if self.scale_reliability_use_curvature:
            q_hf_child = q_hf_child * delta_hf_child
        if self.scale_reliability_use_planarity:
            q_hf_child = q_hf_child * self.compute_planarity(local_pack)
        if self.scale_reliability_use_density:
            q_hf_child = q_hf_child * local_density
        if self.scale_reliability_use_residual:
            q_hf_child = q_hf_child * rho_conf
        if not (
            self.scale_reliability_use_curvature
            or self.scale_reliability_use_planarity
            or self.scale_reliability_use_density
            or self.scale_reliability_use_residual
        ):
            q_hf_child = torch.zeros_like(delta_hf_child)
        q_hf_parent = self.parent_topk_mean(
            q_hf_child,
            local_parent_ids,
            num_parents,
            self.scale_reliability_q_hf_topk,
        ).clamp(0.0, min(self.scale_reliability_q_max, 1.0))
        ambiguity_parent = self.compute_descriptor_ambiguity(global_pack["desc"])

        return {
            "parent_ids_per_scale": parent_ids_per_scale,
            "q_hf_parent": q_hf_parent,
            "q_amb_parent": torch.zeros_like(q_hf_parent),
            "ambiguity_parent": ambiguity_parent,
            "num_parents": int(num_parents),
        }

    def prepare_fasc_scale_reliability_debug(
        self, src_scale_list, tgt_scale_list, src_kpts_list, tgt_kpts_list, active_scale_indices
    ):
        debug = {
            "mode": "fasc",
            "src": self.compute_fasc_side_parent_state(src_scale_list, src_kpts_list),
            "tgt": self.compute_fasc_side_parent_state(tgt_scale_list, tgt_kpts_list),
            "active_scale_indices": [int(idx) for idx in active_scale_indices],
            "scale_roles": {
                "global": int(active_scale_indices[0]),
                "middle": int(active_scale_indices[1]) if len(active_scale_indices) > 2 else None,
                "local": int(active_scale_indices[-1]),
            },
            "fasc_initialized": False,
            "score_debug": {},
        }
        self.update_fasc_summary(debug)
        return debug

    def update_fasc_summary(self, scale_rel_debug):
        src_state = scale_rel_debug["src"]
        tgt_state = scale_rel_debug["tgt"]
        q_hf = torch.cat([src_state["q_hf_parent"], tgt_state["q_hf_parent"]], dim=0)
        q_amb = scale_rel_debug.get("safe_fasc_pair_q_amb")
        if q_amb is None:
            q_amb = torch.cat([src_state["q_amb_parent"], tgt_state["q_amb_parent"]], dim=0)
        scale_rel_debug.update(
            {
                "q_hf_mean": float(q_hf.mean().item()),
                "q_hf_std": float(q_hf.std(unbiased=False).item()),
                "q_hf_max": float(q_hf.max().item()),
                "q_amb_mean": float(q_amb.mean().item()),
                "q_amb_std": float(q_amb.std(unbiased=False).item()),
                "q_amb_max": float(q_amb.max().item()),
                "pi_l_mean": None,
                "pi_m_mean": None,
                "pi_g_mean": None,
            }
        )

    def prepare_scale_reliability_debug(
        self,
        src_scale_list,
        tgt_scale_list,
        src_kpts_list,
        tgt_kpts_list,
        active_scale_indices,
    ):
        scale_cfg = getattr(self.config, "scale_reliability", None)
        if (
            self.config.stage not in ["test", "FASC"]
            or scale_cfg is None
            or not getattr(scale_cfg, "enabled", False)
            or not getattr(scale_cfg, "use_test_time", True)
            or len(src_scale_list) < 2
        ):
            return None
        mode = getattr(scale_cfg, "mode", "scale_redistribution")
        if mode == "fasc":
            return self.prepare_fasc_scale_reliability_debug(
                src_scale_list,
                tgt_scale_list,
                src_kpts_list,
                tgt_kpts_list,
                active_scale_indices,
            )

        global_list_idx = 0
        local_list_idx = len(src_scale_list) - 1
        src_q_per_scale = {}
        tgt_q_per_scale = {}
        all_q = []
        for list_idx in range(len(src_scale_list)):
            src_q = self.compute_scale_disagreement_q(
                src_scale_list[global_list_idx],
                src_scale_list[local_list_idx],
                src_kpts_list[list_idx][0],
                src_kpts_list[global_list_idx][0],
                src_kpts_list[local_list_idx][0],
            )
            tgt_q = self.compute_scale_disagreement_q(
                tgt_scale_list[global_list_idx],
                tgt_scale_list[local_list_idx],
                tgt_kpts_list[list_idx][0],
                tgt_kpts_list[global_list_idx][0],
                tgt_kpts_list[local_list_idx][0],
            )
            src_q_per_scale[list_idx] = src_q
            tgt_q_per_scale[list_idx] = tgt_q
            all_q.extend([src_q, tgt_q])

        all_q_tensor = torch.cat(all_q, dim=0) if all_q else torch.zeros(1, device=src_scale_list[0]["desc"].device)
        return {
            "mode": getattr(scale_cfg, "mode", "scale_redistribution"),
            "src_q_per_scale": src_q_per_scale,
            "tgt_q_per_scale": tgt_q_per_scale,
            "q_mean": float(all_q_tensor.mean().item()),
            "q_std": float(all_q_tensor.std(unbiased=False).item()),
            "q_max": float(all_q_tensor.max().item()),
            "risk_active_ratio": float((all_q_tensor > 0.01).float().mean().item()),
            "active_scale_indices": [int(idx) for idx in active_scale_indices],
            "scale_roles": {
                "global": int(active_scale_indices[global_list_idx]),
                "middle": int(active_scale_indices[1]) if len(active_scale_indices) > 2 else None,
                "local": int(active_scale_indices[local_list_idx]),
            },
        }

    @staticmethod
    def export_scale_reliability_summary(scale_rel_debug):
        if scale_rel_debug is None:
            return None
        summary = {
            "mode": scale_rel_debug.get("mode"),
            "q_mean": scale_rel_debug.get("q_mean"),
            "q_std": scale_rel_debug.get("q_std"),
            "q_max": scale_rel_debug.get("q_max"),
            "risk_active_ratio": scale_rel_debug.get("risk_active_ratio"),
            "active_scale_indices": copy.deepcopy(scale_rel_debug.get("active_scale_indices")),
            "scale_roles": copy.deepcopy(scale_rel_debug.get("scale_roles")),
        }
        if scale_rel_debug.get("mode") == "fasc":
            summary.update(
                {
                    "Q_hf_mean": scale_rel_debug.get("q_hf_mean"),
                    "Q_hf_std": scale_rel_debug.get("q_hf_std"),
                    "Q_hf_max": scale_rel_debug.get("q_hf_max"),
                    "Q_amb_mean": scale_rel_debug.get("q_amb_mean"),
                    "Q_amb_std": scale_rel_debug.get("q_amb_std"),
                    "Q_amb_max": scale_rel_debug.get("q_amb_max"),
                    "pi_l_mean": scale_rel_debug.get("pi_l_mean"),
                    "pi_m_mean": scale_rel_debug.get("pi_m_mean"),
                    "pi_g_mean": scale_rel_debug.get("pi_g_mean"),
                    "parent_vote_mass_before_mean": scale_rel_debug.get(
                        "parent_vote_mass_before_mean"
                    ),
                    "parent_vote_mass_after_mean": scale_rel_debug.get(
                        "parent_vote_mass_after_mean"
                    ),
                    "top_hypothesis_score_before_weighting": scale_rel_debug.get(
                        "top_hypothesis_score_before_weighting"
                    ),
                    "top_hypothesis_score_after_weighting": scale_rel_debug.get(
                        "top_hypothesis_score_after_weighting"
                    ),
                    "top_hypothesis_score_base": scale_rel_debug.get(
                        "top_hypothesis_score_base"
                    ),
                    "top_hypothesis_safe_fasc_penalty": scale_rel_debug.get(
                        "top_hypothesis_safe_fasc_penalty"
                    ),
                    "safe_fasc_gate": scale_rel_debug.get("safe_fasc_gate"),
                    "safe_fasc_conflict_C": scale_rel_debug.get("safe_fasc_conflict_C"),
                    "safe_fasc_margin_M": scale_rel_debug.get("safe_fasc_margin_M"),
                    "safe_fasc_num_parent_pairs": scale_rel_debug.get(
                        "safe_fasc_num_parent_pairs"
                    ),
                    "score_debug": copy.deepcopy(scale_rel_debug.get("score_debug", {})),
                }
            )
        return summary

    def build_fasc_training_output(self, R, t, scores, score_components, data_source):
        if R.numel() == 0:
            return None
        topk = min(max(self.scale_reliability_train_topk, 1), scores.numel())
        base_scores = score_components["base_scores"]
        valid_ranking_pairs = int((base_scores.detach() > 0).sum().item())
        num_hard_negative_hypotheses = int(max(topk - 1, 0))
        top_indices = torch.topk(base_scores.detach(), k=topk).indices

        gt = data_source["relt_pose"].to(device=R.device, dtype=R.dtype)
        gt_R = gt[:3, :3]
        gt_t = gt[:3, 3]
        hyp_R = R[top_indices]
        hyp_t = t[top_indices]

        rte = torch.norm(hyp_t - gt_t[None], dim=-1)
        trace = torch.diagonal(
            torch.matmul(hyp_R.transpose(-1, -2), gt_R[None]), dim1=-2, dim2=-1
        ).sum(dim=-1)
        cos_angle = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0)
        rre = torch.rad2deg(torch.acos(cos_angle))

        rte_thresh = max(float(getattr(self.config.test, "rte_thresh", 0.3)), 1e-6)
        rre_thresh = max(float(getattr(self.config.test, "rre_thresh", 15.0)), 1e-6)
        pose_error = rte / rte_thresh + rre / rre_thresh
        good_idx = torch.argmin(pose_error.detach()).long()

        top_scores = scores[top_indices]
        pos_score = top_scores[good_idx]
        hard_neg_metric = base_scores[top_indices].detach() * pose_error.detach()
        hard_neg_metric = torch.where(
            torch.arange(topk, device=R.device) == good_idx,
            torch.full_like(hard_neg_metric, -float("inf")),
            hard_neg_metric,
        )
        if topk > 1:
            hard_neg_idx = torch.argmax(hard_neg_metric).long()
            neg_score = top_scores[hard_neg_idx]
        else:
            hard_neg_idx = good_idx
            neg_score = top_scores[good_idx].detach()
        margin = torch.tensor(2.0, device=R.device, dtype=R.dtype)
        rank_loss = F.relu(neg_score - pos_score + margin)

        return {
            "fasc_loss": rank_loss,
            "fasc_pos_score": pos_score.detach(),
            "fasc_neg_score": neg_score.detach(),
            "fasc_good_idx": good_idx,
            "fasc_hard_neg_idx": hard_neg_idx.detach(),
            "fasc_rank_correct": (torch.argmax(top_scores.detach()) == good_idx).float(),
            "fasc_reg": torch.zeros((), device=R.device, dtype=R.dtype),
            "fasc_alpha": self.FASC.penalty_alpha(),
            "fasc_gate": torch.tensor(
                float(score_components.get("gate_active", False)),
                device=R.device,
                dtype=R.dtype,
            ),
            "fasc_best_rte": rte[good_idx].detach(),
            "fasc_best_rre": rre[good_idx].detach(),
            "reranking_candidate_count": torch.tensor(int(scores.numel()), device=R.device),
            "valid_ranking_pairs": torch.tensor(valid_ranking_pairs, device=R.device),
            "num_hard_negative_hypotheses": torch.tensor(
                num_hard_negative_hypotheses, device=R.device
            ),
        }

    def initialize_fasc_parent_weights(self, scale_rel_debug, s_mids, t_mids):
        # Safe-FASC v0 computes ambiguity on parent-pairs after all scales are matched.
        scale_rel_debug["fasc_initialized"] = True

    def finalize_safe_fasc_parent_pairs(
        self, scale_rel_debug, corr_parent_ids, base_corr_weights, fallback_q_amb
    ):
        if (
            scale_rel_debug is None
            or scale_rel_debug.get("mode") != "fasc"
            or corr_parent_ids.numel() == 0
        ):
            return fallback_q_amb

        src_state = scale_rel_debug["src"]
        tgt_state = scale_rel_debug["tgt"]
        num_tgt_parents = int(tgt_state["num_parents"])
        unique_pair_ids, inverse = torch.unique(corr_parent_ids, return_inverse=True)
        pair_mass = torch.zeros(
            unique_pair_ids.numel(),
            device=corr_parent_ids.device,
            dtype=base_corr_weights.dtype,
        )
        pair_mass.scatter_add_(0, inverse, base_corr_weights.to(pair_mass.dtype))
        redundancy = (
            torch.log1p(pair_mass) / np.log1p(max(self.scale_reliability_tau_count, 1e-6))
        ).clamp(0.0, 1.0)

        src_parent_ids = unique_pair_ids // num_tgt_parents
        tgt_parent_ids = unique_pair_ids % num_tgt_parents
        ambiguity = 0.5 * (
            src_state["ambiguity_parent"][src_parent_ids]
            + tgt_state["ambiguity_parent"][tgt_parent_ids]
        )
        uniqueness = torch.maximum(
            src_state["q_hf_parent"][src_parent_ids],
            tgt_state["q_hf_parent"][tgt_parent_ids],
        ).clamp(0.0, 1.0)
        if self.scale_reliability_use_q_amb:
            pair_q_amb = (ambiguity * redundancy * (1.0 - uniqueness)).clamp(0.0, 1.0)
        else:
            pair_q_amb = torch.zeros_like(redundancy)

        per_corr_q_amb = pair_q_amb[inverse]
        scale_rel_debug["safe_fasc_pair_q_amb"] = pair_q_amb
        scale_rel_debug["safe_fasc_pair_mass"] = pair_mass
        scale_rel_debug["safe_fasc_pair_redundancy"] = redundancy
        scale_rel_debug["safe_fasc_num_parent_pairs"] = int(unique_pair_ids.numel())
        self.update_fasc_summary(scale_rel_debug)
        return per_corr_q_amb

    def compute_fasc_corr_weights(self, scale_rel_debug, list_idx, s_mids, t_mids, device):
        src_state = scale_rel_debug["src"]
        tgt_state = scale_rel_debug["tgt"]
        if len(s_mids) == 0:
            return {
                "q_hf_pair_mean": None,
                "q_amb_pair_mean": None,
                "weight_mean": None,
                "weight_min": None,
            }, torch.ones(0, device=device), torch.zeros(
                0, device=device, dtype=torch.long
            ), torch.zeros(0, device=device)

        s_idx = torch.as_tensor(s_mids, device=device, dtype=torch.long)
        t_idx = torch.as_tensor(t_mids, device=device, dtype=torch.long)
        src_parent_ids = src_state["parent_ids_per_scale"][list_idx][s_idx]
        tgt_parent_ids = tgt_state["parent_ids_per_scale"][list_idx][t_idx]
        corr_weights = torch.ones(len(s_mids), device=device, dtype=src_state["q_hf_parent"].dtype)
        q_hf_pair = 0.5 * (
            src_state["q_hf_parent"][src_parent_ids] + tgt_state["q_hf_parent"][tgt_parent_ids]
        )
        pair_parent_ids = src_parent_ids * int(tgt_state["num_parents"]) + tgt_parent_ids

        return {
            "q_hf_pair_mean": float(q_hf_pair.mean().item()),
            "q_amb_pair_mean": None,
            "weight_mean": float(corr_weights.mean().item()),
            "weight_min": float(corr_weights.min().item()),
            "pi_l_mean": None,
            "pi_m_mean": None,
            "pi_g_mean": None,
        }, corr_weights, pair_parent_ids, torch.zeros_like(q_hf_pair)

    def score_consensus_with_scale_reliability(
        self,
        sign,
        corr_weights,
        corr_parent_ids,
        corr_parent_q_amb,
        corr_is_global,
        scale_rel_debug,
        raw_scores,
        return_components=False,
    ):
        base_scores = torch.sum(sign.float() * corr_weights[None], dim=-1)
        components = {
            "base_scores": base_scores,
            "penalty": torch.zeros_like(base_scores),
            "final_scores": base_scores,
            "gate_active": False,
        }
        score_debug = {
            "top_hypothesis_score_before_weighting": float(raw_scores.max().item()),
            "top_hypothesis_score_after_weighting": float(base_scores.max().item()),
            "reranking_candidate_count": int(base_scores.numel()),
        }
        record_debug = (
            scale_rel_debug is not None
            and scale_rel_debug.get("mode") == "fasc"
            and not scale_rel_debug.get("score_debug")
        )
        if scale_rel_debug is not None and scale_rel_debug.get("mode") == "fasc":
            top_scores = torch.topk(base_scores, k=min(2, base_scores.numel())).values
            if top_scores.numel() > 1:
                margin = (top_scores[0] - top_scores[1]) / (torch.abs(top_scores[0]) + 1e-6)
            else:
                margin = torch.tensor(float("inf"), device=base_scores.device, dtype=base_scores.dtype)

            pair_q_amb = scale_rel_debug.get("safe_fasc_pair_q_amb")
            if pair_q_amb is None or pair_q_amb.numel() == 0:
                conflict = torch.zeros((), device=base_scores.device, dtype=base_scores.dtype)
            else:
                k = min(max(self.scale_reliability_gate_topk, 1), pair_q_amb.numel())
                conflict = torch.topk(pair_q_amb, k=k).values.mean()

            gate_active = bool(
                conflict.item() > self.scale_reliability_tau_C
                and margin.item() < self.scale_reliability_tau_M
            )
            final_scores = base_scores
            penalty = torch.zeros_like(base_scores)
            if gate_active and corr_is_global is not None and torch.any(corr_is_global):
                global_mask = corr_is_global.to(device=sign.device, dtype=torch.bool)
                global_q_amb = corr_parent_q_amb[global_mask]
                global_weights = corr_weights[global_mask]
                penalty = torch.sum(
                    sign[:, global_mask].float() * global_weights[None] * global_q_amb[None],
                    dim=-1,
                )
                final_scores = base_scores - self.FASC.penalty_alpha() * penalty
            components = {
                "base_scores": base_scores,
                "penalty": penalty,
                "final_scores": final_scores,
                "gate_active": gate_active,
            }

            score_debug.update(
                {
                    "top_hypothesis_score_after_weighting": float(final_scores.max().item()),
                    "top_hypothesis_score_base": float(base_scores.max().item()),
                    "top_hypothesis_safe_fasc_penalty": float(penalty.max().item()),
                    "safe_fasc_gate": int(gate_active),
                    "safe_fasc_conflict_C": float(conflict.item()),
                    "safe_fasc_margin_M": float(margin.item()),
                    "safe_fasc_penalty_alpha": float(self.FASC.penalty_alpha().detach().item()),
                    "reranking_candidate_count": int(base_scores.numel()),
                }
            )
            if record_debug:
                scale_rel_debug.update(score_debug)
                scale_rel_debug["score_debug"] = copy.deepcopy(score_debug)
            if return_components:
                return final_scores, score_debug, components
            return final_scores, score_debug

        if (
            scale_rel_debug is None
            or scale_rel_debug.get("mode") != "fasc"
            or not self.scale_reliability_use_parent_budget
            or corr_parent_ids.numel() == 0
        ):
            if record_debug:
                scale_rel_debug.update(score_debug)
                scale_rel_debug["score_debug"] = copy.deepcopy(score_debug)
            if return_components:
                return base_scores, score_debug, components
            return base_scores, score_debug

        unique_parent_ids, inverse = torch.unique(corr_parent_ids, return_inverse=True)
        budgeted = torch.zeros_like(base_scores)
        before_masses = []
        after_masses = []
        for parent_pos in range(unique_parent_ids.numel()):
            mask = inverse == parent_pos
            parent_weight = corr_weights[mask]
            parent_mass = parent_weight.sum()
            parent_q_amb = corr_parent_q_amb[mask].mean()
            alpha = self.scale_reliability_alpha_max * parent_q_amb
            denom = torch.pow(torch.clamp(parent_mass, min=1.0), alpha)
            parent_score = torch.sum(sign[:, mask].float() * parent_weight[None], dim=-1) / denom
            budgeted = budgeted + parent_score
            before_masses.append(parent_mass)
            after_masses.append(parent_mass / denom)

        before_tensor = torch.stack(before_masses) if before_masses else torch.zeros(1, device=sign.device)
        after_tensor = torch.stack(after_masses) if after_masses else torch.zeros(1, device=sign.device)
        score_debug.update(
            {
                "top_hypothesis_score_after_weighting": float(budgeted.max().item()),
                "top_hypothesis_score_weighted_no_budget": float(weighted_no_budget.max().item()),
                "parent_vote_mass_before_mean": float(before_tensor.mean().item()),
                "parent_vote_mass_after_mean": float(after_tensor.mean().item()),
                "parent_vote_mass_before_max": float(before_tensor.max().item()),
                "parent_vote_mass_after_max": float(after_tensor.max().item()),
            }
        )
        if record_debug:
            scale_rel_debug.update(score_debug)
            scale_rel_debug["score_debug"] = copy.deepcopy(score_debug)
        if return_components:
            return budgeted, score_debug, {
                "base_scores": base_scores,
                "penalty": torch.zeros_like(base_scores),
                "final_scores": budgeted,
                "gate_active": False,
            }
        return budgeted, score_debug

    def compute_scale_reliability_corr_weights(
        self, scale_rel_debug, list_idx, s_mids, t_mids, device
    ):
        if scale_rel_debug is None:
            return (
                None,
                torch.ones(len(s_mids), device=device),
                torch.zeros(len(s_mids), device=device, dtype=torch.long),
                torch.zeros(len(s_mids), device=device),
            )

        if scale_rel_debug["mode"] == "fasc":
            return self.compute_fasc_corr_weights(scale_rel_debug, list_idx, s_mids, t_mids, device)

        src_q = scale_rel_debug["src_q_per_scale"][list_idx]
        tgt_q = scale_rel_debug["tgt_q_per_scale"][list_idx]
        if len(s_mids) == 0:
            return {
                "q_pair_mean": None,
                "weight_mean": None,
                "weight_min": None,
            }, torch.ones(0, device=src_q.device), torch.zeros(
                0, device=src_q.device, dtype=torch.long
            ), torch.zeros(0, device=src_q.device)

        s_idx = torch.as_tensor(s_mids, device=src_q.device, dtype=torch.long)
        t_idx = torch.as_tensor(t_mids, device=tgt_q.device, dtype=torch.long)
        q_pair = 0.5 * (src_q[s_idx] + tgt_q[t_idx])
        mode = scale_rel_debug["mode"]
        scale_role = self.get_scale_role_name(list_idx, len(scale_rel_debug["active_scale_indices"]))
        corr_weights = torch.ones_like(q_pair)

        if mode == "scale_penalty_global":
            if scale_role == "global":
                corr_weights = torch.exp(-self.scale_reliability_lambda_scale * q_pair)
                corr_weights = corr_weights.clamp(self.scale_reliability_global_min_weight, 1.0)
        elif mode == "scale_redistribution":
            if scale_role == "global":
                corr_weights = torch.exp(-self.scale_reliability_lambda_scale * q_pair)
                corr_weights = corr_weights.clamp(self.scale_reliability_global_min_weight, 1.0)
            elif scale_role == "local":
                corr_weights = 1.0 + self.scale_reliability_gamma_scale * q_pair
                corr_weights = corr_weights.clamp(1.0, self.scale_reliability_local_max_boost)
        elif mode == "scale_softmax_redistribution":
            logits = torch.stack(
                [
                    self.scale_reliability_beta_scale * q_pair,
                    torch.zeros_like(q_pair),
                    -self.scale_reliability_beta_scale * q_pair,
                ],
                dim=-1,
            )
            scale_weights = torch.softmax(logits, dim=-1) * 3.0
            if scale_role == "local":
                corr_weights = scale_weights[:, 0]
            elif scale_role == "middle":
                corr_weights = scale_weights[:, 1]
            else:
                corr_weights = scale_weights[:, 2]
        else:
            raise ValueError(f"Unsupported scale_reliability mode: {mode}")

        corr_weights = corr_weights.to(dtype=src_q.dtype)
        return {
            "q_pair_mean": float(q_pair.mean().item()),
            "weight_mean": float(corr_weights.mean().item()),
            "weight_min": float(corr_weights.min().item()),
        }, corr_weights, torch.zeros(
            len(s_mids), device=src_q.device, dtype=torch.long
        ), torch.zeros(len(s_mids), device=src_q.device)

    def apply_oracle_scale_veto(self, src_scale_list, tgt_scale_list, active_scale_indices):
        oracle_cfg = getattr(getattr(self.config, "test", None), "oracle_veto", None)
        if oracle_cfg is None or not getattr(oracle_cfg, "enabled", False):
            return src_scale_list, tgt_scale_list, {}
        if len(src_scale_list) < 2:
            return src_scale_list, tgt_scale_list, {}

        global_list_idx = 0
        local_list_idx = len(src_scale_list) - 1
        global_scale_idx = int(active_scale_indices[global_list_idx])
        local_scale_idx = int(active_scale_indices[local_list_idx])

        mode = getattr(oracle_cfg, "mode", "hard")
        tau = float(getattr(oracle_cfg, "tau", 0.01))
        replace_keys = tuple(getattr(oracle_cfg, "replace_keys", ("desc", "equi", "R", "rand_axis", "patches")))
        src_global = src_scale_list[global_list_idx]
        src_local = src_scale_list[local_list_idx]
        tgt_global = tgt_scale_list[global_list_idx]
        tgt_local = tgt_scale_list[local_list_idx]

        if mode in ("soft_desc", "mlp_desc"):
            src_scale_list[global_list_idx], src_stats = self.soft_gate_fuse_desc(
                src_global, src_local, tau, use_mlp=(mode == "mlp_desc")
            )
            tgt_scale_list[global_list_idx], tgt_stats = self.soft_gate_fuse_desc(
                tgt_global, tgt_local, tau, use_mlp=(mode == "mlp_desc")
            )
            debug = {
                global_scale_idx: {
                    "src_gate_mean": src_stats["gate_mean"],
                    "tgt_gate_mean": tgt_stats["gate_mean"],
                    "src_gate_active": src_stats["gate_active"],
                    "tgt_gate_active": tgt_stats["gate_active"],
                },
                local_scale_idx: {"mode": "source_local_desc"},
            }
            return src_scale_list, tgt_scale_list, debug

        src_mask = (src_local["curvature"] - src_global["curvature"]) > tau
        tgt_mask = (tgt_local["curvature"] - tgt_global["curvature"]) > tau
        src_scale_list[global_list_idx] = self.replace_scale_features(
            src_global, src_local, src_mask, replace_keys
        )
        tgt_scale_list[global_list_idx] = self.replace_scale_features(
            tgt_global, tgt_local, tgt_mask, replace_keys
        )

        debug = {
            global_scale_idx: int(src_mask.sum().item() + tgt_mask.sum().item()),
            local_scale_idx: 0,
        }
        return src_scale_list, tgt_scale_list, debug

    def soft_gate_fuse_desc(self, global_pack, local_pack, tau, use_mlp=False):
        gate_features, feature_stats = self.compute_structroute_gate_features(
            global_pack, local_pack, tau
        )
        temperature = max(self.oracle_temperature, 1e-6)
        if use_mlp:
            gate_logit = self.oracle_gate(gate_features).squeeze(-1)
        else:
            gate_logit = gate_features.mean(dim=-1)
        gate = torch.sigmoid(gate_logit / temperature).to(global_pack["desc"].dtype)

        fused_pack = dict(global_pack)
        local_desc = local_pack["desc"]
        if self.oracle_adapter_enabled:
            local_desc = self.desc_adapter(local_desc)
        fused_desc = global_pack["desc"] + self.oracle_alpha * gate.unsqueeze(-1) * (
            local_desc - global_pack["desc"]
        )
        fused_pack["desc"] = F.normalize(fused_desc, p=2, dim=-1)
        return fused_pack, {
            "gate_mean": float(gate.mean().item()),
            "gate_active": int((gate > 0.5).sum().item()),
            "feature_dim": int(gate_features.shape[-1]),
            "feature_names": list(self.oracle_cues),
            "feature_stats": feature_stats,
        }

    @staticmethod
    def compute_planarity(scale_pack):
        eigvals = scale_pack.get("eigvals", None)
        if eigvals is None:
            return torch.zeros_like(scale_pack["curvature"])
        lambda1 = eigvals[:, 2]
        lambda2 = eigvals[:, 1]
        lambda3 = eigvals[:, 0]
        return (lambda2 - lambda3) / (lambda1 + 1e-6)

    def compute_structroute_gate_features(self, global_pack, local_pack, tau):
        reference = local_pack["curvature"]
        cue_values = self.compute_structroute_signal_map(global_pack, local_pack, tau)
        selected = [cue_values[name] for name in self.oracle_cues]
        if selected:
            gate_features = torch.stack(selected, dim=-1)
        else:
            gate_features = reference.new_empty((reference.shape[0], 0))
        stats = self.summarize_gate_features(gate_features)
        return gate_features, stats

    def compute_structroute_signal_map(self, global_pack, local_pack, tau):
        eps = 1e-6
        delta_curvature = (local_pack["curvature"] - global_pack["curvature"]) / max(tau, eps)

        global_residual = global_pack["residual"]
        local_residual = local_pack["residual"]
        residual_gain = (local_residual - global_residual) / (global_residual.abs() + eps)

        global_density = global_pack.get("density_confidence", torch.ones_like(delta_curvature))
        local_density = local_pack.get("density_confidence", torch.ones_like(delta_curvature))
        density_gain = local_density - global_density

        global_planarity = self.compute_planarity(global_pack)
        local_planarity = self.compute_planarity(local_pack)
        planarity_gain = local_planarity - global_planarity

        signals = {
            "curvature": delta_curvature,
            "planarity": planarity_gain,
            "density": density_gain,
            "residual": residual_gain,
        }

        global_cov = self.compute_hackel_covariance_cues(global_pack)
        local_cov = self.compute_hackel_covariance_cues(local_pack)
        if global_cov is not None and local_cov is not None:
            for name in STRUCTROUTE_HACKEL_CUES:
                if name in ("sum", "omnivariance", "eigenentropy"):
                    signals[name] = (local_cov[name] - global_cov[name]) / (
                        global_cov[name].abs() + eps
                    )
                else:
                    signals[name] = local_cov[name] - global_cov[name]
        return signals

    @staticmethod
    def compute_hackel_covariance_cues(scale_pack):
        eigvals = scale_pack.get("eigvals", None)
        if eigvals is None:
            return None
        eps = 1e-6
        # torch.linalg.eigvalsh returns ascending eigenvalues mu1 <= mu2 <= mu3.
        # Hackel et al. use lambda_1 >= lambda_2 >= lambda_3 >= 0.
        lambda1 = eigvals[:, 2].clamp_min(eps)
        lambda2 = eigvals[:, 1].clamp_min(eps)
        lambda3 = eigvals[:, 0].clamp_min(eps)
        eig_sum = lambda1 + lambda2 + lambda3
        omnivariance = (lambda1 * lambda2 * lambda3).clamp_min(eps).pow(1.0 / 3.0)
        eigenentropy = -(
            lambda1 * torch.log(lambda1 + eps)
            + lambda2 * torch.log(lambda2 + eps)
            + lambda3 * torch.log(lambda3 + eps)
        )
        return {
            "sum": eig_sum,
            "omnivariance": omnivariance,
            "eigenentropy": eigenentropy,
            "anisotropy": (lambda1 - lambda3) / (lambda1 + eps),
            "planarity": (lambda2 - lambda3) / (lambda1 + eps),
            "linearity": (lambda1 - lambda2) / (lambda1 + eps),
            "surface_variation": lambda3 / (eig_sum + eps),
            "sphericity": lambda3 / (lambda1 + eps),
        }

    @staticmethod
    def summarize_gate_features(gate_features):
        if gate_features.numel() == 0:
            return {
                "mean": None,
                "std": None,
                "min": None,
                "max": None,
                "nan_count": 0,
                "inf_count": 0,
                "outlier_abs_gt_100": 0,
            }
        finite = torch.isfinite(gate_features)
        safe = torch.where(finite, gate_features, torch.zeros_like(gate_features))
        return {
            "mean": float(safe.mean().item()),
            "std": float(safe.std(unbiased=False).item()),
            "min": float(safe.min().item()),
            "max": float(safe.max().item()),
            "nan_count": int(torch.isnan(gate_features).sum().item()),
            "inf_count": int(torch.isinf(gate_features).sum().item()),
            "outlier_abs_gt_100": int((safe.abs() > 100.0).sum().item()),
        }

    @staticmethod
    def replace_scale_features(global_pack, local_pack, veto_mask, replace_keys):
        if veto_mask.numel() == 0 or not torch.any(veto_mask):
            return global_pack
        replaced = {}
        for key, value in global_pack.items():
            if key not in replace_keys:
                replaced[key] = value
                continue
            if key not in local_pack:
                replaced[key] = value
                continue
            mask = veto_mask
            while mask.dim() < value.dim():
                mask = mask.unsqueeze(-1)
            replaced[key] = torch.where(mask, local_pack[key], value)
        return replaced

    def mutual_matching(self, src_des, tgt_des):
        """
        Input
            - src_des:    [M, C]
            - tgt_des:    [N, C]
        Output:
            - s_mids:    [A]
            - t_mids:    [B]
        """
        # mutual knn
        ref = tgt_des.unsqueeze(0)
        query = src_des.unsqueeze(0)
        s_dis, s_idx = KNN(k=1, transpose_mode=True)(ref, query)
        sourceNNidx = s_idx[0, :, 0].detach().cpu().numpy()

        ref = src_des.unsqueeze(0)
        query = tgt_des.unsqueeze(0)
        t_dis, t_idx = KNN(k=1, transpose_mode=True)(ref, query)
        targetNNidx = t_idx[0, :, 0].detach().cpu().numpy()

        # find mutual correspondences
        s_mids = np.where((targetNNidx[sourceNNidx] - np.arange(sourceNNidx.shape[0])) == 0)[0]
        t_mids = sourceNNidx[s_mids]

        return s_mids, t_mids

    def get_matching_indices(self, source, target, relt_pose, search_voxel_size):
        """
        Input
            - source:     [N, 3]
            - target:     [M, 3]
            - relt_pose:  [4, 4]
        Output:
            - match_inds: [C, 2]
        """
        source = transform(source, relt_pose)
        # knn
        ref = target.unsqueeze(0)
        query = source.unsqueeze(0)
        s_dis, s_idx = KNN(k=1, transpose_mode=True)(ref, query)
        sourceNNidx = s_idx[0]
        min_ind = torch.cat([torch.arange(source.shape[0])[:, None].cuda(), sourceNNidx], dim=-1)
        min_val = s_dis.view(-1)
        match_inds = min_ind[min_val < search_voxel_size]

        return match_inds

    def post_refinement(self, initial_trans, src_keypts, tgt_keypts, weights=None):
        """
        [CVPR'21 PointDSC] (https://github.com/XuyangBai/PointDSC)
        Post refinement using the initial transformation matrix, only adopted during testing.
        Input
            - initial_trans: [bs, 4, 4]
            - src_keypts:    [bs, num_corr, 3]
            - tgt_keypts:    [bs, num_corr, 3]
            - weights:       [bs, num_corr]
        Output:
            - final_trans:   [bs, 4, 4]
        """
        assert initial_trans.shape[0] == 1

        inlier_threshold_list = [self.config.match.dist_th] * 20

        previous_inlier_num = 0
        for inlier_threshold in inlier_threshold_list:
            warped_src_keypts = transform(src_keypts, initial_trans)
            L2_dis = torch.norm(warped_src_keypts - tgt_keypts, dim=-1)
            pred_inlier = (L2_dis < inlier_threshold)[0]  # assume bs = 1
            inlier_num = torch.sum(pred_inlier)
            if abs(int(inlier_num - previous_inlier_num)) < 1:
                break
            else:
                previous_inlier_num = inlier_num
            initial_trans = rigid_transform_3d(
                A=src_keypts[:, pred_inlier, :],
                B=tgt_keypts[:, pred_inlier, :],
                ## https://link.springer.com/article/10.1007/s10589-014-9643-2
                # weights=None,
                weights=1 / (1 + (L2_dis / inlier_threshold) ** 2)[:, pred_inlier],
                # weights=((1-L2_dis/inlier_threshold)**2)[:, pred_inlier]
            )
        return initial_trans

    def get_parameter(self):
        return list(self.parameters())


def rigid_transform_3d(A, B, weights=None, weight_threshold=0):
    """
    Input:
        - A:       [bs, num_corr, 3], source point cloud
        - B:       [bs, num_corr, 3], target point cloud
        - weights: [bs, num_corr]     weight for each correspondence
        - weight_threshold: float,    clips points with weight below threshold
    Output:
        - R, t
    """
    bs = A.shape[0]
    if weights is None:
        weights = torch.ones_like(A[:, :, 0])
    weights[weights < weight_threshold] = 0
    # weights = weights / (torch.sum(weights, dim=-1, keepdim=True) + 1e-6)

    # find mean of point cloud
    centroid_A = torch.sum(A * weights[:, :, None], dim=1, keepdim=True) / (
        torch.sum(weights, dim=1, keepdim=True)[:, :, None] + 1e-6
    )
    centroid_B = torch.sum(B * weights[:, :, None], dim=1, keepdim=True) / (
        torch.sum(weights, dim=1, keepdim=True)[:, :, None] + 1e-6
    )

    # subtract mean
    Am = A - centroid_A
    Bm = B - centroid_B

    # construct weight covariance matrix
    Weight = torch.diag_embed(weights)
    H = Am.permute(0, 2, 1) @ Weight @ Bm

    # find rotation
    U, S, Vt = torch.svd(H.cpu())
    U, S, Vt = U.to(weights.device), S.to(weights.device), Vt.to(weights.device)
    delta_UV = torch.det(Vt @ U.permute(0, 2, 1))
    eye = torch.eye(3)[None, :, :].repeat(bs, 1, 1).to(A.device)
    eye[:, -1, -1] = delta_UV
    R = Vt @ eye @ U.permute(0, 2, 1)
    t = centroid_B.permute(0, 2, 1) - R @ centroid_A.permute(0, 2, 1)
    # warp_A = transform(A, integrate_trans(R,t))
    # RMSE = torch.sum( (warp_A - B) ** 2, dim=-1).mean()
    return integrate_trans(R, t)


# TODO
# Modify this functions for calculating des_r


def squared_cdist(x, y):
    """
    Computes the squared Euclidean distance between two sets of points.

    Args:
        x (torch.Tensor): Tensor of shape (N, D)
        y (torch.Tensor): Tensor of shape (M, D)

    Returns:
        torch.Tensor: Squared Euclidean distance matrix of shape (N, M)
    """
    x2 = x.pow(2).sum(dim=-1, keepdim=True)  # (N, 1)
    y2 = y.pow(2).sum(dim=-1, keepdim=True).T  # (1, M)
    xy = torch.matmul(x, y.T)  # (N, M)
    return x2 + y2 - 2 * xy  # Squared Euclidean distance


def density_aware_radius_estimation(
    src_fds_pts,
    src_kpts,
    tgt_fds_pts,
    tgt_kpts,
    min_r=0.0,
    max_r=5.0,
    tolerance=0.01,
    thresholds=[5, 2, 0.5],
):
    """
    This function calculates the radius (des_r) for each keypoint such that the percentage of points
    within that radius matches the specified thresholds.

    Args:
        src_fds_pts (torch.Tensor): Source points of shape (N, 3).
        src_kpts (torch.Tensor): Keypoints of shape (b, num_keypts, 3).
        tgt_fds_pts (torch.Tensor): Target points of shape (M, 3).
        tgt_kpts (torch.Tensor): Keypoints of shape (b, num_keypts, 3).
        min_r (float): Minimum radius threshold.
        max_r (float): Maximum radius threshold.

    Returns:
        list: The calculated des_r values for the given percentages.
    """
    des_r_values = []

    if src_fds_pts.shape[0] > tgt_fds_pts.shape[0]:
        pts = src_fds_pts
        kpts = src_kpts
    else:
        pts = tgt_fds_pts
        kpts = tgt_kpts

    num_pts = pts.shape[0]
    num_kpts = kpts.shape[1]

    if pts.shape[0] > 200000:
        pts = pts[torch.randint(0, pts.shape[0], (200000,))]

    dists_sqr = squared_cdist(kpts, pts)

    # NOTE(hlim): This filtering reduces unnecessary computations by
    # pre-dividing with the maximum possible radius

    dists_sqr = dists_sqr[dists_sqr <= max_r * max_r]

    for threshold in thresholds:
        low, high = min_r, max_r  # Start with a wide search range for des_r
        des_r = 0.0
        while high - low > 1e-3:  # Precision threshold
            des_r = (low + high) / 2.0
            points_within_radius = (
                dists_sqr < des_r * des_r
            ).int()  # Binary mask for points within radius
            percentage = (
                points_within_radius.sum().float() / (num_pts * num_kpts) * 100
            )  # Percentage per keypoint
            percentage = percentage.item()

            if percentage < threshold - tolerance:
                low = des_r  # Increase des_r to capture more points
            elif percentage > threshold + tolerance:
                high = des_r  # Decrease des_r to capture fewer points
            else:
                break  # Close enough to the percentage

        des_r_values.append(round(des_r, 2))  # Round to 2 decimal places for consistency

    return des_r_values
