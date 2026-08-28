from easydict import EasyDict as edict


class IndoorBaseConfig:
    def __init__(self):
        self._C = edict()

        # Data
        self._C.data = edict()
        self._C.data.dataset = ""
        self._C.data.root = ""
        self._C.data.downsample = 0.02
        self._C.data.voxel_size_0 = 0.035
        self._C.data.voxel_size_1 = self._C.data.voxel_size_0
        self._C.data.max_numPts = 30000
        self._C.data.manual_seed = 123

        # Training
        self._C.train = edict()
        self._C.train.epoch = 10
        self._C.train.max_iter = 50000
        self._C.train.batch_size = 1
        self._C.train.num_workers = 4
        self._C.train.pos_num = 512
        self._C.train.augmentation_noise = 0.001
        self._C.train.pretrain_model = ""
        self._C.train.all_stage = ["Desc", "Pose"]

        # Test
        self._C.test = edict()
        self._C.test.experiment_id = "safereg"
        self._C.test.pose_refine = False
        self._C.test.icp_refine = True  # Trimmed ICP refinement on overlap subset

        # Evaluation thresholds
        self._C.test.rte_thresh = 0.3  # RTE threshold for indoor datasets (3DMatch benchmark standard)
        self._C.test.rre_thresh = 15.0  # RRE threshold for indoor datasets
        self._C.test.oracle_veto = edict()
        self._C.test.oracle_veto.enabled = True
        self._C.test.oracle_veto.mode = "mlp_desc"
        self._C.test.oracle_veto.hidden_dim = 16
        self._C.test.oracle_veto.adapter_enabled = True
        self._C.test.oracle_veto.alpha = 0.5
        self._C.test.oracle_veto.temperature = 1.0
        # StructRoute curvature normalization scale (tau_c^route in the paper).
        self._C.test.oracle_veto.tau = 0.01
        self._C.test.oracle_veto.cues = ["curvature", "planarity", "density", "residual"]
        self._C.test.oracle_veto.replace_keys = ["desc", "equi", "R", "rand_axis", "patches"]
        self._C.scale_reliability = edict()
        self._C.scale_reliability.enabled = True
        self._C.scale_reliability.mode = "fasc"
        self._C.scale_reliability.use_test_time = True
        self._C.scale_reliability.use_train_weight = False
        self._C.scale_reliability.detach_Q = True
        self._C.scale_reliability.Q_max = 1.0
        self._C.scale_reliability.tau_rho = 0.05
        self._C.scale_reliability.tau_hf = 0.02
        self._C.scale_reliability.lambda_scale = 0.5
        self._C.scale_reliability.gamma_scale = 0.1
        self._C.scale_reliability.beta_scale = 1.0
        self._C.scale_reliability.eta_scale = 1.0
        self._C.scale_reliability.temperature = 1.0
        self._C.scale_reliability.global_min_weight = 0.2
        self._C.scale_reliability.local_max_boost = 1.2
        self._C.scale_reliability.local_max_weight = 0.6
        self._C.scale_reliability.normalize_loss_weight = True
        self._C.scale_reliability.use_q_hf = True
        self._C.scale_reliability.use_q_amb = True
        self._C.scale_reliability.use_parent_budget = False
        self._C.scale_reliability.q_hf_topk = 4
        self._C.scale_reliability.tau_margin = 0.05
        self._C.scale_reliability.tau_count = 8.0
        self._C.scale_reliability.alpha_max = 0.5
        # Eq. (9) omits planarity. StructRoute still uses all four cues.
        self._C.scale_reliability.use_planarity = False
        self._C.scale_reliability.budget_eps = 1e-6
        self._C.scale_reliability.penalty_alpha = 0.05
        self._C.scale_reliability.penalty_alpha_max = 0.05
        self._C.scale_reliability.gate_topk = 8
        self._C.scale_reliability.tau_C = 0.20
        # Final paper setting: hypothesis-margin threshold.
        self._C.scale_reliability.tau_M = 0.04
        self._C.scale_reliability.train_topk = 5
        self._C.scale_reliability.lambda_reg = 0.01

        # Optimizer
        self._C.optim = edict()
        self._C.optim.lr = {"Desc": 0.001, "Pose": 0.001, "FASC": 0.001}
        self._C.optim.lr_decay = 0.50
        self._C.optim.weight_decay = 1e-6
        self._C.optim.scheduler_interval = {"Desc": 2, "Pose": 1, "FASC": 2}

        # Multi-scale patch embedder
        self._C.patch = edict()
        self._C.patch.des_r = 0.3  # For training
        self._C.patch.num_points_per_patch = 512
        self._C.patch.num_fps = 1500
        self._C.patch.rad_n = 3
        self._C.patch.azi_n = 20
        self._C.patch.ele_n = 7
        self._C.patch.delta = 0.8
        self._C.patch.voxel_sample = 10
        self._C.patch.num_scales = 3
        self._C.patch.is_aligned_to_global_z = False

        # Threshold should be setted in decreasing order
        self._C.patch.search_radius_thresholds = [5, 2, 0.5]
        self._C.patch.num_points_radius_estimate = 2000

        # Hierarchical inlier search & RANSAC
        self._C.match = edict()
        self._C.match.dist_th = 0.10
        self._C.match.inlier_th = 1 / 3
        self._C.match.similar_th = 0.8
        self._C.match.confidence = 0.999
        self._C.match.iter_n = 50000

        # SDS (Spatial Distribution Score) hypothesis selection
        self._C.match.use_sds = False          # SDS hurts BUFFER-X (Exp #9: -1.70% RMSE Recall)
        self._C.match.use_sds_coverage = True  # True: full SDS with coverage, False: v1 (no coverage)
        self._C.match.sds_top_k = 256          # Top-K pre-filtering for coverage computation
        self._C.match.sds_min_inliers = 10     # Minimum inliers required

        # Multi-hypothesis RANSAC: try top-K hypotheses' inlier sets
        self._C.match.multi_hyp_k = 5          # K=1 is baseline (disabled), K>1 enables multi-hyp

        # Hypothesis scoring threshold for multi_hyp_k selection
        # dist_th (0.10m) used for RANSAC. Scoring can use a different (tighter) threshold.
        self._C.match.scoring_dist_th = 0.10  # Same as dist_th (0.05 too aggressive: Exp #15 → 73.69%)

        # Multi-hypothesis RANSAC: run RANSAC on top-K hypotheses' inlier sets
        # K=1 disables (default behavior). K>1 runs K RANSACs and picks best.
        self._C.match.multi_ransac_k = 5  # Number of hypotheses to try RANSAC on (K=5 optimal)

        # TurboReg GPU configuration (original C++ implementation)
        self._C.match.use_turboreg = False  # Set to True to enable TurboReg GPU
        self._C.match.turboreg_max_n = 6000  # Maximum number of correspondences
        self._C.match.turboreg_tau_length = 0.012  # Length consistency threshold
        self._C.match.turboreg_num_pivot = 2000  # Number of pivot points (K_1)
        self._C.match.turboreg_radiu_nms = 0.15  # Radius for NMS (avoiding instability)
        self._C.match.turboreg_tau_inlier = 0.1  # Inlier threshold for post-refinement
        self._C.match.turboreg_metric = "IN"  # Metric type: "IN" (Inlier Number), "MAE", or "MSE"

    def get_cfg(self):
        return self._C
