"""Exercise the published equations with real weights, without CUDA or a dataset."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import open3d
import torch

from config import make_cfg
from dataset.dataloader import collate_fn_descriptor
from demo import example, register
from models.BUFFERX import BufferX, normalize_structroute_cues
from utils.tools import evaluate_registration
from utils import point_ops
from utils.checkpoints import load_stage

ROOT = Path(__file__).resolve().parents[1] / "snapshot/safereg"


class ReleaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        cfg = make_cfg("3DLoMatch")
        cfg.stage = "test"
        cls.model = BufferX(cfg).eval()
        for stage in ("Desc", "Pose", "FASC"):
            load_stage(cls.model, ROOT, stage)

    def test_cue_aliases(self):
        self.assertEqual(normalize_structroute_cues(["all4"]), self.model.oracle_cues)
        self.assertIn("planarity", normalize_structroute_cues("hackel_all"))
        self.assertEqual(normalize_structroute_cues("all").count("planarity"), 1)

    def test_defaults(self):
        for name in (
            "3DMatch",
            "3DLoMatch",
            "Scannetpp_iphone",
            "Scannetpp_faro",
            "TIERS",
            "KITTI",
            "WOD",
            "KAIST",
            "MIT",
            "ETH",
            "Oxford",
        ):
            cfg = make_cfg(name)
            r, q = cfg.test.oracle_veto, cfg.scale_reliability
            self.assertEqual(r.cues, ["curvature", "planarity", "density", "residual"])
            self.assertEqual((r.alpha, r.tau, r.temperature), (0.5, 0.01, 1.0))
            self.assertFalse(q.use_planarity)
            self.assertEqual(
                (q.tau_C, q.tau_M, q.tau_count, q.tau_hf, q.tau_rho), (0.2, 0.04, 8.0, 0.02, 0.05)
            )
        self.assertAlmostEqual(self.model.FASC.penalty_alpha().item(), 0.3222, places=4)

    def test_no_silent_initialization(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(FileNotFoundError):
                load_stage(self.model, root, "FASC")
            path = Path(root) / "FASC"
            path.mkdir()
            torch.save({"Desc.other": torch.zeros(1)}, path / "best.pth")
            with self.assertRaisesRegex(RuntimeError, "raw_alpha"):
                load_stage(self.model, root, "FASC")

    def test_geometry_and_padding(self):
        patches = torch.zeros(2, self.model.Desc.patch_sample, 3)
        patches[0, :6] = torch.cat([torch.eye(3), -torch.eye(3)])
        stats = self.model.Desc.estimate_patch_geometry(patches)
        self.assertAlmostEqual(stats["curvature"][0].item(), 1 / 3, places=5)
        self.assertAlmostEqual(stats["residual"][0].item(), (1 / 3) ** 0.5, places=5)
        self.assertEqual(stats["density_confidence"][0].item(), 6 / patches.size(1))
        for key in ("density_confidence", "curvature", "residual"):
            self.assertEqual(stats[key][1].item(), 0.0)

    @staticmethod
    def packs():
        g = dict(
            curvature=torch.tensor([0.03]),
            eigvals=torch.tensor([[0.0, 1.0, 4.0]]),
            density_confidence=torch.tensor([0.75]),
            residual=torch.tensor([0.1]),
            desc=torch.eye(32)[:1],
        )
        l = dict(
            curvature=torch.tensor([0.04]),
            eigvals=torch.tensor([[0.0, 3.0, 4.0]]),
            density_confidence=torch.tensor([0.5]),
            residual=torch.tensor([0.05]),
            desc=torch.eye(32)[1:2],
        )
        return g, l

    def test_signed_four_cues_and_routed_descriptor(self):
        g, l = self.packs()
        features, _ = self.model.compute_structroute_gate_features(g, l, 0.01)
        torch.testing.assert_close(features, torch.tensor([[1.0, 0.5, -0.25, -0.5]]))
        out, _ = self.model.soft_gate_fuse_desc(g, l, 0.01, use_mlp=True)
        gate = self.model.oracle_gate(features).sigmoid()
        expected = g["desc"] + 0.5 * gate * (self.model.desc_adapter(l["desc"]) - g["desc"])
        torch.testing.assert_close(out["desc"], torch.nn.functional.normalize(expected, dim=-1))

    def test_eq9_is_independent_of_planarity(self):
        g, l = self.packs()
        xyz = torch.zeros(1, 1, 3)
        for middle in (0.0, 3.0):
            l["eigvals"][0, 1] = middle
            state = self.model.compute_fasc_side_parent_state([g, l], [xyz, xyz])
            self.assertAlmostEqual(state["q_hf_parent"].item(), 0.5 * 0.5 / 2, places=6)

    def test_topk_counts_tied_children(self):
        value = self.model.parent_topk_mean(
            torch.tensor([0.2, 0.9, 0.7, 0.9]), torch.tensor([0, 0, 1, 0]), 3, 2
        )
        torch.testing.assert_close(value, torch.tensor([0.9, 0.7, 0.0]))

    def test_global_penalty_and_both_gates(self):
        sign = torch.tensor([[True, False], [False, True]])
        for risk, active in ((0.8, True), (0.2, False), (0.1, False)):
            scores, _, info = self.model.score_consensus_with_scale_reliability(
                sign,
                torch.ones(2),
                torch.arange(2),
                torch.full((2,), risk),
                torch.tensor([True, False]),
                dict(mode="fasc", safe_fasc_pair_q_amb=torch.tensor([risk])),
                sign.sum(-1),
                return_components=True,
            )
            self.assertEqual(info["gate_active"], active)
            self.assertEqual(scores[1].item(), 1.0)
            self.assertAlmostEqual(
                scores[0].item(), 1.0 - (0.3222 * risk if active else 0.0), places=4
            )
            if active:
                (grad,) = torch.autograd.grad(scores.sum(), self.model.FASC.raw_alpha)
                self.assertLess(grad.item(), 0)
        sign[0, 1] = True
        scores, _ = self.model.score_consensus_with_scale_reliability(
            sign,
            torch.ones(2),
            torch.arange(2),
            torch.ones(2),
            torch.tensor([True, False]),
            dict(mode="fasc", safe_fasc_pair_q_amb=torch.ones(1)),
            sign.sum(-1),
        )
        torch.testing.assert_close(scores, torch.tensor([2.0, 1.0]))

    def test_mutual_matching_and_pair_risk(self):
        xyz = torch.zeros(1, 1, 3)
        g, l = self.packs()
        debug = self.model.prepare_fasc_scale_reliability_debug(
            [g, l], [g, l], [xyz, xyz], [xyz, xyz], [0, 2]
        )
        debug["src"]["ambiguity_parent"].fill_(0.8)
        debug["tgt"]["ambiguity_parent"].fill_(0.4)
        debug["src"]["q_hf_parent"].fill_(0.25)
        debug["tgt"]["q_hf_parent"].fill_(0.5)
        risk = self.model.finalize_safe_fasc_parent_pairs(
            debug, torch.zeros(8, dtype=torch.long), torch.ones(8), torch.zeros(8)
        )
        torch.testing.assert_close(risk, torch.full((8,), 0.3))
        a, b = self.model.mutual_matching(torch.eye(3), torch.eye(3).flip(0))
        np.testing.assert_array_equal(a, [0, 1, 2])
        np.testing.assert_array_equal(b, [2, 1, 0])

    def test_cpu_query_padding(self):
        xyz = torch.tensor([[[9.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.1, 0.0, 0.0]]])
        query = torch.tensor([[[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]]])
        ids = point_ops.ball_query(0.3, 4, xyz, query)
        self.assertEqual(ids.tolist(), [[[1, 2, 1, 1], [0, 0, 0, 0]]])

    def test_voxel_levels(self):
        pts = np.eye(3)
        item = dict(
            src_fds_pts=pts,
            tgt_fds_pts=pts,
            src_sds_pts=pts,
            tgt_sds_pts=pts,
            src_id="s",
            tgt_id="t",
            relt_pose=np.eye(4),
            dataset_name="3DMatch",
            voxel_size=0.035,
            first_voxel_size=0.021,
            sphericity=0.0,
            is_aligned_to_global_z=False,
        )
        data = collate_fn_descriptor([item], self.model.config)
        self.assertEqual(data["first_voxel_size"], 0.021)
        self.assertAlmostEqual(data["voxel_sizes"].item(), 0.035)

    def test_first_pair_counts_and_adjacent_pair_does_not(self):
        pairs = np.array([[0, 2], [1, 2], [1, 3]])
        gt = np.repeat(np.eye(4)[None], 3, axis=0)
        info = np.repeat(np.eye(6)[None], 3, axis=0)
        poses = gt.copy()
        poses[2, 0, 3] = 0.4
        precision, recall, flags, _ = evaluate_registration(4, poses, pairs, pairs, gt, info)
        self.assertEqual((precision, recall, flags), (0.5, 0.5, [0, 2, 1]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            evaluate_registration(4, poses, pairs[[0, 0]], pairs, gt, info)

    def test_descriptor_training_reaches_both_modules(self):
        clouds, pose = example()
        a, b = [torch.tensor(np.asarray(c.points), dtype=torch.float32) for c in clouds]
        cfg = make_cfg("3DMatch")
        cfg.stage = "Desc"
        np.random.seed(123)
        torch.manual_seed(123)
        model = BufferX(cfg)
        load_stage(model, ROOT, "Desc")
        output = model(
            dict(
                src_fds_pcd=a,
                tgt_fds_pcd=b,
                src_sds_pcd=a[:25],
                tgt_sds_pcd=b[:25],
                relt_pose=torch.tensor(pose, dtype=torch.float32),
                voxel_sizes=[0.035],
                is_aligned_to_global_z=False,
            )
        )
        from loss.desc_loss import ContrastiveLoss, cdist

        points = output["tgt_kpt"]
        desc = ContrastiveLoss()(output["src_des"], output["tgt_des"], cdist(points, points))[0]
        eqv = torch.nn.functional.cross_entropy(output["equi_score"], output["gt_label"])
        (4 * desc + eqv).backward()
        for layer in (model.oracle_gate[0], model.desc_adapter[1]):
            self.assertGreater(layer.weight.grad.norm().item(), 0)

    def test_outdoor_entry_point(self):
        clouds, _ = example()
        pose = register(clouds, "cpu", 32, scene="outdoor")
        self.assertEqual(pose.shape, (4, 4))
        self.assertTrue(np.isfinite(pose).all())

    def test_cpu_registration(self):
        clouds, truth = example()
        pose = register(clouds, "cpu", 48)
        np.testing.assert_allclose(pose, truth, atol=0.02)


if __name__ == "__main__":
    unittest.main()
