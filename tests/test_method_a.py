"""Unit and Integration Tests for Method A (FC-DSKD).

Verifies:
1. Mathematical invariants of Contextual Patch & Spatial-Focal Weighting.
2. Gradient isolation and stop-gradient protocol of Module A2.
3. Zero-parameter addition contract (+0.00M learnable parameters).
4. Normal-Validation calibration & rectified Z-score fusion (Module A3).
5. Visualizer components output generation.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.anomaly_detection.inference.calibrated_scorer import (
    FCDSKDAnomalyScorer,
    NormalCalibrator,
)
from src.anomaly_detection.losses.fc_dskd_loss import (
    CrossStudentConsistencyLoss,
    FCDSKDLoss,
    SpatialFocalContextualLoss,
    compute_contextual_patch_features,
    compute_fc_layer_discrepancy,
    compute_spatial_focal_weights,
)
from src.anomaly_detection.models.dskd import DSKDModel
from src.anomaly_detection.visualization.anomaly_map_visualizer import AnomalyMapVisualizer
from src.anomaly_detection.visualization.training_visualizer import TrainingVisualizer


class TestMethodAMathematicsAndLoss(unittest.TestCase):
    """Verifies mathematical properties and loss formulations of Method A."""

    def setUp(self) -> None:
        torch.manual_seed(42)
        np.random.seed(42)
        self.device = torch.device("cpu")
        self.batch_size = 2
        self.channels = [64, 128, 256]
        self.spatial = [(64, 64), (32, 32), (16, 16)]

        # Synthetic multi-scale features
        self.f_t = [torch.randn(self.batch_size, c, h, w, device=self.device) for c, (h, w) in zip(self.channels, self.spatial)]
        self.f_e = [torch.randn(self.batch_size, c, h, w, device=self.device, requires_grad=True) for c, (h, w) in zip(self.channels, self.spatial)]
        self.f_d = [torch.randn(self.batch_size, c, h, w, device=self.device, requires_grad=True) for c, (h, w) in zip(self.channels, self.spatial)]

    def test_contextual_patch_features(self) -> None:
        """Tests local contextual representation (Eq. A2)."""
        x = torch.randn(2, 64, 32, 32)
        g = compute_contextual_patch_features(x, kernel_size=3)

        self.assertEqual(g.shape, x.shape)
        # Check Unit-L2 norm: norm across channel dim should be ~ 1.0
        norms = torch.norm(g, p=2, dim=1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))

    def test_spatial_focal_weights(self) -> None:
        """Tests self-normalized spatial focal weighting (Eq. A6)."""
        m = torch.rand(2, 1, 32, 32) * 2.0  # discrepancy map

        # Test gamma = 1.0
        w = compute_spatial_focal_weights(m, gamma=1.0, max_weight=5.0)
        self.assertEqual(w.shape, m.shape)
        self.assertFalse(w.requires_grad, "Focal weights must have detached gradients!")
        self.assertTrue(torch.all(w >= 0.0), "Focal weights must be strictly non-negative!")

        # Check that spatial mean is normalized to ~ 1.0 per sample
        spatial_means = torch.mean(w, dim=(2, 3))
        self.assertTrue(torch.allclose(spatial_means, torch.ones_like(spatial_means), atol=1e-4))

        # Test degeneration when gamma = 0.0: should return all 1.0
        w_deg = compute_spatial_focal_weights(m, gamma=0.0)
        self.assertTrue(torch.allclose(w_deg, torch.ones_like(w_deg)))

    def test_spatial_focal_loss_forward(self) -> None:
        """Tests SpatialFocalContextualLoss forward pass and shapes."""
        loss_fn = SpatialFocalContextualLoss(loss_lambda=0.1, omega_ctx=0.5, gamma=1.0)
        loss, maps, weights = loss_fn(self.f_t, self.f_e)

        self.assertTrue(torch.is_tensor(loss))
        self.assertGreater(loss.item(), 0.0)
        self.assertEqual(len(maps), 3)
        self.assertEqual(len(weights), 3)

        for k in range(3):
            self.assertEqual(maps[k].shape, (self.batch_size, 1, self.spatial[k][0], self.spatial[k][1]))
            self.assertEqual(weights[k].shape, (self.batch_size, 1, self.spatial[k][0], self.spatial[k][1]))

    def test_cross_student_consistency_loss_gradient_isolation(self) -> None:
        """Verifies Module A2: Asymmetric stop-gradient ensures S_e receives zero gradient."""
        loss_fn = CrossStudentConsistencyLoss(loss_lambda=0.1, omega_ctx=0.5)

        # Clear gradients
        for f in self.f_e + self.f_d:
            if f.grad is not None:
                f.grad.zero_()

        loss, maps_ed = loss_fn(self.f_e, self.f_d)
        self.assertGreater(loss.item(), 0.0)

        # Backward pass
        loss.backward()

        # Check gradients: S_d should have gradients, S_e must have NO gradients
        for k in range(3):
            self.assertIsNotNone(self.f_d[k].grad, f"Decoder feature stage {k} must receive gradient!")
            self.assertGreater(torch.sum(torch.abs(self.f_d[k].grad)).item(), 0.0)
            self.assertIsNone(self.f_e[k].grad, f"Encoder feature stage {k} must NOT receive gradient (asymmetric stop-gradient violated)!")

    def test_fc_dskd_loss_beta_warmup(self) -> None:
        """Verifies linear beta warmup schedule for cross-student consistency."""
        loss_fn = FCDSKDLoss(beta_max=0.15, warmup_epochs=20)

        self.assertAlmostEqual(loss_fn.get_current_beta(epoch=0), 0.0)
        self.assertAlmostEqual(loss_fn.get_current_beta(epoch=10), 0.075)
        self.assertAlmostEqual(loss_fn.get_current_beta(epoch=20), 0.15)
        self.assertAlmostEqual(loss_fn.get_current_beta(epoch=50), 0.15)

    def test_fc_dskd_unified_loss(self) -> None:
        """Verifies complete FCDSKDLoss output dictionary and components."""
        loss_fn = FCDSKDLoss(loss_lambda=0.1, omega_ctx=0.5, gamma=1.0, beta_max=0.15)
        loss_dict = loss_fn(self.f_t, self.f_e, self.f_d, epoch=10)

        self.assertIn("loss_e", loss_dict)
        self.assertIn("loss_d", loss_dict)
        self.assertIn("loss_ed", loss_dict)
        self.assertIn("beta", loss_dict)
        self.assertIn("loss_total", loss_dict)

        self.assertGreater(loss_dict["loss_e"].item(), 0.0)
        self.assertGreater(loss_dict["loss_d"].item(), 0.0)
        self.assertGreater(loss_dict["loss_ed"].item(), 0.0)


class TestMethodAInferenceAndCalibration(unittest.TestCase):
    """Verifies NormalCalibrator, FCDSKDAnomalyScorer, and Top-q% aggregation."""

    def setUp(self) -> None:
        torch.manual_seed(42)
        np.random.seed(42)
        self.temp_dir = tempfile.mkdtemp()
        self.model = DSKDModel(pretrained_teacher=False, has_f3_conv=True, detach_dfe_input=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_normal_calibrator_fit_and_save(self) -> None:
        """Verifies that NormalCalibrator fits empirical statistics on normal data without NaNs."""
        # Create synthetic normal validation dataloader
        dummy_images = torch.randn(4, 3, 256, 256)
        dataset = TensorDataset(dummy_images)
        loader = DataLoader(dataset, batch_size=2)

        calibrator = NormalCalibrator(min_sigma=1e-3)
        stats = calibrator.fit(self.model, loader)

        self.assertGreater(len(stats), 0)
        for key, s in stats.items():
            self.assertIn("mean", s)
            self.assertIn("std", s)
            self.assertGreater(s["std"], 0.0)
            self.assertFalse(np.isnan(s["mean"]))
            self.assertFalse(np.isnan(s["std"]))

        # Verify save and load
        save_file = Path(self.temp_dir) / "calibration_stats.json"
        calibrator.save(save_file)
        self.assertTrue(save_file.exists())

        loaded_calibrator = NormalCalibrator()
        loaded_stats = loaded_calibrator.load(save_file)
        self.assertEqual(stats.keys(), loaded_stats.keys())

    def test_calibrated_scorer_shapes_and_components(self) -> None:
        """Verifies FCDSKDAnomalyScorer multi-scale fusion and component extraction."""
        calibrator = NormalCalibrator()
        scorer = FCDSKDAnomalyScorer(
            calibrator=calibrator,
            img_size=256,
            loss_lambda=0.1,
            omega_ctx=0.5,
            alpha_weights=(0.4, 0.6, 0.8),
            eta_concordance=0.3,
            rho_tail=0.001,
            gaussian_sigma=4.0,
            use_calibration=False,
        )

        test_images = torch.randn(2, 3, 256, 256)
        maps, scores, components = scorer.predict_batch(self.model, test_images, return_components=True)

        self.assertEqual(maps.shape, (2, 256, 256))
        self.assertEqual(scores.shape, (2,))
        self.assertFalse(np.isnan(maps).any(), "Anomaly maps contain NaN!")
        self.assertFalse(np.isnan(scores).any(), "Image scores contain NaN!")
        self.assertIn("m_te_accum", components)
        self.assertIn("m_td_accum", components)

    def test_tail_fraction_scoring(self) -> None:
        """Verifies tail-fraction aggregation behaves as expected."""
        calibrator = NormalCalibrator()
        scorer = FCDSKDAnomalyScorer(calibrator=calibrator, rho_tail=0.001)

        # Create synthetic map with one large peak and mostly zeros
        test_map = np.zeros((256, 256), dtype=np.float32)
        test_map[100:108, 100:108] = 5.0  # 64 pixels with value 5.0

        # rho_tail = 0.001 -> k = 65 pixels
        score_tail = scorer.compute_tail_fraction_score(test_map, rho_tail=0.001)
        self.assertGreater(score_tail, 0.0)
        self.assertLessEqual(score_tail, 5.0)

        # Degenerate max score (rho_tail = 0.0)
        score_max = scorer.compute_tail_fraction_score(test_map, rho_tail=0.0)
        self.assertAlmostEqual(score_max, 5.0)


class TestMethodAParameterAndVisualInvariants(unittest.TestCase):
    """Verifies the Zero Parameter Addition contract and visualization rendering."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_zero_parameter_addition_contract(self) -> None:
        """Verifies that Method A adds exactly +0.00M learnable parameters to DSKD."""
        model = DSKDModel(pretrained_teacher=False, has_f3_conv=True)

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # Trainable parameters are exactly S_e (2,782,784) + DFE (3,657,216) + S_d (3,325,824) = 9,765,824
        # Teacher is frozen (2,782,784)
        # Total = 12,548,608
        self.assertEqual(trainable_params, 9765824)
        self.assertEqual(total_params, 12548608)

        # Instantiating Method A losses and scorers adds 0 parameters to the model
        loss_fn = FCDSKDLoss()
        loss_params = list(loss_fn.parameters())
        self.assertEqual(len(loss_params), 0, "Method A loss functions must have 0 learnable parameters!")

    def test_training_visualizer_rendering(self) -> None:
        """Verifies that TrainingVisualizer creates valid image charts."""
        vis = TrainingVisualizer()
        history = {
            "epoch": list(range(1, 11)),
            "train_loss_e": [0.8 - 0.05 * i for i in range(10)],
            "train_loss_d": [0.9 - 0.05 * i for i in range(10)],
            "train_loss_ed": [0.4 - 0.02 * i for i in range(10)],
            "train_loss_total": [1.7 - 0.1 * i for i in range(10)],
            "beta": [0.015 * i for i in range(10)],
            "val_loss_total": [1.75 - 0.09 * i for i in range(10)],
        }

        save_path = Path(self.temp_dir) / "training_curves.png"
        vis.plot_training_curves(history, save_path=save_path)
        self.assertTrue(save_path.exists())
        self.assertGreater(save_path.stat().st_size, 1000)

    def test_anomaly_map_visualizer_rendering(self) -> None:
        """Verifies that AnomalyMapVisualizer produces qualitative comparison grids."""
        vis = AnomalyMapVisualizer()

        n = 2
        images = np.random.rand(n, 256, 256, 3).astype(np.float32)
        gt_masks = (np.random.rand(n, 256, 256) > 0.9).astype(np.int32)
        base_maps = np.random.rand(n, 256, 256).astype(np.float32)
        fc_maps = np.random.rand(n, 256, 256).astype(np.float32)

        save_path = Path(self.temp_dir) / "qualitative_comparison.png"
        vis.create_comparison_grid(
            images=images,
            gt_masks=gt_masks,
            baseline_maps=base_maps,
            method_a_maps=fc_maps,
            sample_indices=[0, 1],
            save_path=save_path,
            category="test_category",
        )
        self.assertTrue(save_path.exists())
        self.assertGreater(save_path.stat().st_size, 1000)

    def test_fc_trainer_selects_best_only_on_val_epochs_and_calibrates_best(self) -> None:
        """Regression test: best checkpoint must be selected strictly on val epochs (not train epochs)
        and post-training calibration must run on best_checkpoint weights."""
        from src.anomaly_detection.training.fc_trainer import FCDSKDTrainer

        torch.manual_seed(42)
        model = DSKDModel(pretrained_teacher=False, has_f3_conv=True, detach_dfe_input=True)
        loss_fn = FCDSKDLoss(loss_lambda=0.1, omega_ctx=0.5, gamma=1.0, beta_max=0.15, warmup_epochs=2)

        train_imgs = torch.randn(2, 3, 64, 64)
        val_imgs = torch.randn(2, 3, 64, 64)
        train_loader = DataLoader(TensorDataset(train_imgs), batch_size=2)
        val_loader = DataLoader(TensorDataset(val_imgs), batch_size=2)

        trainer = FCDSKDTrainer(
            model=model,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            checkpoint_dir=self.temp_dir,
            auto_visualize=True,
        )
        res = trainer.fit(train_loader=train_loader, val_loader=val_loader, epochs=3, val_frequency=2)
        val_hist = res["history"]["val_loss_total"]
        # Epoch 1 is non-val -> None; Epochs 2 and 3 are val epochs -> float
        self.assertIsNone(val_hist[0])
        self.assertIsNotNone(val_hist[1])
        self.assertIsNotNone(val_hist[2])

        best_ckpt = torch.load(Path(self.temp_dir) / "best_checkpoint.pth", map_location="cpu", weights_only=False)
        self.assertIn(best_ckpt["epoch"], (2, 3))
        self.assertAlmostEqual(res["best_val_loss"], min(val_hist[1], val_hist[2]), places=6)

    def test_profile_dskd_model_exact_counts(self) -> None:
        """Regression test: profile_dskd_model reports exact params and FLOPs for DSKDModel."""
        from src.anomaly_detection.utils.profiling import profile_dskd_model

        model = DSKDModel(pretrained_teacher=False, has_f3_conv=True)
        info = profile_dskd_model(model, img_size=256, batch_size=1, warmup=1, iters=2, device="cpu")
        self.assertEqual(info["total_params"], 12548608)
        self.assertEqual(info["trainable_params"], 9765824)
        self.assertAlmostEqual(info["flops_g"], 13.7867, places=3)
        self.assertAlmostEqual(info["macs_g"], 6.8933, places=3)


if __name__ == "__main__":
    unittest.main()
