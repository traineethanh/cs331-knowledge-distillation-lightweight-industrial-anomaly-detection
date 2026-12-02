"""Unit and integration tests for Method B: Lite-DSKD."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.anomaly_detection.inference.anomaly_scorer import DSKDAnomalyScorer
from src.anomaly_detection.losses.dskd_loss import DSKDLoss
from src.anomaly_detection.losses.fc_dskd_loss import FCDSKDLoss
from src.anomaly_detection.models.dskd import DSKDModel, DenseDeepFeatureEmbedding
from src.anomaly_detection.models.lite_dskd import LiteDFE, LiteDSKDModel
from src.anomaly_detection.training.trainer import DSKDTrainer
from src.anomaly_detection.utils.profiling import count_parameters, profile_dskd_model


class TestMethodBArchitectureAndEfficiency(unittest.TestCase):
    def test_variants_output_shapes_match_teacher(self) -> None:
        x = torch.randn(2, 3, 256, 256)
        configs = [
            {"width_mult": 1.0, "dfe_type": "lite"},   # B1
            {"width_mult": 0.5, "dfe_type": "dense"},  # B2
            {"width_mult": 0.75, "dfe_type": "lite"},  # B3-0.75
            {"width_mult": 0.50, "dfe_type": "lite"},  # B3-0.50
            {"width_mult": 0.25, "dfe_type": "lite"},  # B3-0.25
        ]
        expected_shapes = [(2, 64, 64, 64), (2, 128, 32, 32), (2, 256, 16, 16)]

        for cfg in configs:
            with self.subTest(cfg=cfg):
                model = LiteDSKDModel(pretrained_teacher=False, **cfg)
                f_t, f_e, f_d = model(x)
                self.assertEqual(len(f_t), 3)
                self.assertEqual(len(f_e), 3)
                self.assertEqual(len(f_d), 3)
                for ft, fe, fd, shape in zip(f_t, f_e, f_d, expected_shapes):
                    self.assertEqual(tuple(ft.shape), shape)
                    self.assertEqual(tuple(fe.shape), shape)
                    self.assertEqual(tuple(fd.shape), shape)

    def test_lite_dfe_parameter_reduction_over_95_percent(self) -> None:
        dense_dfe = DenseDeepFeatureEmbedding(has_f3_conv=True)
        lite_dfe_full = LiteDFE(in_channels=(64, 128, 256), width_mult=1.0)
        lite_dfe_half = LiteDFE(in_channels=(32, 64, 128), width_mult=0.5)

        dense_params = count_parameters(dense_dfe)
        lite_full_params = count_parameters(lite_dfe_full)
        lite_half_params = count_parameters(lite_dfe_half)

        self.assertLess(lite_full_params, dense_params * 0.05)
        self.assertLess(lite_half_params, dense_params * 0.02)

    def test_b3_050_params_and_flops_reduction(self) -> None:
        b0 = DSKDModel(pretrained_teacher=False)
        b3 = LiteDSKDModel(pretrained_teacher=False, width_mult=0.50, dfe_type="lite")

        b0_prof = profile_dskd_model(b0, img_size=256, batch_size=1, warmup=1, iters=2, device="cpu")
        b3_prof = profile_dskd_model(b3, img_size=256, batch_size=1, warmup=1, iters=2, device="cpu")

        # B3-0.50 trainable params < 2.0M and total params < 5.0M
        self.assertLess(b3_prof["trainable_params"], 2_000_000)
        self.assertLess(b3_prof["total_params"], 5_000_000)
        # FLOPs reduced by > 50% compared to B0-Clean
        self.assertLess(b3_prof["flops_g"], b0_prof["flops_g"] * 0.50)
        # Inference head pruning removes proj_e
        self.assertLess(b3.active_inference_parameters(use_encoder_branch=False), b3_prof["total_params"])


class TestMethodBTrainingAndCompatibility(unittest.TestCase):
    def test_parameter_groups_disjoint_and_complete(self) -> None:
        model = LiteDSKDModel(pretrained_teacher=False, width_mult=0.50, dfe_type="lite")
        enc_params = model.get_encoder_params()
        dec_params = model.get_decoder_system_params()

        enc_ids = {id(p) for p in enc_params}
        dec_ids = {id(p) for p in dec_params}
        all_trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}

        self.assertEqual(len(enc_ids & dec_ids), 0)
        self.assertEqual(enc_ids | dec_ids, all_trainable_ids)
        self.assertTrue(all(not p.requires_grad for p in model.teacher.parameters()))

    def test_end_to_end_trainer_and_scorer(self) -> None:
        model = LiteDSKDModel(pretrained_teacher=False, width_mult=0.50, dfe_type="lite")
        loss_fn = DSKDLoss(loss_lambda=0.1)

        train_imgs = torch.randn(4, 3, 256, 256)
        val_imgs = torch.randn(2, 3, 256, 256)
        train_loader = DataLoader(TensorDataset(train_imgs), batch_size=2, shuffle=False)
        val_loader = DataLoader(TensorDataset(val_imgs), batch_size=2, shuffle=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = DSKDTrainer(
                model=model,
                loss_fn=loss_fn,
                device=torch.device("cpu"),
                checkpoint_dir=Path(tmpdir),
            )
            fit_result = trainer.fit(train_loader=train_loader, val_loader=val_loader, epochs=2, val_frequency=1)
            self.assertEqual(len(fit_result["history"]["train_loss_total"]), 2)
            self.assertTrue((Path(tmpdir) / "best_checkpoint.pth").exists())

        scorer = DSKDAnomalyScorer(img_size=256)
        maps, scores = scorer.predict_batch(model, val_imgs)
        self.assertEqual(maps.shape, (2, 256, 256))
        self.assertEqual(scores.shape, (2,))

    def test_plug_and_play_with_method_a_loss_c1(self) -> None:
        model = LiteDSKDModel(pretrained_teacher=False, width_mult=0.50, dfe_type="lite")
        fc_loss = FCDSKDLoss()
        x = torch.randn(2, 3, 256, 256)
        f_t, f_e, f_d = model(x)
        loss_dict = fc_loss(f_t, f_e, f_d, epoch=1)
        self.assertTrue(torch.isfinite(loss_dict["loss_total"]))
        loss_dict["loss_total"].backward()


if __name__ == "__main__":
    unittest.main()
