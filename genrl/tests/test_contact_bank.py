"""Exercise the sampler and guide split without a learned checkpoint."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from genrl.contact.bank import export_guides, load_pairs
from genrl.contact.flow import Adapter, condition, generate, stance_channels
from genrl.contact.metrics import errors


class ToyFlow:
    def time_grid(self, steps, device, dtype):
        return torch.linspace(0.01, 0.99, steps, device=device, dtype=dtype)

    def predict(self, x, t, geom):
        return x * 0.0


class ToyFK:
    limits = torch.tensor([[-5.0, 5.0]] * 53)

    def __call__(self, x, clearance):
        fingers = x[..., 1:4].unsqueeze(-2).expand(-1, -1, 12, 3)
        arm = fingers + 2
        return fingers, arm, arm


class BankTest(unittest.TestCase):
    def test_mask_and_noise(self):
        torch.manual_seed(15)
        x = torch.zeros(2, 10, 130)
        x[:, :, 56] = x[:, :, 60] = x[:, :, 65] = x[:, :, 69] = 1
        x[:, :, 0] = torch.arange(10) * 0.02
        x[:, :, 53] = torch.arange(10) * 0.01
        mask = stance_channels(["hip"] + ["arm"] * 52, "cpu")
        target = torch.full((2, 2, 3), 0.05)
        active = torch.ones(2, 2, dtype=torch.bool)
        adapter = Adapter().requires_grad_(False)
        initial = torch.randn_like(x) * 0.15
        plain, masked, optimized, raw = generate(
            ToyFlow(),
            adapter,
            torch.ones(1, 2),
            x,
            target,
            active,
            mask,
            torch.zeros(130),
            torch.ones(130),
            torch.cat([x[:, 0, 56:62], x[:, 0, 65:71]], 1),
            ToyFK(),
            torch.tensor([[[3.0, 3.0, 3.0], [4.0, 4.0, 4.0]]]),
            [0, 1],
            [1, 0],
            initial,
            steps=3,
            refine=3,
        )
        torch.testing.assert_close(plain, masked)
        torch.testing.assert_close(optimized[:, 0], x[:, 0])
        torch.testing.assert_close(optimized[..., mask], x[..., mask])
        torch.testing.assert_close(optimized[..., 62:71], x[..., 62:71])
        self.assertLess(
            (optimized[:, -1, 1:4] - 0.05).norm(), (masked[:, -1, 1:4] - 0.05).norm()
        )
        self.assertTrue(torch.isfinite(raw).all())
        self.assertEqual(condition(target, ~active).abs().sum(), 0)
        xy, yaw = errors(optimized.numpy(), x.numpy())
        self.assertTrue(np.allclose(xy, 0) and np.allclose(yaw, 0))

    def test_split(self):
        b = {"motion_sha256": "abc", "motion_names": ["A_v0", "B_v0"]}
        z = {
            "bank_sha": "x",
            "motion_sha": "abc",
            "host": [0, 0, 1, 1],
            "donor": [0, 1, 1, 0],
            "valid": [True, True, True, False],
            "held": [True, True, False, False],
            "event": [45] * 4,
            "active": np.ones((4, 2), bool),
            "center": np.zeros((4, 2, 3)),
            "path": np.zeros((4, 10, 2, 3)),
            "final": np.zeros((4, 10, 130)),
        }
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "stance"
            folder.mkdir()
            np.savez(folder / "batch_0000.npz", **z)
            export_guides(load_pairs(folder, b), folder / "guide.npz")
            with np.load(folder / "guide.npz") as guide:
                self.assertEqual(guide["host"].tolist(), [1])
                self.assertEqual(guide["donor"].tolist(), [1])
            np.savez(folder / "batch_0001.npz", **z)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_pairs(folder, b)
