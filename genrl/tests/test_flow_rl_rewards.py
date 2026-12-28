"""Checks for reward signals and the future-batch failure curriculum."""

import unittest

import torch

from genrl.rl.condition_sampler import InitialStateSampler
from genrl.rl.sim_rewards import ObjectPositionDriftReward, PrematureContactReward


class FlowRLRewardTest(unittest.TestCase):
    def test_position_drift_penalizes_xyz(self):
        reward = ObjectPositionDriftReward(scale=0.05)
        out = reward({"object_position_drift": torch.tensor([[0.0, 0.05, 0.10]])})
        torch.testing.assert_close(out.terminal, torch.tensor([-1.0]))

    def test_premature_contact_penalizes_touch_and_overlap(self):
        reward = PrematureContactReward(scale=0.01, contact_cost=0.1)
        out = reward({
            "robot_object_penetration": torch.tensor([[0.0, 0.01], [0.0, 0.0]]),
            "robot_object_contact": torch.tensor([[0.0, 1.0], [0.0, 0.0]]),
        })
        self.assertLess(out.terminal[0].item(), out.terminal[1].item())
        self.assertEqual(out.metrics["robot_object_contact_fraction"], 0.25)

    def test_failure_sampling_uses_prior_batches_only(self):
        sampler = InitialStateSampler(
            raw=torch.zeros(4, 2, 1), geom=torch.zeros(4, 1),
            cond_steps=1, invert_fn=lambda motion, prefix, geom: motion,
            failure_sampling_fraction=0.8, failure_ema=0.0, device="cpu",
        )
        sampler.update_difficulty(
            torch.tensor([0]), torch.tensor([1]), torch.tensor([10.0])
        )
        torch.manual_seed(5)
        left, right = sampler._sample_pairs(1000)
        self.assertTrue((left != right).all())
        self.assertGreater(((left == 0) | (left == 1)).float().mean().item(), 0.8)


if __name__ == "__main__":
    unittest.main()
