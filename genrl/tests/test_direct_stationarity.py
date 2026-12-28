"""Checks that the pathwise objective updates the policy through flow steps."""

import unittest

import torch

from genrl.data.segments import FEATURE_DIM, OBJECT_POS
from genrl.model.flow_matching import FlowMatching
from genrl.rl.direct_stationarity import (
    contact_penetration_loss, object_stillness_loss, sample_with_grad,
)
from genrl.rl.residual_policy import ResidualPolicy


class DirectStationarityTest(unittest.TestCase):
    def test_feedback_gradient_matches_finite_difference(self):
        class Field(torch.nn.Module):
            def forward(self, x, t, geom):
                return .3 * x.sin()

        torch.manual_seed(1)
        flow = FlowMatching(Field(), guidance=1.)
        policy = ResidualPolicy(FEATURE_DIM, 1, hidden_dim=8, endpoint_feedback=True).double()
        source = torch.randn(2, 4, FEATURE_DIM, dtype=torch.double)
        prefix = source[:, :1]
        geom = source.new_zeros(2, 1)
        def objective():
            x, _ = sample_with_grad(flow, policy, source, prefix, geom, 5)
            torch.testing.assert_close(x[:, :1], prefix)
            return (x[:, 1:, OBJECT_POS] - prefix[..., OBJECT_POS]).square().mean()
        objective().backward()
        analytic = policy.endpoint_gain.grad[0].item()
        with torch.no_grad():
            policy.endpoint_gain[0] = 1e-5
            plus = objective().item()
            policy.endpoint_gain[0] = -1e-5
            minus = objective().item()
        self.assertLess(analytic, 0.)
        self.assertAlmostEqual(analytic, (plus-minus)/2e-5, places=7)

    def test_contact_depth_value_and_vertical_gradient(self):
        generated = torch.zeros(1, 2, FEATURE_DIM, requires_grad=True)
        std = torch.ones(FEATURE_DIM)
        depth = torch.full((1, 5), 0.1)
        loss = contact_penetration_loss(generated, std, depth, 0.05).mean()
        self.assertAlmostEqual(loss.item(), 2.0)
        loss.backward()
        self.assertLess(generated.grad[0, 1, OBJECT_POS.start + 2].item(), 0)
        self.assertEqual(generated.grad[0, 1, OBJECT_POS.start].item(), 0)

    def test_reward_gradient_crosses_all_flow_steps(self):
        class ZeroField(torch.nn.Module):
            def forward(self, x, t, geom):
                return x * 0.0

        torch.manual_seed(7)
        flow = FlowMatching(ZeroField(), guidance=1.0)
        policy = ResidualPolicy(FEATURE_DIM, 1, hidden_dim=16,
                             feature_indices=list(range(OBJECT_POS.start, OBJECT_POS.stop)),
                             residual_scale=1.0)
        source = torch.zeros(64, 3, FEATURE_DIM)
        source[:, 1:, OBJECT_POS] = torch.randn(64, 2, 3)
        prefix = source[:, :1].clone()
        geom = torch.zeros(64, 1)
        std = torch.ones(1, 1, FEATURE_DIM)
        optimizer = torch.optim.Adam(policy.parameters(), lr=0.01)

        generated, _anchor = sample_with_grad(flow, policy, source, prefix, geom, 4)
        before = object_stillness_loss(generated, std, 1.0).mean()
        optimizer.zero_grad(set_to_none=True)
        before.backward()
        self.assertGreater(policy.residual_head.weight.grad.abs().sum().item(), 0)
        optimizer.step()

        with torch.no_grad():
            generated, _anchor = sample_with_grad(flow, policy, source, prefix, geom, 4)
            after = object_stillness_loss(generated, std, 1.0).mean()
        self.assertLess(after.item(), before.item())


if __name__ == "__main__":
    unittest.main()
