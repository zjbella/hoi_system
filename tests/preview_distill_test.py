"""Protocol tests for training-only physics preferences."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from preview_distill import decision_loss, teacher


def check():
    n = 3
    p = dict(
        family=np.full(n * 4, 2),
        split=np.zeros(n * 4),
        host=np.repeat(np.arange(n), 4),
        lane=np.tile(np.arange(4), n),
        miss=np.zeros(n * 4),
        penetration=np.zeros(n * 4),
    )
    scores = np.array([[0.51, 0.35, 0.14, 0.0]] * n)
    confirmed = np.array(
        [
            [False, True, True, True],
            [False, False, False, True],
            [True, True, True, False],
        ]
    )
    signals, stats = teacher(scores, confirmed, p, old_groups=1)
    eq, w, valid, penalty = signals
    assert stats["changes"] == stats["contrasts"] == 1 and w.tolist() == [0, 2, 0, 0]
    assert eq[1].argmax() == 1 and eq[1, 3] == 0
    z = torch.zeros(4, 4, 10, requires_grad=True)
    loss = decision_loss(z, signals, torch.arange(4))
    loss.backward()
    assert torch.isfinite(z.grad).all()
    assert z.grad[1, 1, 0] < 0 < z.grad[1, 0, 0] and z.grad[1, 1, 5] > 0
    assert z.grad[[0, 2, 3]].abs().sum() == 0 and z.grad[:, 3].abs().sum() == 0
    p["split"][0] = 2
    with np.testing.assert_raises(ValueError):
        teacher(scores, confirmed, p)
    print(
        "PASS changed preference, geometry exclusion, abstention, gradients, no test rows"
    )


if __name__ == "__main__":
    check()
