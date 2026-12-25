import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/hoi1"))
from opposition import arrival, hand_onsets, match, pair_shape


def check():
    box = torch.tensor([[[-0.18, -0.18, -0.03], [0.18, 0.18, 0.0]]])
    grip = (
        torch.tensor(
            [
                [
                    [
                        [0.14, 0.0, 0.01],
                        [0.14, 0.05, -0.04],
                        [0.14, 0.01, -0.04],
                        [0.14, -0.02, -0.04],
                        [0.14, -0.05, -0.04],
                    ]
                ]
            ]
        )
        .expand(1, 2, 5, 3)
        .clone()
    )
    push = grip.clone()
    push[:, :, :, 2] = 0.01
    force = torch.ones(1, 2, 5) * 4
    keys = torch.ones(1, 2, 5, dtype=torch.bool)
    a = match(grip, grip, keys, force, box)
    b = match(push, push, keys, force, box)
    assert a > 0.7 and b > 0.7 and torch.allclose(a, b, atol=1e-6)
    assert match(grip, push, keys, force, box) < 0.2
    assert match(push, grip, keys, force, box) < 0.2
    assert match(grip, grip, keys, force * 0, box) < 0.5 * a
    keys[:, 1] = False
    assert torch.allclose(match(grip, grip, keys, force, box), a)
    assert match(grip, grip, ~torch.ones_like(keys), force, box) == 0
    far = grip.clone()
    far[:, :, :, 0] += 1.0
    assert match(far, grip, keys, force, box) < 0.05
    assert pair_shape(push, box)[0].sum() == 0 and pair_shape(grip, box)[0].sum() == 8
    labels = torch.zeros(15, 2, 6, dtype=torch.bool)
    labels[5, 0, 1] = True
    labels[7, 0, 3] = True
    labels[8, 1, 2] = True
    labels[10, 0, 1] = True
    on = hand_onsets(labels, torch.tensor([10, 5]))
    assert on.tolist() == [[5, 8], [0, -1]]
    centers = grip.expand(2, -1, -1, -1)
    t = torch.tensor([5, 0])
    torch.testing.assert_close(arrival(centers, centers, on, t), torch.ones(2))
    off = centers.clone()
    off[:, 1] += 1.0
    toward = arrival(off, centers, on, t)
    assert 0.5 < toward[0] < 0.51 and toward[1] == 1.0
    assert arrival(centers, centers, on + 100, t).sum() == 0
    assert arrival(centers, centers, on, t + 20).sum() == 0
    torch.testing.assert_close(arrival(push, push, on[:1], t[:1]), torch.ones(1))
    assert (
        arrival(centers + 0.03, centers, on, t)
        > arrival(centers + 0.08, centers, on, t)
    ).all()
    print(
        "PASS demonstration-specific opposition rewards pinch and same-face push equally; airborne and wrong-face controls"
    )


if __name__ == "__main__":
    check()
