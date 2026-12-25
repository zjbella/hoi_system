import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/hoi1"))
from opposition import match, pair_shape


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
    print(
        "PASS demonstration-specific opposition rewards pinch and same-face push equally; airborne and wrong-face controls"
    )


if __name__ == "__main__":
    check()
