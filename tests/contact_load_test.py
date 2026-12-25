import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/hoi1"))
from opposition import loaded_surface


def test_load():
    box = torch.tensor([[[-0.18, -0.18, -0.03], [0.18, 0.18, 0.0]]])
    ref = torch.zeros(1, 2, 6, 3)
    ref[:, :, :2, 2] = 0.01
    ref[:, :, 2:, 2] = -0.04
    labels = torch.ones(1, 2, 6, dtype=torch.bool)
    f = torch.full((1, 2, 6), 4.0)
    patch = ref.clone()
    patch[:, :, :2, 2] = 0
    patch[:, :, 2:, 2] = -0.03
    top = patch.clone()
    top[..., 2] = 0
    push = ref.clone()
    push[..., 2] = 0.01

    def value(t=ref, l=labels, a=f, p=patch):
        return loaded_surface(t, l, a, p, box).item()

    assert value() > 0.9 and value(t=push, p=top) > 0.9
    assert 0 < value(p=top) < 0.15
    assert value(a=f * 0) == value(a=f * 0.25) == value(l=~labels) == 0
    assert value(p=patch + 0.25) == value(p=patch * float("nan")) == 0
    missing = f.clone()
    missing[:, :, :2] = 0
    assert 0 < value(a=missing) < 0.3
    only_one = labels.clone()
    only_one[:, 1] = False
    assert value(l=only_one) == value()
    print(
        "PASS loaded face, push, opposition, no load, missing thumb, NaN, absent hand"
    )


if __name__ == "__main__":
    test_load()
