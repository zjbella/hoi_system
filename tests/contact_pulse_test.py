import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/hoi1"))
from opposition import ContactPulse, loaded_surface


def check():
    boxes = torch.tensor([[[-0.18, -0.18, -0.03], [0.18, 0.18, 0.0]]])
    patch = torch.zeros(2, 2, 6, 3)
    patch[:, :, 2:, 2] = -0.03
    ref = patch.clone()
    labels = torch.ones((2, 2, 6), dtype=torch.bool)
    load = torch.full((2, 2, 6), 3.0)
    clock = ContactPulse(2, "cpu", 10, 5)

    def reward(t):
        return loaded_surface(
            ref,
            labels,
            load,
            patch,
            boxes,
            audit=True,
            pulse=clock,
            frame=torch.tensor([t, t]),
        )

    load.zero_()
    assert not reward(0)[0].any()
    load.fill_(3)
    load[:, 1, :2] = 0
    assert reward(1)[3].tolist() == [[True, False], [True, False]]
    load[0, 0] = 0
    assert not reward(2)[3][0].any()
    load.fill_(3)
    assert reward(3)[3].all()
    # A partial actor release and brief missing labels must not reset the pulse.
    labels[0, 0] = False
    for i in range(4, 8):
        assert not reward(i)[3][0, 0]
    labels[:] = True
    for i in range(8, 11):
        assert reward(i)[3].all()
    assert not reward(11)[3][:, 0].any()
    assert reward(11)[3][:, 1].all()
    value, _, _, closure = reward(13)
    torch.testing.assert_close(value, torch.full((2,), 0.35))
    assert not closure.any()
    labels[1, 1] = False
    for i in range(14, 19):
        assert not reward(i)[3].any()
    labels[:] = True
    assert reward(19)[3].tolist() == [[False, False], [False, True]]
    clock.reset(torch.tensor([0]))
    assert reward(20)[3].tolist() == [[True, True], [False, True]]
    labels[:] = False
    assert not reward(21)[0].any()
    labels[:] = True
    patch[:, :, 2:, 2] = 0
    assert not reward(22)[3].any()
    ref.copy_(patch)
    assert not reward(23)[3].any()
    torch.testing.assert_close(reward(23)[0], torch.ones(2))
    load.fill_(float("nan"))
    assert not reward(24)[0].any()
    print(
        "PASS approach, release, force loss, same-face push, per-hand reset, no re-trigger"
    )


if __name__ == "__main__":
    check()
