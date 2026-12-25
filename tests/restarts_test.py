import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/hoi1"))
from restarts import probe, restart, rsi_start


def test():
    n = 2048
    torch.manual_seed(32)
    onset = torch.randint(50, 155, (n,))
    contact = onset + torch.randint(0, 22, (n,))
    goal = contact + torch.randint(20, 124, (n,))
    a = torch.rand(n, 2)
    start = restart(onset, contact, goal, a)
    assert (start >= 0).all() and (goal - start >= 20).all()
    assert not start[a[:, 0] < 0.25].any()
    xx = (a[:, 0] >= 0.25) & (a[:, 0] < 0.75)
    assert (((onset - start)[xx] >= 6) & ((onset - start)[xx] <= 45)).all()
    y = probe(onset, contact, goal)
    assert y.shape == (n, 4) and (y[:, 1:] > y[:, :-1]).all()
    # Proper evaluation and the student pipeline never reset at privileged future states.
    for flag, paired in ((False, False), (False, True), (True, True)):
        assert (
            rsi_start(
                SimpleNamespace(rsi=flag),
                SimpleNamespace(paired=paired),
                torch.arange(n),
            )
            is None
        )
    print("PASS contact restarts, live horizon and held episode protection.")


if __name__ == "__main__":
    test()
