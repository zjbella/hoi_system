"""Guard against hard goals disappearing from the feedback distribution."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from accept import balance


def check():
    host = np.array([10, 10, 10, 10, 10, 10, 10, 13, 13])
    g = np.array([0, 0, 0, 1, 1, 1, 2, 0, 0])
    good = np.array([1, 1, 1, 1, 0, 1, 0, 1, 0], bool)
    level = np.array([2, 2, 1, 0, 2, 0, 2, 1, 2])
    q = np.array([2, 1, 50, 3, 5, 1, 2, 2, 50])
    i, w = balance(host, g, good, level, q)
    assert i.tolist() == [0, 1, 3, 5, 7]
    np.testing.assert_allclose(w, [1 / 3, 1 / 6, 3 / 8, 1 / 8, 1.0], atol=1e-6)
    assert not len(balance(host, g, good & False, level, q)[0])
    print(
        "PASS physical feedback partition, per-host and per-goal normalization, no selection of failures"
    )


if __name__ == "__main__":
    check()
