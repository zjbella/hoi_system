"""Run from hoi_system after sourcing scripts/env.sh. Uses the real cached Weave meshes."""

from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from effect_flow import object_features, sample, model_context
from generate import load
from outcomes import read


def test_geometry():
    p = dict(
        task=np.zeros((3, 154), "f"),
        object_name=np.array(["smalltable", "largebox", "whitechair"]),
    )
    rows = object_features(p)
    assert rows.shape == (3, 1027)
    np.testing.assert_array_equal(rows[[2, 0, 0]], object_features(p, [2, 0, 0]))
    np.testing.assert_array_equal(
        rows[[2, 0, 0]],
        object_features(dict(task=p["task"], object_geom=rows), [2, 0, 0]),
    )
    for bad in [
        np.zeros(1024),
        np.zeros(1027),
        np.full(1027, np.nan),
        np.r_[rows[0, :1024], -1, 1, 1],
    ]:
        try:
            object_features(dict(task=p["task"], object_geom=bad))
        except ValueError:
            pass
        else:
            raise AssertionError("invalid geometry accepted")


def check_fit(model, pool):
    ck = load(model)
    p = {
        k: v[:1] for k, v in read(pool).items() if k in ["task", "mass_ratio", "clock"]
    }
    table, box = object_features(
        dict(task=np.zeros((2, 154)), object_name=["smalltable", "largebox"])
    )

    def run(**kw):
        x, y = sample(**p, ck=ck, k=4, seed=83, **kw)
        assert x.shape == (4, 13, 71) and y.shape == (4, 8)
        assert np.isfinite(x).all() and np.isfinite(y).all()
        return np.c_[x.reshape(4, -1), y]

    base = run()
    np.testing.assert_array_equal(base, run())
    if not ck.get("geom_dim"):
        print("legacy sampling OK")
        return
    assert model_context(p, ck).size(1) == len(ck["mu"]) + 1027
    np.testing.assert_array_equal(base, run(object_geom=table))
    np.testing.assert_array_equal(run(object_name="largebox"), run(object_geom=box))
    for label, g in [
        ("shape", np.r_[box[:1024], table[-3:]]),
        ("size", np.r_[table[:1024], box[-3:]]),
    ]:
        d = np.abs(run(object_geom=g) - base)
        print(
            label,
            "max changes in knots / predicted effect",
            d[:, :-8].max(),
            d[:, -8:].max(),
        )
        assert min(d[:, :-8].max(), d[:, -8:].max()) > 1e-6


if __name__ == "__main__":
    torch.set_num_threads(2)
    test_geometry()
    for model in sys.argv[1:]:
        check_fit(
            Path(model) / "response_flow.pt", Path("outputs/cycle26/train/pool.npz")
        )
