"""Regression checks against both archives and the saved full feedback run."""

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import yaml

home = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(home / "src/hoi1"))
from raw_tracking import matched_schedule, source_ids, training_ids  # noqa: E402


def check_teachers():
    cfg = yaml.safe_load((home / "cfg/task/G1HoiObjNew.yaml").read_text())
    assert cfg["command"]["raw_sequence"] and cfg["command"]["symmetry_augmentation"]
    assert set(cfg["observation"]) == {"policy", "goal", "extero", "future"}
    assert set(cfg["observation"]["goal"]) == {
        "motion_future_obj_pos_b",
        "motion_future_obj_ori_b",
    }
    rewards = cfg["reward"]["object"]
    assert rewards["contact_reward"]["saturate_force"] == 5.0
    assert rewards["motion_hand_obj_relative_pos_error_exp"]["weight"] == 4
    assert "hand_execution" not in rewards
    orig = home / "data/smalltable_42clip_var5.npz"
    roll = home / "../weave24/newrl/data/weave/smalltable_rollout.npz"
    with np.load(home / "outputs/eval/stopped_main/alignment_runtime.npz") as a:
        body = a["body_order"].tolist()
        goals = a["goal"]
    pool = np.load(home / "outputs/reference_pairs.npz")
    for path, count in [(orig, 120), (roll, 119)]:
        h = source_ids(path)
        n = len(h)
        m = SimpleNamespace(motion_path=path, num_clips=n * 2)
        tr = training_ids(m, "cpu").numpy()
        assert len(tr) == 2 * count
        np.testing.assert_array_equal(tr[:count] + n, tr[count:])
        assert (h[tr % n] // 5 % 5 > 1).all()
        req = SimpleNamespace(device="cpu")
        matched_schedule(req, SimpleNamespace(motion=m), body)
        np.testing.assert_array_equal(req.source_ids[:n], h)
        np.testing.assert_array_equal(req.active[:n], pool["active"][h])
        np.testing.assert_array_equal(req.active[n:], req.active[:n].flip(1))
        np.testing.assert_array_equal(req.eval_goal[:n], goals[h])
        np.testing.assert_array_equal(req.event[:n], pool["event"][h])
        assert not req.held[tr].any()
    print(
        "PASS archive identities, mirror split, teacher sensors and target frame schedule"
    )


def check_cycle(root):
    def load(tag):
        return np.load(root / tag)

    train = load("train/pool.npz")
    p = load("test/pool.npz")
    selected = load("live/pool.npz")
    pairs = load("updated/pairs.npz")
    meta = json.loads((root / "updated/training.json").read_text())
    w, loser = pairs["winner"], pairs["loser"]
    assert len(w) == meta["pairs"] and len(w) == len(np.unique(train["case"][w]))
    assert (
        (pairs["accepted"][w]).all()
        and (pairs["score"][w] - pairs["score"][loser] > 0.6).all()
    )
    assert not np.intersect1d(p["host"] // 5, train["host"] // 5).size
    for k in ("case", "clock", "mass_ratio", "goal", "quat", "task"):
        np.testing.assert_array_equal(train[k][w], train[k][loser])
    for name in ["train", "test", "live"]:
        y = load(name + "/wrist.npz")
        assert int(y["command_dim"]) == 21 and str(y["physics"]) == "weave"
        assert (
            hashlib.sha256(Path(str(y["checkpoint"])).read_bytes()).hexdigest()
            == meta["actor"]
        )
        assert (root / name / "wrist_physics_errors.log").stat().st_size == 0
        assert (y["horizon"] == 430).all()
        assert not (y["settled_joint"] & (~y["joint"] | y["fall"])).any()
    pick = load("test/decisions.npz")["pick"][:, 2]
    rows = np.arange(len(p["lane"])).reshape(len(pick), -1)[np.arange(len(pick)), pick]
    assert len(selected["lane"]) == len(pick) and (selected["lane"] == 0).all()
    for k in (
        "clip",
        "arm",
        "detail",
        "center",
        "task",
        "mass_ratio",
        "goal",
        "quat",
        "clock",
    ):
        np.testing.assert_allclose(selected[k], p[k][rows], atol=1e-5, rtol=1e-5)
    assert not {
        "host",
        "motion_id",
        "event",
        "labels",
        "clip",
        "active",
        "goal_id",
    } & set(load("external.npz").files)
    print(
        "PASS same-task preference pairs, held-out families and single online selection"
    )


if __name__ == "__main__":
    check_teachers()
    check_cycle(Path(sys.argv[1]) if len(sys.argv) > 1 else home / "outputs/cycle26")
