"""Check real sampler draws and resolved four-rank run configs, including future student runs."""

from pathlib import Path
import json
import numpy as np
import yaml

r = Path("outputs/rollout4").resolve()
d = r / "inputs"
z = np.load(d / "bank.npz")
pairs = np.load(d / "reference_pairs.npz")
manifest = json.loads((d / "archive.json").read_text())
archive = Path(manifest["motion"])
raw = np.load(archive)
assert archive.name == "smalltable_rollout.npz"
assert str(z["motion_sha256"]) == manifest["motion_sha256"]
assert len(z["motion_names"]) == len(raw["motion_names"])
np.testing.assert_array_equal(raw["motion_names"], z["motion_names"])
start = raw["motion_lengths"].cumsum() - raw["motion_lengths"]
cues = start[:, None] + z["event"][:, None] + np.arange(-45, 1, 5)
for k in ("joint_pos", "body_pos_w", "object_pos_w", "object_quat_w", "body_lin_vel_w"):
    np.testing.assert_array_equal(raw[k][cues], z[k + "_seq"])
n = len(start)
family = pairs["family"]
train = np.flatnonzero(family % 5 > 1)
train = np.r_[train, train + n]
finger = [z["body_names"].tolist().index(f) for f in z["contact_body_names"]]
contact = (raw["contact_label"][:, finger] > 0).any(1)
positions = raw["object_pos_w"]
seen = []
for i in range(4):
    draw = np.load(r / f"chain/teacher/sampled_rank{i}.npz")
    h = draw["host"]
    assert len(h) == 8192 and np.isin(h, train).all()
    np.testing.assert_array_equal(np.sort(draw["valid"]), train)
    np.testing.assert_array_equal(draw["onset"], z["onset"][h % n])
    np.testing.assert_array_equal(draw["event"], z["event"][h % n])
    np.testing.assert_array_equal(
        draw["active"],
        np.where(
            (h >= n)[:, None], pairs["active"][h % n, ::-1], pairs["active"][h % n]
        ),
    )
    dest = start[h % n] + draw["goal"]
    assert (draw["goal"] >= draw["event"] + 20).all() and contact[dest].all()
    assert (
        np.linalg.norm(positions[dest] - positions[start[h % n]], axis=1) > 0.20
    ).all()
    seen.append(h)
assert len(np.unique(np.stack(seen), axis=0)) == 4
for stage in (
    "sym/teacher",
    "chain/teacher",
    "chain/student1",
    "chain/student2",
    "chain/student3",
):
    f = r / stage / ".hydra/config.yaml"
    if not f.exists() and "student" in stage:
        f = r / "configs" / stage.split("/")[1] / "run.log"
        print("Queued config", stage)
    text = f.read_text()
    cfg = yaml.safe_load(text[text.index("task:\n") :])
    c = cfg["task"]
    assert (
        c["num_envs"] == 8192
        and cfg["algo"]["use_ddp"]
        and cfg["algo"]["num_minibatches"] == 16
    )
    assert Path(c["command"]["motion_path"]).resolve() == archive
    assert "42clip_var5" not in f.read_text()
    if stage.startswith("chain"):
        req = c["observation"]["mode"]["hand_request"]
        assert (
            Path(req["bank_path"]) == d / "bank.npz"
            and Path(req["pair_path"]) == d / "reference_pairs.npz"
        )
        expected = {"teacher": 0, "student1": 0, "student2": 0.45, "student3": 0.60}
        assert req.get("cross_probability", 0) == expected[stage.split("/")[1]]
        if stage.endswith("student3"):
            assert (
                Path(c["reward"]["regularization"]["interaction_smp"]["path"])
                == d / "body.pt"
            )
    print(stage, cfg["algo"]["name"], c["name"], cfg["total_frames"])
print(
    "PASS: 4 distinct ranks, 32768 first episodes, exactly aligned hands, clocks, targets and archive."
)
