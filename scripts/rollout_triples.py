"""Build A/B/A-repeat exclusively from aligned rollout knots. No earlier support pool."""

from pathlib import Path
import json
import os
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def make():
    directory = Path(os.environ["HOI_ROLLOUT_DIR"])
    path = Path(os.environ["HOI_ARCHIVE"])
    bank = np.load(directory / "bank.npz")
    p = np.load(directory / "reference_pairs.npz")
    data = np.load(path)
    assert str(bank["mode"]) == "rollout_exact"
    assert hashlib.file_digest(path.open("rb"), "sha256").hexdigest() == str(
        bank["motion_sha256"]
    )
    assert hashlib.file_digest(
        (directory / "bank.npz").open("rb"), "sha256"
    ).hexdigest() == str(p["bank_sha"])
    np.testing.assert_array_equal(data["motion_names"], bank["motion_names"])
    np.testing.assert_array_equal(bank["family"], p["family"])
    np.testing.assert_array_equal(bank["event"], p["event"])
    for a, k in enumerate(p["donors"][:, 1:]):
        k = k[k >= 0]
        assert (p["family"][k] % 5 > 1).all()
        assert (p["family"][a] != p["family"][k]).all()
        assert (p["active"][k].sum(1) == p["active"][a].sum()).all()
    hosts = np.flatnonzero(p["active"].all(1) & p["has_alternative"])
    host = np.repeat(hosts, 3)
    lane = np.tile(np.arange(3), len(hosts))
    donor = np.where(lane == 1, p["donors"][host, 0], host)
    turns = np.where(lane == 1, p["turn"][host, 0], 0)
    assert p["active"][donor].all()
    assert (p["family"][host[1::3]] != p["family"][donor[1::3]]).all()
    labels = p["family"][host] % 5
    split = np.where(labels == 0, 2, np.where(labels == 1, 1, 0))
    body = bank["body_names"].tolist()
    fingers = [body.index(k) for k in bank["contact_body_names"]]
    wrists = [body.index(k + "_wrist_yaw_link") for k in ("left", "right")]
    q = bank["object_quat_w_seq"]
    r = (
        Rotation.from_quat(q.reshape(-1, 4)[:, [1, 2, 3, 0]])
        .as_matrix()
        .reshape(len(q), 10, 3, 3)
    )
    xyz = (bank["body_pos_w_seq"] - bank["object_pos_w_seq"][:, :, None]) @ r
    mat = p["rot"][turns]

    def local(index):
        pts = xyz[donor][:, [5, 7, 9]][:, :, index]
        return (pts @ mat[:, None]).transpose(0, 2, 1, 3)

    w = local(wrists)
    f = local(fingers).reshape(len(host), 2, 6, 3, 3).transpose(0, 1, 3, 2, 4)
    center = p["center"][turns, donor]
    mean = f.mean(3)
    np.testing.assert_allclose(mean[:, :, -1], p["path"][donor, -1] @ mat, atol=1e-5)
    weight = np.exp(-np.linalg.norm(f - center[:, :, None, None], axis=-1) / 0.055)
    detail = np.concatenate(
        (
            w,
            unit(mean - w),
            f.reshape(len(host), 2, 3, 18),
            weight,
            unit(center[:, :, None] - mean),
        ),
        -1,
    )
    frame = bank["eval_goal"][host]
    length = data["motion_lengths"]
    index = (length.cumsum() - length)[host] + frame
    values = dict(
        host=host,
        lane=lane,
        donor=np.where(lane == 1, donor, -1),
        turn=turns,
        active=p["active"][donor],
        frame=frame,
        clock=p["event"][host],
        split=split,
        goal=data["object_pos_w"][index],
        quat=data["object_quat_w"][index],
        path=(p["path"][donor] @ mat[:, None]).astype("f"),
        arm=w[:, :, -1:, :].astype("f"),
        center=center.astype("f"),
        detail=detail.reshape(len(host), 2, 99).astype("f"),
        film=split == 2,
    )
    for k, x in values.items():
        assert np.isfinite(x).all(), k
        if k != "lane":
            np.testing.assert_array_equal(x[::3], x[2::3])
        if k in ("frame", "goal", "quat", "clock", "host"):
            np.testing.assert_array_equal(x[::3], x[1::3])
    separation = np.linalg.norm(center[1::3] - center[::3], axis=-1).max(1)
    assert (separation > 0.16).all()
    train = p["family"] % 5 > 1
    counts = (p["donors"][:, 1:] >= 0).sum(1)
    print(
        json.dumps(
            dict(
                dual=len(hosts),
                by_split=np.bincount(split[::3]).tolist(),
                min_gap_cm=100 * float(separation.min()),
                train_pairs=int(counts[train].sum()),
                train_hosts=int(train.sum()),
                crossable=int((train & (counts > 0)).sum()),
            )
        )
    )
    return values


if __name__ == "__main__":
    out = Path(os.environ["HOI_ROLLOUT_DIR"])
    np.savez_compressed(out / "triples.npz", **make())
