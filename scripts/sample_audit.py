"""Check realized training draws, including mirrored clip IDs, against source frames."""

from pathlib import Path
import sys, json, csv
import numpy as np
import yaml


def audit(folder):
    data = np.load("data/smalltable_42clip_var5.npz")
    meta = yaml.safe_load(Path("data/meta.yaml").read_text())
    cues = json.loads(Path("configs/reference_events.json").read_text())
    assert list(cues) == data["motion_names"].tolist()
    event = np.array(list(cues.values()))
    fingers = np.load("outputs/generated_motion_novel_reconstruct.npz")[
        "contact_body_names"
    ]
    label = (
        data["contact_label"][:, [meta["body_names"].index(s) for s in fingers]]
        .reshape(-1, 2, 6)
        .max(-1)
        > 0
    )
    offsets = np.r_[0, np.cumsum(data["motion_lengths"])]
    files = sorted(folder.glob("sampled_rank*.npz"))
    assert files, str(folder)
    n = len(event)
    ok = np.flatnonzero((np.arange(2 * n) % n // 5 % 5) > 1)
    draws = []
    for file in files:
        z = dict(np.load(file))
        assert np.array_equal(z["valid"], ok) and np.isin(z["host"], ok).all()
        draws.append(z)

    def gather(k):
        return np.concatenate([z[k] for z in draws])

    h = gather("host")
    g = gather("goal")
    assert (event[h % n] == gather("event")).all()
    p = data["object_pos_w"]
    assert (g >= event[h % n] + 20).all() and (g < data["motion_lengths"][h % n]).all()
    initial = offsets[h % n]
    assert (
        label[initial + g].any(-1).all()
        and (np.linalg.norm(p[initial + g] - p[initial], axis=-1) > 0.2).all()
    )
    actual = label[initial + event[h % n]].copy()
    actual[h >= n] = actual[h >= n, ::-1]
    assert np.array_equal(actual, gather("active"))
    onset = np.array(
        [label[a:b].any(-1).argmax() for a, b in zip(offsets, offsets[1:])]
    )
    assert np.array_equal(onset[h % n], gather("onset"))
    with (folder / "training_draws.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            ["host", "name", "mirror", "onset", "event", "goal", "active_L", "active_R"]
        )
        for i, m in enumerate(h):
            w.writerow(
                [
                    m,
                    data["motion_names"][m % n],
                    int(m >= n),
                    onset[m % n],
                    event[m % n],
                    g[i],
                    *actual[i].astype(int),
                ]
            )
    counts = np.bincount(h, minlength=2 * n)
    print(
        "verified draws, unique/eligible, mirrors, missing, max count",
        len(h),
        len(set(h)),
        len(ok),
        int((h >= n).sum()),
        int((counts[ok] == 0).sum()),
        int(counts.max()),
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
