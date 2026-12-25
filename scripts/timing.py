"""Check pre-contact and grasp timing directly against 50 Hz reconstruction labels."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def check(data, bank, pairs):
    assert int(data["fps"][0]) == 50
    ids = [bank["body_names"].tolist().index(k) for k in bank["contact_body_names"]]
    n = len(pairs["event"])
    assert np.array_equal(bank["reference_indices"], np.arange(n))
    active = pairs["active"]
    center = pairs["center"]
    if center.ndim == 4:
        center = center[0]
    event = pairs["event"]
    labels = data["contact_label"][:, ids].reshape(-1, 2, 6) > 0
    base = data["object_pos_w"]
    pose = data["object_quat_w"]
    Q = Rotation.from_quat(pose[:, [1, 2, 3, 0]]).as_matrix()
    fingers = ((data["body_pos_w"][:, ids] - base[:, None, :]) @ Q).reshape(-1, 2, 6, 3)
    start = np.cumsum(data["motion_lengths"]) - data["motion_lengths"]
    result = []
    for i in range(n):
        t = start[i] + event[i]
        window = slice(start[i], t + 21)
        on = labels[window].copy()
        ok = np.linalg.norm(fingers[window] - center[i, :, None], axis=-1) <= 0.08

        def first(z, i=i):
            v = z.any(-1)[:, active[i]].all(-1)
            yes = np.flatnonzero(np.convolve(v, np.ones(3), "valid") >= 3)
            assert len(yes)
            return int(yes[0] + 2)

        contact = first(on)
        requested = first(on & ok)
        shift = np.linalg.norm(base[window] - base[start[i]], axis=-1)
        result.append(
            [
                int(i),
                int(active[i].sum()),
                int(event[i] - contact),
                int(event[i] - requested),
                int(requested - contact),
                *map(float, shift[[contact, event[i] - 20, event[i] - 10, event[i]]]),
            ]
        )
    rows = np.array(result)
    summary = {}
    for label, num in (("single", 1), ("dual", 2)):
        z = rows[rows[:, 1] == num]
        summary[label] = {
            "n": len(z),
            "early": int((z[:, 2] > 10).sum()),
            "early_region": int((z[:, 3] > 10).sum()),
            "different_first": int((z[:, 4] > 5).sum()),
            "median_lead_ticks": int(np.median(z[:, 2])),
            "motion_before_window_5cm": int((z[:, 7] > 0.05).sum()),
            "motion_at_cue_5cm": int((z[:, 8] > 0.05).sum()),
            "median_displacements_cm": np.round(
                100 * np.median(z[:, 5:], axis=0), 2
            ).tolist(),
        }
    return summary, rows


if __name__ == "__main__":
    d = Path("outputs")
    s, rows = check(
        np.load("data/smalltable_42clip_var5.npz"),
        np.load(d / "generated_motion_novel_reconstruct.npz"),
        np.load(d / "reference_pairs.npz"),
    )
    print(s)
    (d / "timing.json").write_text(json.dumps(s, indent=2))
    np.savetxt(
        d / "timing.csv",
        rows,
        header="host,hands,first_lead_ticks,region_lead_ticks,region_delay,object_at_load,minus20,minus10,at_cue",
        comments="",
        delimiter=",",
        fmt="%.6g",
    )
