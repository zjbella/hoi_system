"""Uncut 19-start A|B|generated prior|repeat and independent stage comparisons."""

import argparse
from pathlib import Path

import numpy as np
from contact_panel import ContactPanel, contact_trace
from film import real, render


def matched(paths, panel, lane=None):
    titles = (
        ["Native A", "Transferred B", "Base flow", "Repeat A"]
        if lane is None
        else ["Student1", "Student2", "Student3"]
    )
    assert len(paths) == (1 if lane is None else 3)
    records = []
    for p in paths:
        xs, z = real(p)
        pool = np.load(p.parent / "pool.npz")
        ix = z["rows"]
        centers = pool["center"][ix]
        assert np.array_equal(ix, np.flatnonzero(pool["split"] == 2))
        assert np.array_equal(z["lane"], pool["lane"][ix])
        records.append((xs, z, centers, contact_trace(z)))
    for xs, z, centers, _ in records[1:]:
        for name in ("host", "lane", "rows", "clock", "length", "goal"):
            if name != "length":
                np.testing.assert_allclose(z[name], records[0][1][name], atol=1e-5)
        np.testing.assert_allclose(centers, records[0][2])
    meta = records[0][1]
    for h in np.unique(meta["host"]):
        ix = np.flatnonzero(meta["host"] == h)
        np.testing.assert_array_equal(meta["lane"][ix], np.arange(4))
        columns = (
            [(0, i) for i in ix] if lane is None else [(n, ix[lane]) for n in range(3)]
        )
        lanes = [records[r][0][i] for r, i in columns]
        for x, g in lanes:
            np.testing.assert_allclose(x[0], lanes[0][0][0], atol=1e-4)
            np.testing.assert_allclose(g, lanes[0][1], atol=1e-4)
        panel.append([(records[r][3], i, records[r][2][i]) for r, i in columns])
        yield (
            h,
            titles,
            lanes,
            int(meta["clock"][ix[0]]),
            ("Same goal" if lane is None else ["Same A", "Same B", "Same flow"][lane]),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("paths", type=Path, nargs="+")
    ap.add_argument("--lane", type=int, choices=[0, 1, 2])
    ap.add_argument("--step", type=int, choices=[1, 2, 5], default=2)
    args = ap.parse_args()
    panel = ContactPanel()
    render(
        Path("outputs/films") / (args.name + ".mp4"),
        matched(args.paths, panel, args.lane),
        args.step,
        True,
        panel=panel,
    )
