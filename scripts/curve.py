"""Export scalar histories from local offline W&B streams; no login or upload."""

import argparse
import csv
import json
from pathlib import Path


def extract(path):
    from wandb.proto.wandb_internal_pb2 import Record
    from wandb.sdk.internal.datastore import DataStore

    s = DataStore()
    s.open_for_scan(str(path))
    rows = []
    while True:
        try:
            d = s.scan_data()
        except (AssertionError, EOFError):
            # A running writer may have an incomplete last record.
            if not rows:
                raise
            print("Stopped at trailing record", len(rows))
            break
        if not d:
            break
        rec = Record()
        rec.ParseFromString(d)
        if not rec.HasField("history"):
            continue
        row = {}
        for it in rec.history.item:
            k = it.key or ".".join(it.nested_key)
            try:
                z = json.loads(it.value_json)
            except ValueError:
                continue
            if isinstance(z, (float, int)):
                row[k] = z
        if "env_frames" in row:
            rows.append(row)
    if not rows:
        raise ValueError(f"No scalar train histories in {path}")
    return rows


def series(path):
    stream = next((path / "wandb/latest-run").glob("*.wandb"))
    rows = extract(stream)
    keys = sorted({k for r in rows for k in r})
    with open(path / "curve.csv", "w") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    cols = ["train/stats/success", "train/stats/termination/max_episode_length", "execution/native_goal", "execution/cross_goal", "execution/native_loaded", "execution/cross_loaded", "execution/native_stable", "execution/cross_stable", "execution/cross_partial", "distill/feat_loss", "performance/iter_time"]
    for i in (0, len(rows) // 2, len(rows) - 1):
        hist = rows[max(i - 19, 0) : i + 1]
        print(
            "step",
            rows[i].get("_step", i),
            "env_frames",
            rows[i].get("env_frames"),
            end=" ",
        )
        for k in cols:
            a = [r[k] for r in hist if k in r]
            if a:
                print(k.rsplit("/", 1)[-1], f"{sum(a) / len(a):.4f}", end=" ")
        print()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", nargs="+", type=Path)
    for d in p.parse_args().folder:
        print(d)
        series(d)
