"""Validation-only operational gate. Test episodes never authorize distillation."""

import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np


def checks(folder):
    with (folder / "phase.csv").open() as f:
        rows = list(csv.DictReader(f))
    grip = {int(x["host"]): x for x in csv.DictReader((folder / "grip.csv").open())}
    assert len(rows) == len(grip) == 210
    summary = json.loads((folder / "phase.json").read_text())["all"]
    assert all(summary[k] == 0 for k in ("phase_bad", "id_bad", "labels_bad"))
    assert all(int(x["horizon"]) == int(x["goal"]) for x in rows)
    assert all(
        summary[k][1] < 1e-4
        for k in (
            "root_dv",
            "root_dw",
            "reset_root_m",
            "reset_root_rad",
            "joint_max_rad",
            "joint_dv",
            "obj_m",
            "goal_m",
        )
    )
    validation = [x for x in rows if x["split"] == "validation"]
    single = [
        x
        for x in validation
        if x["cue"] != "3" and int(grip[int(x["id"])]["demo_pinch"]) >= 3
    ]
    dual = [x for x in validation if x["cue"] == "3"]
    assert len(validation) == 45 and single and dual

    def report(data, f, threshold):
        n = sum(map(f, data))
        return dict(n=len(data), passed=int(n), rate=n / len(data), required=threshold)

    result = dict(
        full=report(validation, lambda x: int(x["timeout"]), 0.80),
        single_pinch_and_move=report(
            single,
            lambda x: (
                int(grip[int(x["id"])]["actor_pinch"]) >= 3
                and float(x["max_move_m"]) >= 0.20
            ),
            0.50,
        ),
        two_hand_motion=report(
            dual, lambda x: int(x["load_both"]) and float(x["max_move_m"]) >= 0.20, 0.80
        ),
        pose=report(validation, lambda x: int(x["pose"]), 0.50),
    )
    return result


if __name__ == "__main__":
    tag = sys.argv[1]
    root = Path("outputs") / tag
    ck = root / "teacher/final.pt"
    d = Path("outputs/eval") / tag
    import yaml

    conf = yaml.safe_load((d / "hydra/.hydra/config.yaml").read_text())
    assert (
        Path(conf["checkpoint_path"]).resolve() == ck.resolve()
        and ck.resolve().name == "checkpoint_final.pt"
    )
    assert conf["task"]["name"] == "G1HoiObjTrackNative"
    with np.load(d / "alignment_runtime.npz") as evidence:
        assert str(evidence["checkpoint"]) == str(ck.resolve())
    rates = checks(d)
    print(json.dumps(rates, indent=2))
    (d / "gate.json").write_text(json.dumps(rates, indent=2))
    if not all(v["rate"] >= v["required"] for v in rates.values()):
        print("Teacher below minimum. No Student1 warm start.")
        sys.exit(75)
    digest = hashlib.sha256(ck.read_bytes()).hexdigest()
    (root / "teacher.accepted.sha256").write_text(digest + "  teacher/final.pt\n")
