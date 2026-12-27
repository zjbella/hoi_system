"""Inspect real Isaac Lab stage checkpoints and task contracts. No simulator required."""

import argparse
from pathlib import Path
import torch
import yaml
from hoi1_learning._flat_tracking import LAYOUT


def check(root):
    parent = None

    def same(a, b):
        assert set(a) == set(b)
        for k in a:
            torch.testing.assert_close(a[k], b[k], rtol=0, atol=0, msg=f"changed {k}")

    for stage in ("student1", "student2", "student3"):
        folder = root / stage
        cfg = yaml.safe_load((folder / ".hydra/config.yaml").read_text())
        algo = cfg["algo"]
        task = cfg["task"]
        assert algo["flat_tracking"] and algo["gru_reads_mode"]
        assert algo["goal_only_ppo"] == (stage == "student3")
        assert task["command"]["motion_path"].endswith("/smalltable_rollout.npz")
        req = task["observation"]["mode"]["hand_request"]
        assert req["cross_probability"] == (0 if stage == "student1" else 0.45)
        if stage != "student3":
            assert (
                req["bank_path"]
                == task["reward"]["object"]["generated_state_tracking"]["bank_path"]
            )
        ck = Path(cfg["checkpoint_path"]).resolve(strict=True)
        if parent is not None:
            assert ck == parent.resolve(strict=True)
        else:
            t = torch.load(ck, map_location="cpu", weights_only=False)["policy"]
            assert t["tracking_layout"] == LAYOUT
        parent = folder / "final.pt"
        s = torch.load(parent, map_location="cpu", weights_only=False)["policy"]
        same(s["expert_actor"], t["actor"])
        assert all(
            torch.isfinite(x).all()
            for k in ("actor", "critic", "encoder_student", "encoder_condition")
            for x in s[k].values()
        )
        for name in ("sum", "ssq"):
            v = torch.cat(
                [
                    s["preproc"][f"module.{s['in_keys'].index(k)}.module.{name}"]
                    for k in LAYOUT
                ]
            )
            torch.testing.assert_close(
                v, t["preproc"][f"module.1.module.{name}"], rtol=0, atol=0
            )
        if stage == "student1":
            same(s["actor"], t["actor"])
            same(s["critic"], t["critic"])
        else:
            assert any(
                not torch.equal(prev["actor"][k], s["actor"][k]) for k in s["actor"]
            )
        if stage == "student3":
            same(s["encoder_student"], prev["encoder_student"])
        dim = s["preproc"][f"module.{s['in_keys'].index('mode')}.module.sum"].numel()
        assert dim == 9
        print(
            stage,
            "PASS",
            "mode width",
            dim,
            "teacher snapshot and normalization unchanged",
        )
        prev = s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    torch.set_num_threads(2)
    check(ap.parse_args().root)
