"""Run all Weave source motions once. Evaluate real sensor data, never imagined contacts."""

import sys
import json
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch

from newrl.commands.playback import PlaybackConfig, build_playback
from newrl.configs import G1WeaveHOIGrip, G1WeaveHOIReferenceBodyScores
from newrl.mdp.weave_hoi import FINGERS, relative


@torch.no_grad()
def main(ckpt, path):
    base = Path("../../hoi_system/outputs")
    pair = np.load(base / "reference_pairs.npz")
    ref = np.load("../../hoi_system/data/smalltable_42clip_var5.npz")
    targets = np.load(base / "eval/main2000/alignment_runtime.npz")["goal"]
    table = [
        dict(clip=name, target_frame=goal, dataset_length=n)
        for name, goal, n in zip(
            ref["motion_names"], targets, ref["motion_lengths"], strict=True
        )
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    task = (
        G1WeaveHOIReferenceBodyScores() if "--legacy" in sys.argv else G1WeaveHOIGrip()
    )
    if "--rollout" in sys.argv:
        task = replace(
            task, mdp=replace(task.mdp, dataset="data/weave/smalltable_rollout.npz")
        )
    with np.load(task.mdp.dataset) as d:
        keys = [str(s).removesuffix("__policy_rollout") for s in d["motion_names"]]
        lookup = {r["clip"]: i for i, r in enumerate(table)}
        order = [lookup[k] for k in keys]
        table = [table[i] for i in order]
        assert len(set(order)) == len(order)
        assert all(
            int(r["dataset_length"]) == v for v, r in zip(d["motion_lengths"], table)
        )
    n = len(table)
    if "--grace" in sys.argv:
        from newrl.mdp.grip24 import ContactGrace

        task.mdp.terminations["bad_contact"] = ContactGrace()
    task.sensors["hands"] = replace(task.sensors["hands"], track_contact_position=True)
    env, policy = build_playback(
        PlaybackConfig(task=task, checkpoint=ckpt, episode_steps=500),
        default_worlds=n,
        num_envs=n,
        task_visualizations=True,
    )
    env.reset()
    device = env.device
    # Enumerate a deterministic set of reset seeds in clip order.
    seeds = torch.arange(1, n + 1, device=device)
    samples = (seeds * 48271 % 2147483647) % n
    env.mdp_state["reset_rng"][:, 0] = seeds[samples.argsort()]
    carry = env.reset()
    ids = env.mdp_state["motion_id"].flatten()
    assert (
        torch.equal(ids, torch.arange(n, device=device))
        and not env.mdp_state["motion_t"].any()
    )
    _, names = env.scene.entities["robot"].find_bodies(FINGERS)
    hand = torch.tensor(
        [int(x.rsplit("/", 1)[-1].startswith("R_")) for x in names], device=device
    )
    active = torch.tensor(pair["active"][order], device=device)
    event = torch.tensor(pair["event"][order], device=device)
    cutoff = torch.tensor([int(r["target_frame"]) for r in table], device=device)
    goal = env.mdp.table_poses[env.mdp._motion.clip_start[ids] + cutoff]
    # Different reference archives can end at different object poses.
    # Score the same original target as well as each archive's own target.
    with np.load("../../hoi_system/data/smalltable_42clip_var5.npz") as source:
        at = (np.cumsum(source["motion_lengths"]) - source["motion_lengths"])[
            order
        ] + cutoff.cpu().numpy()
        common = torch.as_tensor(
            np.concatenate(
                (
                    source["object_pos_w"][at],
                    source["object_quat_w"][at][:, [1, 2, 3, 0]],
                ),
                -1,
            ),
            device=device,
        )
    if "--rollout" not in sys.argv:
        torch.testing.assert_close(common, goal)
    record = "--record" in sys.argv
    if record:
        import warp as wp
        import yaml

        robot = env.scene.entities["robot"]
        objentity = env.scene.entities["smalltable"]
        names_ref = yaml.safe_load(open("data/weave/meta.yaml"))["joint_names"]
        names_bot = [s.rsplit("/", 1)[-1] for s in robot.joint_names]
        assert set(names_ref) == set(names_bot), (names_ref, names_bot)
        joints = robot.joint_q_indices[:, [names_bot.index(k) for k in names_ref]]
        frames = []
        patches = []
        forces = []
        valids = []
        tips = [s.rsplit("/", 1)[-1] for s in names]
        assert len(tips) == 12

        def capture():
            q = wp.to_torch(env.state.joint_q)

            def pose(e):
                root = q[e.root_q_indices]
                return root[:, [0, 1, 2, 6, 3, 4, 5]]

            frames.append(torch.cat([pose(robot), q[joints], pose(objentity)], -1))

        capture()
    done = torch.zeros(n, dtype=torch.bool, device=device)
    length = torch.zeros_like(ids)
    hits = torch.zeros(n, 2, dtype=torch.long, device=device)
    seen = torch.zeros_like(hits, dtype=torch.bool)
    reached = torch.zeros_like(done)
    original_goal = torch.zeros_like(done)
    after_low = torch.zeros_like(done)
    reasons = {}
    for t in range(1, int(cutoff.max()) + 1):
        result = env.step(policy.act(carry.clone(), deterministic=True))
        if record:
            capture()
        carry = result.select(*carry.keys())
        p = result["physical_state"]
        obj = p["smalltable", "body_pose_w"][:, 0]
        patch = relative(obj, p["hands", "last_contact_pos_w"])
        f = p["hands", "force_w"]
        force = relative(obj, f + obj[:, None, :3])
        strength = f.norm(dim=-1)
        if record:
            patches.append(patch.clone())
            forces.append(strength.clone())
            valids.append(p["hands", "last_contact_pos_valid"].bool().clone())
        valid = (
            (strength > 1)
            & p["hands", "last_contact_pos_valid"].bool()
            & active[:, hand]
        )
        high = (
            (patch[..., 2] >= -0.005) & (force[..., 2] > 0.6 * strength) & valid
        ).any(-1)
        low = ((patch[..., 2] < -0.010) & valid).any(-1)
        flag = (
            torch.stack((high, low), -1)
            & ((~done) & (t >= event - 10) & (t <= cutoff))[:, None]
        )
        hits = torch.where(flag, hits + 1, 0)
        seen |= hits >= 3
        reached |= (
            (~done)
            & ((obj[:, :3] - goal[:, :3]).norm(dim=-1) <= 0.15)
            & ((obj[:, 3:] * goal[:, 3:]).sum(-1).abs() >= np.cos(0.2))
        )
        same = (
            (~done)
            & ((obj[:, :3] - common[:, :3]).norm(dim=-1) <= 0.15)
            & ((obj[:, 3:] * common[:, 3:]).sum(-1).abs() >= np.cos(0.2))
        )
        original_goal |= same
        after_low |= same & seen[:, 1]
        for k, flag in result["termination_terms"].items():
            if k not in reasons:
                reasons[k] = torch.zeros_like(done)
            reasons[k] |= flag.flatten().bool() & (~done)
        length += ~done
        terminal = result["done"].flatten()
        done |= terminal | (t >= cutoff)
        if done.all():
            break
        if terminal.any():
            finished = terminal.nonzero().flatten()
            restart = env.reset(finished)
            carry[finished] = restart.select(*carry.keys())[finished]
    single = active.sum(1) == 1
    out = dict(
        grace=("--grace" in sys.argv),
        n=n,
        single=int(single.sum()),
        low=int(seen[single, 1].sum()),
        top_without_low=int((seen[single, 0] & ~seen[single, 1]).sum()),
        goal=int(reached.sum()),
        full=int((length == cutoff).sum()),
        checkpoint=str(ckpt),
    )
    out.update(
        single_full=int(((length == cutoff) & single).sum()),
        single_goal=int((reached & single).sum()),
        single_reach_event=int(((length >= event) & single).sum()),
        dataset=str(task.mdp.dataset),
    )
    out.update(
        single_common_goal=int((original_goal & single).sum()),
        single_common_after_low=int((after_low & single).sum()),
        single_ends={k: int((flag & single).sum()) for k, flag in reasons.items()},
    )
    print(out, flush=True)
    if record:
        np.savez_compressed(
            path + ".trace.npz",
            state=torch.stack(frames).cpu().numpy(),
            names=names_ref,
            source_id=order,
            steps=length.cpu().numpy(),
            tips=tips,
            force=torch.stack(forces).cpu().numpy(),
            patch=torch.stack(patches).cpu().numpy(),
            valid=torch.stack(valids).cpu().numpy(),
            dataset=task.mdp.dataset,
            common=common[:, [0, 1, 2, 6, 3, 4, 5]].cpu().numpy(),
            goal=goal[:, [0, 1, 2, 6, 3, 4, 5]].cpu().numpy(),
            target_frame=cutoff.cpu().numpy(),
        )
    Path(path).write_text(json.dumps(out, indent=2))
    np.savez(
        path + ".npz",
        source_id=order,
        common_goal=original_goal.cpu().numpy(),
        after_low=after_low.cpu().numpy(),
        steps=length.cpu().numpy(),
        seen=seen.cpu().numpy(),
        goal=reached.cpu().numpy(),
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
