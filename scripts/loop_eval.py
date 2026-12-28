"""Matched first episodes only. Collect the physical feedback before automatic reset."""

import os
from pathlib import Path

import active_adaptation as aa
import effects
import hydra
import numpy as np
import torch
from active_adaptation.utils.math import quat_rotate_inverse
from omegaconf import OmegaConf
from torchrl.envs.utils import ExplorationType, set_exploration_type
from train_ppo import CONFIG_PATH, TrainConfig


@hydra.main(config_path=str(CONFIG_PATH), config_name="train", version_base=None)
def evaluate(cfg: TrainConfig):
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, False)
    cfg.task.randomization = {}
    if "goal_success" in cfg.task.termination:
        del cfg.task.termination.goal_success
    for obs in cfg.task.observation.policy.values():
        if "noise_std" in obs:
            obs.noise_std = 0.0
    control = cfg.task.input.action.actions[0]
    control.max_delay = 0
    control.alpha_range = [0.9, 0.9]
    cfg.task.observation.mode.hand_request.paired = True
    aa.init(cfg, auto_rank=True)
    from active_adaptation.helpers import make_env_policy

    env, policy = make_env_policy(
        task_cfg=cfg.task,
        algo_cfg=cfg.algo,
        seed=cfg.seed,
        headless=True,
        device=cfg.device,
        checkpoint_path=cfg.checkpoint_path,
        discard_unused_obs=cfg.discard_unused_obs,
    )
    env.eval()
    actor = policy.get_rollout_policy("eval").eval()
    with torch.inference_mode(), set_exploration_type(ExplorationType.MODE):
        td = env.reset()
        c = env.base_env.command_manager
        r = c.hand_request
        origin = env.base_env.episode_origin
        pool = np.load(os.environ["LOOP_EVAL"])
        if "policy" in pool:
            from artifact_paths import artifact_path

            assert (
                artifact_path(str(pool["policy"])).resolve()
                == Path(cfg.checkpoint_path).resolve()
            )
        if "reset_joint_pos" in pool:
            np.testing.assert_allclose(
                (c.obj_pos_w - origin).cpu().numpy(),
                pool["reset_object_pos_w"],
                atol=1e-4,
            )
            np.testing.assert_allclose(
                (c.robot_anchor_pos_w - origin).cpu().numpy(),
                pool["reset_root_pos_w"],
                atol=1e-4,
            )
            np.testing.assert_allclose(
                c.robot_joint_pos[:, c.motion_joint_ids].cpu().numpy(),
                pool["reset_joint_pos"],
                atol=1e-4,
            )
            for actual, key in [
                (c.obj_quat_w, "object_quat_w"),
                (c.robot_anchor_quat_w, "root_quat_w"),
            ]:
                similarity = np.abs(
                    (actual.cpu().numpy() * pool["reset_" + key]).sum(-1)
                )
                np.testing.assert_allclose(similarity, 1.0, atol=2e-5)
        np.testing.assert_allclose(
            np.abs((c.goal_target.object_quat_w.cpu().numpy() * pool["quat"]).sum(-1)),
            1.0,
            atol=2e-5,
        )
        mass = effects.set_payload(c, pool, r.device)
        k = int(pool["lane"].max()) + 1
        horizon = env.base_env.max_episode_length.flatten().clone()
        if c.reference_reset:
            assert c.physics == "weave" and torch.equal(horizon, c.local_ids)
            assert torch.equal(horizon, torch.as_tensor(pool["frame"], device=r.device))
        if c.reference_reset:
            np.savez_compressed(
                Path(os.environ["LOOP_RESULT"]).with_suffix(".physics.npz"),
                **{
                    k: v.cpu().numpy()
                    for k, v in dict(
                        root_v=c.robot_anchor_lin_vel_w,
                        root_w=c.robot_anchor_ang_vel_w,
                        obj_v=c.obj_lin_vel_w,
                        obj_w=c.obj_ang_vel_w,
                        joint_v=c.robot_joint_vel[:, c.motion_joint_ids],
                        inertia=c.object.root_physx_view.get_inertias(),
                        robot_material=c.robot.root_physx_view.get_material_properties(),
                        table_material=c.object.root_physx_view.get_material_properties(),
                    ).items()
                },
            )
        reset = torch.cat(
            [
                c.robot_anchor_pos_w - origin,
                c.robot_anchor_quat_w,
                c.robot_anchor_lin_vel_w,
                c.robot_anchor_ang_vel_w,
                c.obj_lin_vel_w,
                c.obj_ang_vel_w,
                horizon[:, None].float(),
                mass[:, None],
                c.robot_joint_pos,
                c.robot_joint_vel,
                c.obj_pos_w - origin,
                c.obj_quat_w,
                c.goal_target.object_pos_w - origin,
                c.goal_target.object_quat_w,
                c.goal_target.root_pos_w - origin,
                c.goal_target.root_quat_w,
            ],
            1,
        ).reshape(env.num_envs // k, k, -1)
        assert (reset - reset[:, :1]).abs().max() < 0.0001
        np.testing.assert_allclose(
            (c.goal_target.object_pos_w - origin).cpu().numpy(), pool["goal"], atol=1e-4
        )
        assert torch.equal(
            r.choice, torch.arange(env.num_envs, device=r.device) + r.pool_offset
        )
        # A future-reference intervention must leave Student3 actions identical.
        pool_dim = td["mode"].shape[-1]
        changed = td.clone()
        for name in ("future", "goal", "supervision"):
            if name in changed:
                changed[name] = torch.zeros_like(changed[name]) + 5.0
        base_action = actor(td.clone())["action"]
        torch.testing.assert_close(
            base_action, actor(changed)["action"], rtol=0, atol=1e-6
        )

        def probe_live(td):
            base_action = actor(td.clone())["action"]
            changed = td.clone()
            for name in ("future", "goal", "supervision"):
                if name in changed:
                    changed[name] = torch.zeros_like(changed[name]) + 5.0
            torch.testing.assert_close(
                base_action, actor(changed)["action"], rtol=0, atol=1e-6
            )
            assert td["mode"].abs().sum() > 0 and td["longterm"].abs().sum() > 0
            print("Intervention also passed on a nonzero observation", flush=True)
            if os.getenv("EXPLAIN_ACTOR") != "1":
                return
            # Hold state fixed. Intervention is ONLY on an input tensor. These
            # probe actions never affect the simulator state or the policy rollout.
            mode = td["mode"]
            probe = {}
            for name in ("mode", "longterm"):
                blinded = td.clone()
                blinded[name].zero_()
                probe["without_" + name] = actor(blinded)["action"].cpu().numpy()
            np.savez_compressed(
                Path(os.environ["LOOP_RESULT"]).with_suffix(".reset.npz"),
                policy=str(cfg.checkpoint_path),
                step=1,
                **{
                    k: td[k].cpu().numpy()
                    for k in ("longterm", "extero", "is_init", "adapt_hx")
                },
                proprio=td["policy"].cpu().numpy(),
                mode=mode.cpu().numpy(),
                action=base_action.cpu().numpy(),
                state=reset.flatten(0, 1).cpu().numpy(),
                **probe,
            )

        audit = None
        if os.getenv("CHECK_CONTROLLER") == "1":
            from export_student import Audit

            assert pool_dim in (33, 195) and policy.cfg.stage == "student2"
            audit = Audit(cfg.checkpoint_path, r.device)
        driver = None
        if os.getenv("EXPORTED_ACTOR"):
            from portable import LiveController

            assert policy.cfg.stage == "student2" and pool_dim in (33, 195)
            driver = LiveController(
                os.environ["EXPORTED_ACTOR"], pool, r.device, origin
            )
            print(
                "Driving physics with exported actor and external commands", flush=True
            )
        print("Student actor future intervention passed", flush=True)
        done = torch.zeros_like(r.host, dtype=torch.bool)
        fall = done.clone()
        start = c.obj_pos_w.clone()
        goal = c.goal_target.object_pos_w.clone()
        target = c.goal_target.object_quat_w.clone()
        dist = (goal - start).norm(dim=-1)
        vec = (goal - start) / dist[:, None].clamp_min(0.001)
        start_pose = torch.cat([start, c.obj_quat_w.clone()], 1)
        goal_pose = torch.cat([goal, target], 1)
        poses = []
        collect = os.getenv("COLLECT_CLIPS", "0") == "1"
        snapshots = []
        frames = []
        recorder = None
        if os.getenv("RECORD"):
            which = os.environ["RECORD"]
            rows = np.arange(len(done))
            if which == "test":
                rows = rows[pool["split"] == 2]
            elif which == "nominal":
                rows = rows[
                    (pool["split"] == 2)
                    & (pool["mass_ratio"] == 1)
                    & (pool["goal_id"] < 2)
                ]
            elif which == "film":
                rows = rows[pool["film"].astype(bool)]
            elif which != "all":
                raise ValueError("RECORD must be nominal, test, film or all")
            assert len(rows) > 0
            recorder = effects.Trace(
                Path(os.environ["LOOP_RESULT"]).with_suffix(".trace.npz"),
                c,
                origin,
                torch.as_tensor(rows, device=done.device),
            )
        a_b_controls = "donor" in pool and k >= 2
        alternate = []
        if a_b_controls:
            controls = torch.as_tensor(pool["center"], device=done.device).reshape(
                -1, k, 2, 3
            )
            alternate_center = controls[:, [1, 0]].reshape(-1, 2, 2, 3)
            other_center = controls[:, 0:1].expand(-1, k, 2, 3).clone()
            other_center[:, :2] = alternate_center
            if k in (3, 4) and np.array_equal(
                pool["detail"][::k], pool["detail"][k - 1 :: k]
            ):
                # Matched four-lane pool: the fourth is A repeated. Its foil is B too.
                other_center[:, -1] = controls[:, 1]
            other_center = other_center.reshape(-1, 2, 3)
        original = r.score
        # Diagnostic only for older actors. V2 requires matching the requested approach direction.
        intended = torch.as_tensor(pool["detail"], device=done.device).reshape(
            env.num_envs, 2, 3, 33
        )[:, :, -1]
        wrist_ids = [
            c.robot.body_names.index(s + "_wrist_yaw_link") for s in ("left", "right")
        ]

        def recorded_score():
            result = original()
            patch = torch.stack([s.data.contact_pos_w[:, 0, 0] for s in r.sensors], 1)
            normals = torch.stack(
                [s.data.force_matrix_w[:, 0, 0] for s in r.sensors], 1
            )
            force = normals.norm(dim=-1)
            poses.append(
                torch.cat([c.obj_pos_w - origin, c.obj_quat_w, -normals.sum(1)], 1)
            )
            if collect:
                snapshots.append(effects.snapshot(c, origin))
            patch = quat_rotate_inverse(
                c.obj_quat_w[:, None].expand(-1, 12, -1), patch - c.obj_pos_w[:, None]
            )
            if recorder is not None:
                recorder.append(c, origin, force, patch)
            gap = (patch.reshape(-1, 2, 6, 3) - r.center[r.choice, :, None]).norm(
                dim=-1
            )
            loaded = force.reshape(-1, 2, 6) > 1.0
            correct = ((gap <= 0.08) & loaded).any(-1).all(-1)
            if a_b_controls:
                other_gap = (
                    patch.reshape(-1, 2, 6, 3) - other_center[:, :, None]
                ).norm(dim=-1)
                alternate.append(((other_gap <= 0.08) & loaded).any(-1).all(-1))
            links = quat_rotate_inverse(
                c.obj_quat_w[:, None].expand(-1, 12, -1),
                c.robot_body_pos_w[:, r.body] - c.obj_pos_w[:, None],
            ).reshape(-1, 2, 6, 3)
            wrists = quat_rotate_inverse(
                c.obj_quat_w[:, None].expand(-1, 2, -1),
                c.robot_body_pos_w[:, wrist_ids] - c.obj_pos_w[:, None],
            )
            axis = torch.nn.functional.normalize(links.mean(-2) - wrists, dim=-1)
            aligned = (axis * intended[..., 3:6]).sum(-1) > 0.25
            shape = (
                (links - intended[..., 6:24].reshape_as(links)).norm(dim=-1).mean(-1)
            )
            faithful = correct & (aligned & (shape < 0.1)).all(-1)
            d = (c.obj_pos_w - goal).norm(dim=-1)
            a = 2 * (target * c.obj_quat_w).sum(-1).abs().clamp(0, 1).acos()
            progress = ((c.obj_pos_w - start) * vec).sum(-1)
            frame = torch.stack(
                [
                    ~done,
                    r.phase(),
                    r.hit[:, 0],
                    correct,
                    loaded.any(-1).all(-1),
                    d,
                    a,
                    progress,
                    c.obj_pos_w[:, 2] - start[:, 2],
                    force.max(1).values,
                    faithful,
                ],
                1,
            )
            frames.append(frame)
            return result

        r.score = recorded_score
        for step in range(int(env.base_env.max_episode_length.max()) + 4):
            if step % 100 == 0:
                print("step", step, "done", int(done.sum()), flush=True)
            if step == 1:
                probe_live(td)
            if audit is not None:
                audit.check(td, c, r, actor)
            if driver is None:
                inputs = actor(td)
            else:
                # Only measured signals and the external command are passed to the
                # driver. The framework actor above is for the diagnostic checks.
                root = torch.cat((c.robot_anchor_pos_w, c.robot_anchor_quat_w), 1)
                ticks = env.base_env.episode_length_buf
                if step in (0, 1):
                    g, mode = driver.commands(root, ticks, td["is_init"])
                    torch.testing.assert_close(mode, td["mode"], rtol=1e-5, atol=1e-5)
                    torch.testing.assert_close(g, td["longterm"], rtol=1e-5, atol=1e-5)
                act, hidden = driver(
                    td["policy"],
                    td["extero"],
                    root,
                    ticks,
                    td["adapt_hx"],
                    td["is_init"],
                )
                inputs = td
                inputs["action"] = act
                inputs["next", "adapt_hx"] = hidden
            tr, td = env.step_and_maybe_reset(inputs)
            for name in ("fall_over", "root_height_below"):
                fall |= (
                    ~done & tr["next", "stats", "termination", name].flatten().bool()
                )
            done |= tr["next", "done"].flatten()
            if done.all():
                break
        if audit is not None:
            audit.finish(Path(os.environ["LOOP_RESULT"]).with_suffix(".portable.json"))
        assert done.all() and len(frames) == step + 1
        live, t, old, correct, both, d, a, proj, dz, force, faithful = torch.stack(
            frames
        ).unbind(-1)
        live = live.bool()
        window = (t >= -10) & (t <= 20) & live

        # Even the longest episode can end before the 25-step hold window.
        # Share the fixed-length, short-trace-safe implementation with physical_metrics.
        streak = effects.streak

        event = streak(correct.bool() & window, 3)
        aligned_event = streak(faithful.bool() & window, 3)
        after = event.int().cummax(0).values.bool() & live
        reached = (d <= 0.15) & (a <= 0.4) & live
        joint = after & reached
        strict_joint = aligned_event.int().cummax(0).values.bool() & reached
        strict_hold = streak(strict_joint, 25).any(0) & ~fall
        stable = streak(joint, 25)
        idx = live.long().sum(0) - 1

        def last(x):
            return x.gather(0, idx[None]).squeeze(0)

        useful = (after & both.bool() & (proj >= 0.10)).any(0)
        progress = ((dist - d) / dist.clamp_min(0.2)).masked_fill(~live, -10).amax(0)
        result = {
            "old_hit": (old.bool() & live).any(0),
            "contact": event.any(0),
            "aligned": aligned_event.any(0),
            "aligned_joint": strict_joint.any(0),
            "aligned_stable": strict_hold,
            "aligned_end": last(streak(strict_joint, 25)) & ~fall,
            "angle_at_closest": a.gather(
                0, d.masked_fill(~live, 1e4).argmin(0)[None]
            ).squeeze(0),
            "goal": reached.any(0),
            "joint": joint.any(0),
            "stable": stable.any(0) & ~fall,
            "end_stable": last(stable) & ~fall,
            "useful": useful,
            "fall": fall,
            "min_m": d.masked_fill(~live, 1e4).amin(0),
            "end_m": last(d),
            "end_rad": last(a),
            "lift": dz.masked_fill(~live, -10).amax(0),
            "progress": progress,
            "length": idx + 1,
            "both_ticks": (after & both.bool()).sum(0),
            "peak_force": force.masked_fill(~live, 0).amax(0),
            "initial_m": dist,
            "contact_ticks": (correct.bool() & window).sum(0),
        }
        # Internal goals use simulator world coordinates; effects are environment-local.
        start_pose[:, :3] -= origin
        goal_pose[:, :3] -= origin
        result.update(
            effects.physical_metrics(
                start_pose,
                goal_pose,
                torch.stack(poses),
                live,
                event,
                aligned_event,
                both,
                fall,
                t,
                mass,
                torch.as_tensor(effects.mesh_corners(), device=done.device),
            )
        )
        result.update(effects.first_grasp(live, both, correct, faithful, event, t))
        # A correct early approach is not a switch. Keep the original window-
        # only definition for historic comparison, and diagnose physical load
        # before movement independently of when the cue was issued.
        result["settled_request"] = (
            result["first_region"]
            & result["aligned"]
            & (result["precontact_motion"] <= 0.05)
        )
        result["horizon"] = horizon
        result["settled_joint"] = (
            result["settled_request"] & result["aligned_joint"] & ~fall
        )
        if a_b_controls:
            # Native is tested against B. B and every generated candidate are tested against A.
            other = streak(torch.stack(alternate) & window, 3).any(0)
            result.update(
                alternate=other,
                exclusive=result["contact"] & ~other,
                exclusive_joint=result["joint"] & ~other,
                exclusive_clean=result["clean_contact"] & ~other,
            )
        for key in ("joint", "partial", "stable"):
            result["first_" + key] = result["first_region"] & result[key] & ~fall
        data = {name: v.cpu().numpy() for name, v in result.items()}
        assert all(np.isfinite(v).all() for v in data.values())
        if recorder is not None:
            recorder.save(
                idx + 1,
                **{
                    k: pool[k]
                    for k in (
                        "lane",
                        "host",
                        "case",
                        "clock",
                        "mode_id",
                        "goal_id",
                        "mass_ratio",
                        "proposal",
                    )
                    if k in pool
                },
            )
        out = Path(os.environ["LOOP_RESULT"])
        if collect:
            info = effects.extract_responses(snapshots, live, event)
            assert torch.equal(info["event_tick"], result["contact_time"])
            # Keep training-only clips in a separate file. Never fit a motion basis
            # on validation or held-out scene trajectories.
            fit = np.flatnonzero(pool["split"] == 0)
            noncontrol = (
                (pool["lane"][fit] >= 2)
                if "donor" in pool
                else np.ones(len(fit), dtype=bool)
            )
            fit = fit[noncontrol]
            np.savez_compressed(
                out.with_suffix(".motions.npz"),
                rows=fit,
                **{k: v[fit].cpu().numpy() for k, v in info.items()},
            )
        np.savez(
            out.with_suffix(".tmp.npz"),
            **data,
            host=pool["host"],
            lane=pool["lane"],
            checkpoint=str(cfg.checkpoint_path),
            applied_actor="torchscript" if driver is not None else "framework",
            physics=c.physics,
            command_dim=int(pool_dim),
        )
        out.with_suffix(".tmp.npz").replace(out)
        print(
            "Completed",
            env.num_envs,
            {key: round(float(v.mean()), 4) for key, v in data.items()},
        )


if __name__ == "__main__":
    evaluate()
