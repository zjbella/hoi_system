"""All 210 native motion IDs at a matched reset, with filtered finger contacts."""

import json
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
def main(cfg: TrainConfig):
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, False)
    cfg.task.randomization = {}
    if cfg.task.name == "G1HoiObjNew":
        # The standalone deterministic actor expects tensors, whereas training
        # uses the lazy materializer on replay. Compute the same features eagerly.
        for group in ("future", "goal"):
            for term in cfg.task.observation[group].values():
                term.functional = False
        # Only in the fixed evaluation harness. The actor never reads these sensors.
        cfg.task.observation.mode = dict(
            hand_request=dict(
                bank_path="",
                pair_path="",
                paired=True,
                native_only=True,
                tracking_only=True,
                track_points=True,
                arm_points=True,
                wrist_only=True,
                program=True,
                command_dim=33,
            )
        )
        cfg.task.reward.object.hand_execution = dict(weight=1.0)
    cfg.task.observation.mode.hand_request.paired = True
    cfg.task.reward.object.hand_execution.weight = (
        1.0  # tracking_only returns zero but drives synchronous metrics
    )
    for obs in cfg.task.observation.policy.values():
        if "noise_std" in obs:
            obs.noise_std = 0.0
    cfg.task.input.action.actions[0].max_delay = 0
    cfg.task.input.action.actions[0].alpha_range = [0.9, 0.9]
    mirror_probe = os.getenv("TEACHER_MIRROR_PROBE") == "1"
    both_sides = os.getenv("TEACHER_BOTH_SIDES") == "1"
    assert not (mirror_probe and both_sides)
    if mirror_probe or both_sides:
        cfg.task.num_envs = 420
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
    assert (
        policy.cfg.name == "ppo_symaug" or getattr(policy.cfg, "stage", "") == "teacher"
    ) and cfg.task.name in (
        "G1HoiObjTrackV2",
        "G1HoiObjNew",
        "G1HoiObjTrackNative",
        "G1HoiObjTrackOpposition",
        "G1HoiObjGrip",
    )
    env.eval()
    env.set_seed(cfg.seed)
    actor = policy.get_rollout_policy("eval").eval()
    c = env.base_env.command_manager
    req = c.hand_request
    assert req.tracking_only and req.paired
    req.pool_host = torch.arange(len(req.families), device=req.device)
    window_test = os.getenv("PROBE_WINDOWS") == "1"
    from hoi1.restarts import PROBES, probe

    if window_test:
        r = req.pool_host
        offsets = probe(req.onset[r], req.event[r], req.eval_goal[r])
        req.pool_host = r.repeat_interleave(len(PROBES))
        req.probe_start = offsets.flatten()
        print("Restart diagnostic", PROBES, "NOT a native full-start score", flush=True)
    intervention = os.getenv("MOTOR_TEST") == "1"
    if intervention:
        from motor_probe import CONDITIONS, Intervention, choose

        assert not window_test
        req.pool_host = choose(req)
        print("PRIVILEGED CONTROL PROBE", CONDITIONS, flush=True)
    if mirror_probe or both_sides:
        assert not (intervention or window_test) and req.total == 420
        req.pool_host = torch.arange(req.total, device=req.device)
    req.pool_offset = 0
    assert len(req.pool_host) == env.num_envs
    out = Path(os.environ["TEACHER_SAMPLER"])
    out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode(), set_exploration_type(ExplorationType.MODE):
        if mirror_probe:
            from teacher_mirror_probe import run_probe

            run_probe(env, policy, actor, req, out)
            os._exit(0)
        td = env.reset()
        assert (req.host == req.choice).all()
        first = c.time_steps.clone()
        if window_test:
            assert torch.equal(first, req.probe_start)
            assert (
                c.local_ids + 1 - first == env.base_env.max_episode_length.flatten()
            ).all()
            assert (c.ref_obj_pos_w - c.obj_pos_w).norm(dim=-1).max() < 5e-5
        else:
            assert (first == 0).all()
        start = c.obj_pos_w.clone()
        dest = c.goal_target.object_pos_w.clone()
        q = c.goal_target.object_quat_w.clone()
        host = req.host.clone()
        if intervention:
            motor = Intervention(
                env.base_env, req, host, float(os.getenv("MOTOR_GAIN", "0.60"))
            )
        limit = env.base_env.max_episode_length.flatten().clone()
        n = env.num_envs
        done = torch.zeros(n, device=start.device, dtype=torch.bool)
        flags = {
            k: done.clone()
            for k in (
                "goal",
                "pos",
                "force",
                "move",
                "xy",
                "force_then_xy",
                "matched_hands",
                "loaded_motion",
            )
        }
        raw = {
            "xy_max": start[:, 0].clone().zero_(),
            "motion_err_sum": start[:, 0].clone().zero_(),
        }
        original = req.score
        origin = env.base_env.episode_origin
        record = None
        if os.getenv("RECORD"):
            ids = torch.arange(len(host), device=host.device)
            if os.getenv("RECORD") == "test":
                ids = ids[
                    torch.as_tensor(
                        np.load(
                            Path(__file__).resolve().parents[1]
                            / "outputs/reference_pairs.npz"
                        )["held"],
                        device=host.device,
                    )
                ]
            record = effects.Trace(out / "native.trace.npz", c, origin, ids)
        finger_ids = [c.motion_body_names.index(a) for a in req.names]
        assert (host == req.pool_host).all()

        # Capture inside the reward, before Isaac auto-resets terminal rows.
        runtime = []
        initial = {
            "valid": c._valid_clip_ids.clone(),
            "host": host,
            "clip": c.clip_ids.clone(),
            "goal": c.local_ids.clone(),
            "root_v": c.robot_anchor_lin_vel_w.clone(),
            "root_w": c.robot_anchor_ang_vel_w.clone(),
            "obj_v": c.obj_lin_vel_w.clone(),
            "obj_w": c.obj_ang_vel_w.clone(),
            "joint_v": c.robot_joint_vel[:, c.motion_joint_ids].clone(),
            "tips": c.robot_body_pos_w[
                :, [c.robot.body_names.index(k) for k in req.names]
            ].clone()
            - origin[:, None],
            "label0": c.ref_contact_label[:, finger_ids].clone(),
            "body_order": finger_ids,
            "onset": req.onset[host].clone(),
            "checkpoint": str(Path(cfg.checkpoint_path).resolve()),
            "mass": c.object.root_physx_view.get_masses().clone(),
            "inertia": c.object.root_physx_view.get_inertias().clone(),
            "table_material": c.object.root_physx_view.get_material_properties().clone(),
            "robot_material": c.robot.root_physx_view.get_material_properties().clone(),
        }

        if hasattr(req, "source_ids"):
            initial["source_ids"] = req.source_ids[host]

        def measure():
            r = original()
            runtime.append(
                torch.cat(
                    (
                        c.time_steps[:, None],
                        c.clip_ids[:, None],
                        (c.ref_contact_label[:, finger_ids] > 0).long(),
                    ),
                    dim=1,
                ).int()
            )
            shift = c.obj_pos_w - start
            xy = shift[:, :2].norm(dim=-1)
            pos = (c.obj_pos_w - dest).norm(dim=-1) <= 0.15
            force = (
                torch.stack(
                    [s.data.force_matrix_w[:, 0, 0].norm(dim=-1) for s in req.sensors],
                    1,
                ).amax(1)
                > 1
            )
            active = req.active[host]
            expected = (c.ref_contact_label[:, finger_ids] > 0).view(-1, 2, 6)
            f = torch.stack(
                [s.data.force_matrix_w[:, 0, 0].norm(dim=-1) for s in req.sensors], 1
            ).reshape(-1, 2, 6)
            if record is not None:
                patch = None
                if req.track_points:
                    xyz = torch.stack(
                        [s.data.contact_pos_w[:, 0, 0] for s in req.sensors], 1
                    )
                    patch = quat_rotate_inverse(
                        c.obj_quat_w[:, None].expand(-1, 12, -1),
                        xyz - c.obj_pos_w[:, None],
                    )
                record.append(c, origin, f.flatten(1), patch)
            present = ((f > 1) & expected).any(-1)
            match = (present | ~active).all(-1) & ~done
            flags["matched_hands"] |= match
            flags["loaded_motion"] |= match & (shift.norm(dim=-1) >= 0.20)
            flags["force"] |= force & ~done
            flags["move"] |= (shift.norm(dim=-1) >= 0.2) & ~done
            flags["xy"] |= (xy >= 0.2) & ~done
            flags["force_then_xy"] |= (xy >= 0.2) & flags["force"] & ~done
            flags["pos"] |= pos & ~done
            flags["goal"] |= (
                pos & ((c.obj_quat_w * q).sum(-1).abs() >= np.cos(0.2)) & ~done
            )
            raw["xy_max"] = torch.maximum(raw["xy_max"], xy * (~done))
            raw["motion_err_sum"] += (c.ref_obj_pos_w - c.obj_pos_w).norm(dim=-1) * (
                ~done
            )
            return r

        req.score = measure
        length = limit.clone().zero_()
        timeout = done.clone()
        success = done.clone()
        print(
            "sampler",
            n,
            "longest",
            int(limit.max()),
            "mirrored",
            int((host >= 210).sum()),
            flush=True,
        )
        for step in range(max(int(limit.max()), cfg.task.max_episode_length)):
            action = actor(td)
            if intervention:
                action = motor.apply(action, step)
            tr, td = env.step_and_maybe_reset(action)
            ended = tr["next", "done"].flatten() & ~done
            stats = tr["next", "stats"]
            timeout |= (
                ended & stats["termination", "max_episode_length"].flatten().bool()
            )
            success |= ended & stats["success"].flatten().bool()
            length = torch.where(ended, step + 1, length)
            done |= ended
            if step % 100 == 0:
                print(step, int(done.sum()), flush=True)
            if done.all():
                break
        assert done.all() and torch.equal(timeout, limit == length)
        initial["reward"] = torch.stack(runtime)
        np.savez_compressed(
            out / "alignment_runtime.npz",
            **{
                k: v.cpu().numpy() if torch.is_tensor(v) else v
                for k, v in initial.items()
            },
        )
        if record is not None:
            record.save(
                length,
                host=host.cpu().numpy(),
                clock=(req.event[host] - first).cpu().numpy(),
                start_frame=first.cpu().numpy(),
            )
        assert torch.equal(success, length >= 0.9 * limit)
        metrics = {"success": success, "timeout": timeout, **flags}
        report = {}
        cohorts = {
            "all": done,
            "timeout": timeout,
            "one_hand": req.active[host].sum(1) == 1,
            "two_hands": req.active[host].sum(1) == 2,
            "held_single": req.held[host] & (req.active[host].sum(1) == 1),
            "held_dual": req.held[host] & req.active[host].all(1),
        }
        if both_sides:
            assert torch.equal(limit[:210], limit[210:])
            assert torch.equal(req.active[:210], req.active[210:].flip(1))
            cohorts = {
                f"{side}_{k}": v & mask
                for side, mask in (("original", host < 210), ("reflected", host >= 210))
                for k, v in cohorts.items()
                if k in ("all", "one_hand", "two_hands")
            }
        if window_test:
            lane = torch.arange(n, device=req.device) % len(PROBES)
            cohorts = {
                f"{label}_{key}": (lane == j) & mask
                for j, label in enumerate(PROBES)
                for key, mask in cohorts.items()
                if key in ("one_hand", "two_hands")
            }
        if intervention:
            lane = torch.arange(n, device=req.device) % len(CONDITIONS)
            cohorts = {name: lane == i for i, name in enumerate(CONDITIONS)}
        for name, mask in cohorts.items():
            report[name] = {
                "n": int(mask.sum()),
                **{k: int((v & mask).sum()) for k, v in metrics.items()},
                "xy_max_median": raw["xy_max"][mask].median().item(),
                "mean_tracking_median": (raw["motion_err_sum"] / length)[mask]
                .median()
                .item(),
            }
        print(report, flush=True)
        np.savez_compressed(
            out / "first.npz",
            **{
                k: v.cpu().numpy()
                for k, v in dict(
                    host=host,
                    limit=limit,
                    length=length,
                    start_frame=first,
                    **metrics,
                    **raw,
                ).items()
            },
        )
        (out / "report.json").write_text(json.dumps(report, indent=2))
    os._exit(0)


if __name__ == "__main__":
    main()
