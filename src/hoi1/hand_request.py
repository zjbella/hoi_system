"""Hand-only commands. The rest of the body is free to coordinate the reach."""

import hashlib
import os

import numpy as np
import torch
from active_adaptation.envs.mdp.observations.base import ObservationV2
from active_adaptation.envs.mdp.rewards.base import RewardV2
from active_adaptation.utils.math import quat_rotate_inverse
from active_adaptation.utils.symmetry import SymmetryTransform

from . import fidelity as fd
from . import hand_surface
from .commands.data import _resolve_motion_path
from .commands.generated_bank import GeneratedMotionBank


def freedom(cmd):
    request = getattr(cmd, "hand_request", None)
    return 0.0 if request is None else request.conflict()[:, None]


class hand_request(ObservationV2):
    """Two active bits, two object-frame regions, and time until the grasp event."""

    def __init__(
        self,
        bank_path: str,
        pair_path: str,
        strategy: str = "aligned",
        native_only: bool = False,
        tracking_only: bool = False,
        cross_probability: float = 0.0,
        paired: bool = False,
        program: bool = False,
        command_dim: int = 195,
        transport: bool = False,
        effects_curriculum: bool = False,
        goal_damping: bool = False,
        sampling: str = "fixed",
        flip_probability: float = 0.0,
        arm_points: bool = False,
        palm_pose: bool = False,
        surface_mode: str = "off",
        wrist_only: bool = False,
        track_points: bool = False,
        label_probe: bool = False,
        preview: bool = False,
        mask_preview: bool = False,
    ):
        super().__init__()
        if not 0 <= cross_probability <= 1:
            raise ValueError("Invalid donor probability")
        if sampling not in ("fixed", "uniform"):
            raise ValueError(f"Unknown request sampling: {sampling}")
        if sampling == "uniform" and (tracking_only or cross_probability):
            raise ValueError(
                "Uniform sampling replaces cross_probability and is student-only"
            )
        if not 0 <= flip_probability <= 1:
            raise ValueError("Invalid hand flip probability")
        if label_probe and not paired:
            raise ValueError("Label probes require a fixed evaluation triple")
        if flip_probability and (tracking_only or paired or strategy != "aligned"):
            raise ValueError("Use flips only for aligned student training")
        self.legacy = os.getenv("LEGACY245") == "1"
        self.variant = os.getenv("FIDELITY", "")
        self.rich = bool(self.variant)
        if surface_mode not in ("off", "reward", "command"):
            raise ValueError(surface_mode)
        if surface_mode != "off" and (
            not arm_points
            or self.rich
            or preview
            or strategy != "aligned"
            or self.legacy
            or tracking_only
            or os.getenv("CANDIDATE_BANK")
        ):
            raise ValueError("Surface guidance requires the aligned 21-D arm student")
        if wrist_only and (not arm_points or self.rich or preview or self.legacy):
            raise ValueError(
                "Wrist-only guidance requires the plain or surface arm condition"
            )
        if program and command_dim not in (15, 33, 195):
            raise ValueError("Use the 15, 33 or 195 dimensional hand command")
        self.palm_pose = palm_pose
        if palm_pose and (arm_points or preview or program or self.legacy or self.rich
                          or native_only or tracking_only or surface_mode != "off"
                          or strategy != "aligned" or os.getenv("CANDIDATE_BANK")):
            raise ValueError("Palm pose requires the aligned hand-only student")
        self.command_dim = 27 if palm_pose else command_dim
        self.program = program
        self.transport = transport
        self.goal_damping = bool(goal_damping and effects_curriculum)
        self.effects_curriculum = bool(effects_curriculum and transport and not paired)
        if effects_curriculum and (not transport or not program):
            raise ValueError("Physical effect curriculum needs the transport task")
        if program and not (
            arm_points and wrist_only and track_points and not self.rich
        ):
            raise ValueError(
                "The program needs wrist-only guidance and physical patch sensors"
            )
        self.wrist_only = wrist_only
        self.track_points = palm_pose or track_points or os.getenv("CONTACT_AUDIT") == "1"
        self.surface_mode = surface_mode
        self.ticks = 0
        self.budget = float(os.getenv("FIDELITY_STEPS", "54912"))
        self.flip_probability = 0.3 if self.rich and not paired else flip_probability
        self.label_probe = label_probe
        if preview and (not arm_points or strategy != "aligned"):
            raise ValueError("Preview requires the aligned arm condition")
        if mask_preview and not (paired and preview):
            raise ValueError("Forced masking is only used for paired preview ablation")
        self.preview, self.mask_preview = preview, mask_preview
        self.arm_points = arm_points
        self.sampling = sampling
        self.prob = cross_probability
        self.paired = paired
        if strategy not in ("aligned", "local"):
            raise ValueError(strategy)
        self.strategy = strategy
        self.tracking_only = tracking_only
        if tracking_only and self.prob:
            raise ValueError("Teacher receives A only")
        self.native_only = native_only
        if native_only:
            if (
                not (
                    self.tracking_only
                    and self.program
                    and self.track_points
                    and self.command_dim == 33
                )
                or self.transport
            ):
                raise ValueError(
                    "Raw reference schedule requires the 33D tracking teacher"
                )
            from .grip_teacher import NAMES

            self.names = list(NAMES)
            return
        self.path = _resolve_motion_path(bank_path)
        self.pair_path = _resolve_motion_path(pair_path)
        with np.load(self.path) as z:
            if str(z["mode"]) != ("rollout_exact" if os.getenv("HOI_ROLLOUT_DIR") else "reconstruct"):
                raise ValueError("Event labels require the aligned reconstruction bank")
            self.names = z["contact_body_names"].tolist()
            self.families = [str(n).rsplit("_v", 1)[0] for n in z["motion_names"]]
        if [s[:2] for s in self.names] != ["L_"] * 6 + ["R_"] * 6:
            raise ValueError("Unexpected hand order")

    def edit_spec(self, scene_config):
        from isaaclab.sensors import ContactSensorCfg

        for i, name in enumerate(self.names):
            setattr(
                scene_config,
                f"hand_obj_{i}",
                ContactSensorCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/" + name,
                    filter_prim_paths_expr=["{ENV_REGEX_NS}/object"],
                    history_length=0,
                    track_contact_points=self.track_points,
                    max_contact_data_count_per_prim=8 if self.track_points else 4,
                ),
            )

    def _calendar(self, c, fi, reference_indices, event_by_clip):
        motion = c.motion
        # Select a common post-contact goal distribution for A and B. Exclude
        # goals already inside tolerance and episodes ending before the event.
        contact = motion.contact_label[:, fi].gt(0).any(1)
        starts = motion.clip_starts[:-1]
        ids = torch.repeat_interleave(
            torch.arange(len(starts), device=self.device), motion.clip_lengths
        )
        local = torch.arange(len(ids), device=self.device) - starts[ids]
        first = torch.full_like(starts, len(ids)).scatter_reduce_(
            0, ids, torch.where(contact, local, len(ids)), reduce="amin"
        )
        self.onset = first[reference_indices]
        moved = (motion.object_pos_w - motion.object_pos_w[starts[ids]]).norm(
            dim=-1
        ) > 0.20
        eligible = contact & moved & (local >= event_by_clip[ids] + 20)
        clips = torch.arange(len(starts), device=self.device)
        grid = torch.arange(int(motion.clip_lengths.max()), device=self.device)
        valid = (grid[None] < motion.clip_lengths[:, None]) & eligible[
            (starts[:, None] + grid).clamp_max(len(ids) - 1)
        ]
        c._goal_counts = valid.sum(1)
        if (c._goal_counts == 0).any():
            raise ValueError("No nontrivial post-contact goal for some hosts")
        c._goal_table = valid.int().argsort(dim=1, descending=True, stable=True)
        self.eval_goal = c._goal_table[clips, c._goal_counts // 2]

    def _native(self, env, c):
        # No generated trajectory, donor lookup or contact command. Only the
        # scheduling integers are shared, preserving the A/B evaluation horizon.
        import json
        from pathlib import Path

        m = c.motion
        directory = os.getenv("HOI_ROLLOUT_DIR")
        config = Path(directory) if directory else Path(__file__).resolve().parents[2] / "configs"
        cues = json.loads((config / "reference_events.json").read_text())
        with np.load(m.motion_path, allow_pickle=False) as raw:
            names = list(raw["motion_names"])
        if directory or not getattr(c, "raw_sequence", False):
            assert list(cues) == names
        if directory:
            from .raw_tracking import rollout_families
            family = torch.tensor(rollout_families(m.motion_path), device=self.device)
            with open(m.motion_path, "rb") as fp:
                assert hashlib.file_digest(fp,"sha256").hexdigest() == json.loads((config/"archive.json").read_text())["motion_sha256"]
        else:
            family = torch.arange(len(names),device=self.device) // 5
        assert m.num_clips in (len(names), 2 * len(names))
        n = len(names)
        self.families = [k.rsplit("_v", 1)[0] for k in names]
        self.total = m.num_clips
        self.sensors = [env.scene.sensors[f"hand_obj_{i}"] for i in range(12)]
        self.body = [c.robot.body_names.index(k) for k in self.names]
        fi = [m.body_names.index(k) for k in self.names]
        ids = torch.arange(self.total, device=self.device)
        if not directory and getattr(c, "raw_sequence", False):
            from .raw_tracking import matched_schedule
            assert self.paired
            matched_schedule(self, c, fi)
        else:
            self.event = torch.tensor(list(cues.values()), device=self.device)[ids % n]
            self.active = (
                (m.contact_label[m.frame_indices(ids, self.event)][:, fi] > 0)
                .view(-1, 2, 6)
                .any(-1)
            )
            assert self.active.any(-1).all()
            self.held = (family[ids % n] % 5) == 0
            self._calendar(c, fi, ids, self.event)
        if not self.paired:
            valid = c._valid_clip_ids
            c._valid_clip_ids = valid[family[valid % n] % 5 > 1]
        self.host = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.choice = self.host
        self.labels = ("end_pose", "end_moved", "single_cue", "full_length")
        self.counters = torch.zeros(3, 1 + len(self.labels), device=self.device)
        self.initial_draw = False
        self.zero = torch.zeros(self.num_envs, self.command_dim, device=self.device)
        print(
            "Reference-only tracking: eligible IDs",
            c._valid_clip_ids.tolist(),
            flush=True,
        )

    def _initialize(self, env):
        super()._initialize(env)
        c = self.command_manager
        c.hand_request = self
        if self.native_only:
            return self._native(env, c)
        self.bank = b = GeneratedMotionBank(self.path, c.motion, self.device)
        if self.legacy:
            assert self.paired and not self.rich
            self.joint_ids = [b.joint_names.index(name) for name in c.robot.joint_names]
            self.cross_probability = 0
        self.sensors = [env.scene.sensors[f"hand_obj_{i}"] for i in range(12)]
        self.body = [c.robot.body_names.index(n) for n in self.names]
        ids = [b.body_names.index(n) for n in self.names]
        p = (
            b.seq["body_pos_w_seq"][:, :, ids]
            - b.seq["object_pos_w_seq"][:, :, None, :]
        )
        q = b.seq["object_quat_w_seq"][:, :, None, :].expand(-1, -1, 12, -1)
        fingers = quat_rotate_inverse(q, p).reshape(*p.shape[:2], 2, 6, 3)
        motion = c.motion
        # The crop is 50 frames, but the decoded knots are sampled at 0,5,...,45.
        self.event = b.reference_window_start + (b.num_frames - 1) * b.frame_stride
        ix = motion.frame_indices(b.reference_indices, self.event)
        fi = [motion.body_names.index(n) for n in self.names]
        labels = (motion.contact_label[ix][:, fi] > 0).reshape(-1, 2, 6)
        self.active = labels.any(-1)
        if not self.active.any(1).all():
            raise ValueError("Empty endpoint hand request")
        # A frame-index error or a different bank would silently break supervision.
        aligned = quat_rotate_inverse(
            motion.object_quat_w[ix, None].expand(-1, 12, -1),
            motion._body_pos_w[ix][:, fi] - motion.object_pos_w[ix, None],
        )
        if (aligned - fingers[:, -1].flatten(1, 2)).norm(dim=-1).max() > 0.002:
            raise ValueError(
                "Reconstructed endpoint is not aligned to motion. Check frames and symmetry."
            )
        n = len(self.families)
        total = len(fingers)
        assert total in (n, 2 * n)
        self.total = total
        with (
            np.load(self.pair_path, allow_pickle=False) as data,
            open(self.path, "rb") as src,
        ):
            if str(data["bank_sha"]) != hashlib.file_digest(src, "sha256").hexdigest():
                raise ValueError("Wrong reconstruction")

            def tensor(key):
                return torch.as_tensor(data[key], device=self.device)

            assert torch.equal(self.event[:n], tensor("event"))
            assert torch.equal(self.active[:n], tensor("active"))
            assert torch.allclose(
                fingers[:n].mean(3), tensor("path").float(), atol=0.001
            )
            ids = tensor("donors").long()
            rollout = bool(os.getenv("HOI_ROLLOUT_DIR"))
            if rollout:
                from .raw_tracking import rollout_families
                family = tensor("family").long()
                np.testing.assert_array_equal(family.cpu().numpy(), rollout_families(motion.motion_path))
                if ((ids[:,1:] >= 0) & (family[ids[:,1:].clamp_min(0)] % 5 <= 1)).any():
                    raise ValueError("Evaluation family in training donors")
            else:
                family = torch.arange(n, device=self.device) // 5
            self.held = tensor("held").repeat(total // n)
            if (ids[:, 0] < 0).any() or (ids >= n).any() or (not rollout and (ids[:, 1] < 0).any()):
                raise ValueError("Missing or invalid donors")
            if ((ids[:, 1:] == ids[:, :1]) & self.held[:n, None]).any():
                raise ValueError("Reserved donor in training")
            center = tensor("center").float()
            rotation = tensor("rot").float()
            paths = tensor("path").float().unsqueeze(0) @ rotation[:, None, None]
            if self.arm_points:
                # Keep the reconstructed wrist/elbow *offsets* relative to each
                # hand, so the condition encodes approach geometry in table axes.
                links = [
                    f"{side}_{link}_link"
                    for side in ("left", "right")
                    for link in (
                        ("wrist_yaw",) if self.wrist_only else ("wrist_yaw", "elbow")
                    )
                ]
                self.arm_ids = [c.robot.body_names.index(name) for name in links]
                bi = [b.body_names.index(name) for name in links]
                raw = (
                    b.seq["body_pos_w_seq"][:n, -1, bi]
                    - b.seq["object_pos_w_seq"][:n, -1, None]
                )
                xyz = quat_rotate_inverse(q[:n, -1, : len(links)], raw)
                self.arm_targets = (xyz[None] @ rotation[:, None]).reshape(
                    4, n, 2, len(links) // 2, 3
                )
                if total == 2 * n:
                    flipped = self.arm_targets.flip(2) * fingers.new_tensor([1, -1, 1])
                    self.arm_targets = torch.cat([self.arm_targets, flipped], 1)
                self.arm_targets = self.arm_targets.flatten(0, 1)
            if self.preview:
                # Same bank index, per-knot object axes and table symmetries as the
                # hand command. Do not query future frames from the host motion.
                if b.num_frames != 10 or b.frame_stride != 5:
                    raise ValueError("Preview expects 10 knots at 10 Hz")
                names = ["pelvis", "torso_link"] + [
                    f"{side}_{part}_link"
                    for side in ("left", "right")
                    for part in ("shoulder_pitch", "elbow", "wrist_yaw")
                ]
                bi = [b.body_names.index(name) for name in names]
                raw = (
                    b.seq["body_pos_w_seq"][:n, :, bi]
                    - b.seq["object_pos_w_seq"][:n, :, None]
                )
                xyz = quat_rotate_inverse(q[:n, :, :8], raw)
                body = xyz.unsqueeze(0) @ rotation[:, None, None]
                if total == 2 * n:
                    reflected = body[
                        :, :, :, [0, 1, 5, 6, 7, 2, 3, 4]
                    ] * fingers.new_tensor([1, -1, 1])
                    body = torch.cat([body, reflected], 1)
                self.body_paths = body.flatten(0, 1).contiguous()
                # Catch frame, rotation or mirror mismatches before a long run.
                arms = self.body_paths[:, -1, [4, 3, 7, 6]]
                torch.testing.assert_close(
                    arms, self.arm_targets.flatten(1, 2), atol=1e-4, rtol=1e-4
                )
                self.lookahead = torch.tensor([5, 15], device=self.device)
                self.show_preview = torch.ones(
                    self.num_envs, dtype=torch.bool, device=self.device
                )
                print(
                    f"Contact preview: links={names}, mask={self.mask_preview}, paired={self.paired}",
                    flush=True,
                )
            # Index = quarter turns * total + original/mirrored bank index.
            # Reflection comes after rotation, including left-right channel swap.
            if total == 2 * n:
                sign = fingers.new_tensor([1, -1, 1])
                center = torch.cat((center, center.flip(2) * sign), dim=1)
                paths = torch.cat((paths, paths.flip(3) * sign), dim=1)
                assert torch.equal(self.active[n:], self.active[:n].flip(1))
            if self.palm_pose:
                from hoi_geometry.palm import BASE_NAMES, align
                self.palm_ids = [c.robot.body_names.index(name) for name in BASE_NAMES]
                ids_base = [b.body_names.index(name) for name in BASE_NAMES]
                pt = (b.seq["body_pos_w_seq"][:n, -1, ids_base]
                      - b.seq["object_pos_w_seq"][:n, -1, None])
                local = quat_rotate_inverse(q[:n, -1, :6], pt).reshape(n, 2, 3, 3)
                self.palm_targets = align(local, fingers[:n, -1], center, rotation, total == 2*n)
                if not torch.isfinite(self.palm_targets).all():
                    raise ValueError("Invalid contact frame")
                print("Palm27 enabled, 9 hand command + 2 x 9 geometry", flush=True)
            self.center = center.flatten(0, 1)
            self.paths = paths.flatten(0, 1)
            if self.surface_mode != "off":
                self.axes = hand_surface.flexion_axes(self.device)
                with np.load(self.path) as z:
                    q_obj = torch.as_tensor(
                        z["contact_quat_obj"], device=self.device, dtype=torch.float32
                    )
                assert q_obj.shape == (n, 12, 4)
                torch.testing.assert_close(
                    q_obj.norm(dim=-1), torch.ones_like(q_obj[..., 0])
                )
                self.facing = hand_surface.targets(
                    q_obj, self.axes, rotation, total == 2 * n
                )
                print(
                    f"Surface mode={self.surface_mode}, targets={tuple(self.facing.shape)}",
                    flush=True,
                )
            if self.rich:
                assert self.arm_points and not self.preview
                cloud = (
                    fingers[:n, -1].reshape(n, 12, 3)[None] @ rotation[:, None]
                ).reshape(4, n, 2, 6, 3)
                if total == 2 * n:
                    cloud = torch.cat([cloud, cloud.flip(2) * sign], 1)
                self.detail = fd.describe(cloud.flatten(0, 1), self.center, self.paths)
            if self.program:
                from .program import build

                self.program_detail = build(self, b, n, total, fingers, rotation, q)
                self.run = torch.zeros(
                    self.num_envs, dtype=torch.long, device=self.device
                )
                self.acquired = self.run.bool()
                self.finished = self.run.bool()
                self.prev = self.run.float() - 1
                self.dwell = self.run.clone()
            self.active = self.active.repeat(4, 1)
            encoded = ids.clamp_min(0) + tensor("turn").long() * total
            if total == 2 * n:
                encoded = torch.cat([encoded, encoded + n])
            self.pair_donor = encoded[:, 0]
            self.donors = encoded[:, 1:]
            self.count = (ids[:, 1:] >= 0).sum(1).repeat(total // n)
            if self.sampling == "uniform":
                # For k eligible training donors, each of A and the k donors gets
                # probability 1/(k+1). No padding or reserved pairs are sampled.
                k = self.count.float()
                self.uniform_cross = k / (k + 1)
                print(
                    f"Uniform request pool, mean cross={self.uniform_cross.mean().item():.6f}",
                    flush=True,
                )
            print(
                f"Reference handoff: {self.strategy}, teacher={self.tracking_only}, train={int(self.count[:n].sum())}, cross={self.prob if self.sampling == 'fixed' else self.sampling}",
                flush=True,
            )
        if os.getenv("CANDIDATE_BANK"):
            assert self.rich and self.paired and not self.label_probe
            with np.load(os.environ["CANDIDATE_BANK"]) as pool:
                rows = (
                    np.arange(n) * 0
                    + np.arange(n)
                    + n * int(os.environ["CANDIDATE_INDEX"])
                )
                assert np.array_equal(pool["host"][rows], np.arange(n))

                def read(name):
                    return torch.as_tensor(pool[name][rows], device=self.device)

                center, path = read("center"), read("path")
                new = dict(
                    center=center,
                    paths=path,
                    arm_targets=read("arm"),
                    active=read("active"),
                    detail=fd.describe(read("points"), center, path),
                )
                for attr, val in new.items():
                    assert torch.isfinite(val).all()
                    setattr(self, attr, torch.cat((getattr(self, attr), val)))
                self.pair_donor = torch.arange(n, device=self.device) + 4 * total
        order = torch.arange(motion.num_clips, device=self.device)
        self._calendar(
            c, fi, b.reference_indices, self.event[b.sample_for_reference(order)]
        )
        if os.getenv("LOOP_EVAL"):
            assert self.paired and (self.arm_points or self.palm_pose) and self.track_points
            with np.load(os.environ["LOOP_EVAL"]) as pool:

                def tensor(key):
                    return torch.as_tensor(pool[key], device=self.device)

                self.pool_host = tensor("host").long()
                self.pool_offset = len(self.center)
                if "clock" in pool:
                    self.clock = tensor("clock").long()
                if self.program:
                    from .program import canonical

                    self.program_detail = torch.cat(
                        [
                            self.program_detail,
                            canonical(tensor("detail"), tensor("center")),
                        ]
                    )
                assert self.pool_host.shape == (self.num_envs,)
                if "reset_joint_pos" in pool:
                    self.external = {
                        key.removeprefix("reset_"): tensor(key).float()
                        for key in pool.files
                        if key.startswith("reset_") or key in ("goal", "quat")
                    }
                else:
                    assert torch.equal(self.eval_goal[self.pool_host], tensor("frame"))
                attrs = dict(
                    center=tensor("center"),
                    paths=tensor("path"),

                    active=tensor("active"),
                )
                if self.palm_pose:
                    attrs["palm_targets"] = tensor("palm_targets")
                else:
                    attrs["arm_targets"] = tensor("arm")[:, :, : self.arm_targets.size(2)]
                for key, value in attrs.items():
                    assert torch.isfinite(value).all()
                    setattr(self, key, torch.cat([getattr(self, key), value]))
        self.host = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.transport_clock = self.host.clone()
        self.choice = self.host.clone()
        self.other = self.host.clone()
        self.streak = torch.zeros(
            self.num_envs, 2, dtype=torch.long, device=self.device
        )
        self.hit = torch.zeros_like(self.streak, dtype=torch.bool)
        self.reached = self.hit[:, 0].clone()
        self.joint = self.reached.clone()
        self.labels = (
            "window",
            "hand",
            "goal",
            "joint",
            "fall",
            "other",
            "exclusive",
            "wrong_only",
            "exclusive_joint",
            "switch",
            "guided",
        )
        self.disabled = torch.zeros_like(self.hit)
        self.violated = self.reached.clone()
        self.labels += ("forbidden_touch",)
        if self.rich:
            self.labels += ("faithful", "faithful_joint")
        self.counters = torch.zeros(3, 1 + len(self.labels), device=self.device)
        self.records = {}
        if self.program:
            self.labels += ("loaded", "stable")
            if self.effects_curriculum:
                from .transport import initialize

                initialize(self, c)
                self.labels += (
                    "first_joint",
                    "premature",
                    "early_swap",
                    "partial",
                    "free_goal",
                )
            self.counters = torch.zeros(3, 1 + len(self.labels), device=self.device)
            if not self.paired:
                # Withhold entire families (including mirrored variants) for the V2 pipeline.
                permitted = family % 5 > 1
                permitted &= ~self.held[:n]
                valid = c._valid_clip_ids
                c._valid_clip_ids = valid[permitted[valid % n]]
                if self.transport:
                    c._valid_clip_ids = c._valid_clip_ids[
                        self.active[c._valid_clip_ids].all(-1)
                    ]
                # Train donors exclude reserved diagnostic and test families.
                donor_ok = permitted[self.donors % n] & (
                    torch.arange(self.donors.size(1), device=self.device)
                    < self.count[:, None]
                )
                # A single-hand cue is not an interchangeable donor for a
                # two-hand carry. Keep identity changes within the same count.
                donor_ok &= self.active[self.donors].sum(-1) == self.active[:total].sum(
                    -1, keepdim=True
                )
                self.donors = self.donors.gather(
                    1, donor_ok.int().argsort(1, descending=True)
                )
                self.count = donor_ok.sum(1)
                if self.sampling == "uniform":
                    self.uniform_cross = self.count.float() / (1 + self.count)
                print(
                    "Allowed starts",
                    len(c._valid_clip_ids),
                    "same-count donor pairs",
                    int(self.count[c._valid_clip_ids].sum()),
                    flush=True,
                )
                if self.transport:
                    assert (self.count[c._valid_clip_ids] > 0).all()
                    assert self.active[c._valid_clip_ids].all()
                if self.transport and os.getenv("TRAIN_REPLAY"):
                    from .program import install_feedback

                    install_feedback(self, os.environ["TRAIN_REPLAY"])
        if self.program and self.command_dim == 33:
            from .compact import compact

            self.sparse_hand = compact(self.program_detail)
        if self.rich:
            self.strict = torch.zeros_like(self.hit[:, 0])
            self.finished = self.strict.clone()
            self.dwell = self.streak[:, 0].clone()
            self.last_err = self.strict.float()

    def reset(self, env_ids, tensordict):
        if self.native_only:
            c = self.command_manager
            self.host[env_ids] = c.clip_ids[env_ids]
            if (
                not self.initial_draw
                and not self.paired
                and len(env_ids) == self.num_envs
                and os.getenv("RUN_DIR")
            ):
                from pathlib import Path

                h = self.host
                assert torch.isin(h, c._valid_clip_ids).all()
                assert torch.equal(c.local_ids, self.env.max_episode_length.flatten())
                draw = dict(
                    valid=c._valid_clip_ids,
                    host=h,
                    goal=c.local_ids,
                    onset=self.onset[h],
                    event=self.event[h],
                    active=self.active[h],
                )
                save = Path(os.environ["RUN_DIR"]) / (
                    "sampled_rank" + os.getenv("RANK", "0") + ".npz"
                )
                np.savez_compressed(
                    save, **{k: v.cpu().numpy() for k, v in draw.items()}
                )
                self.initial_draw = True
            return
        h = self.bank.sample_for_reference(self.command_manager.clip_ids[env_ids])
        if self.program:
            self.run[env_ids] = 0
            self.dwell[env_ids] = 0
            self.finished[env_ids] = False
            self.acquired[env_ids] = False
            self.prev[env_ids] = -1
            if self.effects_curriculum:
                from .transport import reset

                reset(self, env_ids)
        if self.rich:
            self.strict[env_ids] = False
            self.finished[env_ids] = False
            self.dwell[env_ids] = 0
            self.last_err[env_ids] = -1

            if not self.paired:
                u = fd.progress(self)
                self.prob = 0.15 + 0.45 * min(1.0, u / 0.50)
                self.flip_probability = 0.30 * min(1.0, max(0.0, (u - 0.1) / 0.4))
        if self.paired:
            cross = env_ids % 3 == 2
            d = self.pair_donor[h]
            # A repeated host in a teacher audit still uses its own request.
            # Environment row numbers identify requests only in actor pools.
            if hasattr(self, "probe_start") or (
                self.tracking_only and hasattr(self, "pool_host")
            ):
                cross = torch.zeros_like(cross)
                d = h
            elif hasattr(self, "pool_host"):
                cross = torch.ones_like(cross)
                d = env_ids + self.pool_offset
        else:
            rand = torch.rand(2, len(h), device=self.device)
            d = self.donors[h, (self.count[h] * rand[1]).long()]
            prob = self.uniform_cross[h] if self.sampling == "uniform" else self.prob
            if self.program:
                prob = prob * min(1.0, self.ticks / (0.35 * self.budget))
            cross = (rand[0] < prob) & (self.count[h] > 0)
        if getattr(self, "label_probe", False):
            cross = torch.zeros_like(cross)
        self.host[env_ids] = h
        if self.transport and not self.paired:
            # Decouple the trigger from A: interpolate towards a task clock with bounded jitter.
            u = min(1.0, self.ticks / (0.4 * self.budget))
            proposal = 165 + torch.randint(-15, 16, (len(h),), device=self.device)
            self.transport_clock[env_ids] = torch.lerp(
                self.event[h].float(), proposal.float(), u
            ).long()
        self.choice[env_ids] = torch.where(cross, d, h)
        self.other[env_ids] = torch.where(cross, h, d)
        if hasattr(self, "feedback_row"):
            j = self.feedback_row[env_ids]
            self.choice[env_ids] = torch.where(
                j >= 0, j + self.feedback_start, self.choice[env_ids]
            )
            self.other[env_ids] = torch.where(j >= 0, h, self.other[env_ids])
            if hasattr(self, "feedback_clock"):
                self.transport_clock[env_ids] = torch.where(
                    j >= 0,
                    self.feedback_clock[j.clamp_min(0)],
                    self.transport_clock[env_ids],
                )
        if hasattr(self, "disabled"):
            self.disabled[env_ids] = False
            self.violated[env_ids] = False
            if self.label_probe or self.flip_probability:
                # Preserve both positions, time, object and goal. Only turn one
                # bit off. Never turn a one-handed request into "no hands".
                eligible = self.active[self.choice[env_ids]].all(-1)
                if self.label_probe:
                    lane = env_ids % 3  # both, left only, right only
                    flip = eligible & (lane != 0)
                    side = (lane == 1).long()
                else:
                    u = torch.rand(2, len(h), device=self.device)
                    flip = eligible & (u[0] < self.flip_probability)
                    side = (u[1] < 0.5).long()
                self.disabled[env_ids, side] = flip
        if getattr(self, "preview", False):
            # Drop the whole hint for a rollout; always retain the 21-D command.
            if self.paired:
                self.show_preview[env_ids] = not self.mask_preview
            else:
                self.show_preview[env_ids] = (
                    torch.rand(len(h), device=self.device) >= 0.15
                )
        self.streak[env_ids] = 0
        self.hit[env_ids] = False
        self.reached[env_ids] = False
        self.joint[env_ids] = False

    def phase(self):
        if self.transport and not self.paired:
            return self.env.episode_length_buf.flatten() - self.transport_clock
        if hasattr(self, "clock"):
            return self.env.episode_length_buf.flatten() - self.clock
        return self.command_manager.time_steps - self.event[self.host]

    def conflict(self):
        # Suppress A before the earliest A touch, even for long staggered reaches.
        lead = (self.event[self.host] - self.onset[self.host] + 10).clamp_min(25)
        u = ((self.phase().float() + lead + 30) / 30).clamp(0, 1)
        changed = self.host != self.choice
        if getattr(self, "flip_probability", 0):
            changed |= self.disabled.any(-1)
        return u.square() * (3 - 2 * u) * changed

    def compute(self):
        if self.native_only:
            return self.zero
        if self.legacy:
            from .observations import generated_contact_b

            return generated_contact_b.compute(self)
        return self.request_vector()

    def request_vector(self):
        # Only the local strategy hides B during the common approach.
        k = self.choice
        if self.strategy == "local":
            k = torch.where(self.conflict() > 0, k, self.host)
        requested = self.active[k]
        if hasattr(self, "disabled"):
            requested = requested & ~self.disabled
        center = self.center[k]
        if self.program or self.palm_pose:
            center = center * requested[..., None]
        x = torch.cat([requested[:, :, None].float(), center], -1)
        obs = torch.cat(
            [x.flatten(1), (-self.phase()[:, None] / 50.0).clamp(-1.0, 2.0)], -1
        )

        if self.palm_pose:
            obs = torch.cat([obs, (self.palm_targets[k] * requested[..., None]).flatten(1)], 1)
        if getattr(self, "arm_points", False):
            disp = self.arm_targets[k] - self.center[k, :, None]
            extra = disp * self.active[k, :, None, None]
            obs = torch.cat((obs, extra.flatten(1)), 1)
        if getattr(self, "preview", False):
            obs = torch.cat((obs, self.preview_condition(k)), dim=1)
        if getattr(self, "rich", False):
            obs = torch.cat([obs, self.detail[k].flatten(1)], 1)
        if getattr(self, "surface_mode", "off") == "command":
            # Label-only probes must preserve all continuous inputs.
            hint = self.facing[k] * self.active[k, :, None, None]
            obs = torch.cat((obs, hint.flatten(1)), 1)
        if self.program and self.command_dim == 33:
            obs = torch.cat(
                (obs, (self.sparse_hand[k] * requested[..., None]).flatten(1)), 1
            )
        if self.program and self.command_dim == 195:
            from .program import command

            obs = torch.cat((obs, command(self.program_detail[k], requested)), 1)
        return obs

    def preview_condition(self, k):
        # Smoothly reveal two future samples in the contact clock, then release
        # the clip after contact. No pose interpolation between demonstrations.
        t = self.phase().float()
        f = ((t[:, None] + 45 + self.lookahead) / 5).clamp(0, 9)
        j = f.long()
        traj = torch.lerp(
            self.body_paths[k[:, None], j],
            self.body_paths[k[:, None], (j + 1).clamp_max(9)],
            (f - j)[:, :, None, None],
        )
        u = torch.minimum((t + 60) / 15, (10 - t) / 10).clamp(0, 1)
        weight = u.square() * (3 - 2 * u) * self.show_preview
        return traj.flatten(1) * weight[:, None]

    def symmetry_transform(self):
        if getattr(self, "legacy", False):
            # Evaluation has no mirrored augmentation.
            return SymmetryTransform(torch.arange(245), torch.ones(245))
        indices = [4, 5, 6, 7, 0, 1, 2, 3, 8]
        signs = [1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0]
        if self.palm_pose:
            indices += list(range(18, 27)) + list(range(9, 18))
            signs += [1.0, -1.0, 1.0] * 6
        if self.arm_points:
            width = 3 if getattr(self, "wrist_only", False) else 6
            indices += list(range(9 + width, 9 + 2 * width)) + list(range(9, 9 + width))
            signs += [1.0, -1.0, 1.0] * (2 * width // 3)
        if getattr(self, "preview", False):
            for base in (21, 45):
                for joint in (0, 1, 5, 6, 7, 2, 3, 4):
                    indices.extend(range(base + 3 * joint, base + 3 * joint + 3))
                    signs.extend([1.0, -1.0, 1.0])
        if getattr(self, "rich", False):
            indices += list(range(45, 69)) + list(range(21, 45))
            signs += [1.0, -1.0, 1.0] * 16
        if getattr(self, "surface_mode", "off") == "command":
            start = len(indices)
            indices += list(range(start + 6, start + 12)) + list(
                range(start, start + 6)
            )
            signs += [1.0, -1.0, 1.0] * 4
        if self.program and self.command_dim == 33:
            indices += list(range(24, 33)) + list(range(15, 24))
            signs += [1.0, -1.0, 1.0] * 6
        if self.program and self.command_dim == 195:
            start = len(indices)
            indices += list(range(start + 90, start + 180)) + list(
                range(start, start + 90)
            )
            signs += ([1.0, -1.0, 1.0] * 8 + [1.0] * 6) * 6
        return SymmetryTransform(torch.tensor(indices), torch.tensor(signs))

    def score(self):
        if self.native_only:
            return self.zero[:, :1].clone()
        c = self.command_manager
        k = self.choice
        both = torch.stack([k, self.other], 1)
        active = self.active[both]
        if hasattr(self, "disabled"):
            active[:, 0] &= ~self.disabled
        rel = self.phase()
        raw = c.robot_body_pos_w[:, self.body] - c.obj_pos_w[:, None]
        pos = quat_rotate_inverse(
            c.obj_quat_w[:, None].expand(-1, 12, -1), raw
        ).reshape(-1, 2, 6, 3)
        gap = (pos[:, None] - self.center[both][:, :, :, None]).norm(dim=-1)
        force = torch.stack(
            [s.data.force_matrix_w[:, 0, 0].norm(dim=-1) for s in self.sensors], 1
        ).reshape(-1, 2, 6)
        touched = force > 1.0
        window = (rel >= -10) & (rel <= 20)
        forbidden = (touched.any(-1) & ~active[:, 0]).any(-1) & window
        if hasattr(self, "violated"):
            self.violated |= forbidden
        if self.palm_pose:
            # Compare the measured collision patch to the requested region.
            patch = torch.stack([s.data.contact_pos_w[:, 0, 0] for s in self.sensors], 1)
            patch = quat_rotate_inverse(c.obj_quat_w[:, None].expand(-1, 12, -1),
                                        patch - c.obj_pos_w[:, None]).reshape_as(pos)
            distance = (patch[:, None] - self.center[both][:, :, :, None]).norm(dim=-1)
        else:
            distance = gap
        match = ((distance <= 0.08) & touched[:, None]).any(-1)
        exact = (
            window[:, None]
            & (match | ~active).all(-1)
            & ~(touched.any(-1)[:, None] & ~active).any(-1)
        )
        self.streak = torch.where(exact, self.streak + 1, 0)
        new = (self.streak[:, 0] >= 3) & ~self.hit[:, 0]
        self.hit |= self.streak >= 3
        goal = (c.goal_target.object_pos_w - c.obj_pos_w).norm(dim=-1) <= 0.15
        goal &= (c.goal_target.object_quat_w * c.obj_quat_w).sum(
            -1
        ).abs() >= 0.98006657784
        self.reached |= goal
        self.joint |= self.hit[:, 0] & goal
        # Score against the physical hand geometry and filtered table force.
        enabled = active[:, 0]
        if self.program and not self.tracking_only:
            from .program import score

            return score(self, pos, touched, enabled, window, rel, goal)
        dist = gap[:, 0].amin(-1)
        approach = ((rel + 45) / 35.0).clamp(0, 1) * (rel <= 20)
        proximity = (torch.exp(-dist / 0.16) * enabled).sum(-1) / enabled.sum(-1)
        all_close = torch.exp(-(dist * enabled).amax(-1) / 0.08)
        touch_fraction = (match[:, 0] & enabled).sum(-1) / enabled.sum(-1)
        # Only requested targets affect reward. The other request is diagnostic.
        reward = (
            approach * (proximity + all_close)
            + window * (touch_fraction + 2 * exact[:, 0])
            + new * 6
        )
        if (
            getattr(self, "strategy", None) == "aligned"
            and not self.paired
            and not self.tracking_only
        ):
            # Only reward the two hand centroids. No interpolation between A/B poses.
            frame = ((rel + 45) / 5.0).clamp(0, 9)
            j = frame.long()
            target = torch.lerp(
                self.paths[k, j],
                self.paths[k, (j + 1).clamp_max(9)],
                (frame - j)[:, None, None],
            )
            error = (pos.mean(2) - target).norm(dim=-1)
            similarity = (torch.exp(-error / 0.12) * enabled).sum(-1) / enabled.sum(-1)
            weight = ((rel + 45) / 15.0).clamp(0, 1) * (-rel / 10.0).clamp(0, 1)
            reward += 0.8 * weight * (self.host != k) * similarity
        if getattr(self, "flip_probability", 0):
            # Punish touching the suppressed hand anywhere in the event window,
            # not just during the three consecutive hit ticks.
            reward -= 1.5 * forbidden * self.disabled.any(-1)
        if self.palm_pose and not self.paired:
            from hoi_geometry.palm import descriptor, shaping
            raw_base = c.robot_body_pos_w[:, self.palm_ids] - c.obj_pos_w[:, None]
            base = quat_rotate_inverse(c.obj_quat_w[:, None].expand(-1, 6, -1),
                                       raw_base).reshape(-1, 2, 3, 3)
            actual = descriptor(base, pos, self.center[k])
            reward += shaping(actual, self.palm_targets[k], enabled, rel, match[:, 0])
        if getattr(self, "arm_points", False) and not self.paired:
            raw_arm = c.robot_body_pos_w[:, self.arm_ids] - c.obj_pos_w[:, None]
            actual = quat_rotate_inverse(
                c.obj_quat_w[:, None].expand(-1, len(self.arm_ids), -1), raw_arm
            )
            err = (
                actual.reshape(-1, 2, len(self.arm_ids) // 2, 3) - self.arm_targets[k]
            ).norm(dim=-1)
            # Soft guidance near first contact. No elbow contact is required.
            sim = torch.exp(-err / 0.16).mean(-1)
            w = (1 - rel.abs() / 20.0).clamp_min(0)
            reward += 0.6 * w * (sim * enabled).sum(1) / enabled.sum(1)
        if getattr(self, "surface_mode", "off") != "off" and not self.paired:
            vectors = torch.stack(
                [s.data.force_matrix_w[:, 0, 0] for s in self.sensors], 1
            )
            reward += hand_surface.shaping(
                self.axes,
                c.robot_body_quat_w[:, self.body],
                c.obj_quat_w,
                self.facing[k],
                vectors,
                gap[:, 0],
                enabled,
                rel,
            )
        if getattr(self, "rich", False):
            self.ticks += 1
            valid, soft = fd.verify(
                pos, touched, self.center[k], self.detail[k], enabled
            )
            valid &= ~forbidden & window & exact[:, 0]
            self.dwell = torch.where(valid, self.dwell + 1, 0)
            first = (self.dwell >= 6) & ~self.strict
            self.strict |= first
            self.finished |= self.strict & goal
            err = (c.goal_target.object_pos_w - c.obj_pos_w).norm(dim=-1) + 0.6 * (
                1 - (c.goal_target.object_quat_w * c.obj_quat_w).sum(-1).abs()
            )
            delta = torch.where(self.last_err < 0, 0.0, self.last_err - err)
            self.last_err = err.detach().clone()
            # Cancel old repeated exact bonus; pay the event bonus only once.
            reward -= 2 * window.float() * exact[:, 0] + 6 * new.float()
            reward += (
                1.2 * approach * soft
                + 6 * first.float()
                + 2 * valid.float()
                - 2 * forbidden.float()
            )
            reward += self.strict * (delta.clamp(-0.05, 0.05) * 40 + goal.float())
        if getattr(self, "tracking_only", False):
            # Keep event metrics live while matching the motion-tracking objective.
            return torch.zeros_like(reward[:, None])
        return (reward + self.hit[:, 0] * goal)[:, None]

    def finish(self, ids):
        if hasattr(self, "pool_host"):
            return
        if self.native_only:
            c = self.command_manager
            target = c.goal_target
            p = c.obj_pos_w[ids]
            moved = (p - target.object_initial_pos_w[ids]).norm(dim=1) >= 0.20
            goal = ((p - target.object_pos_w[ids]).norm(dim=1) <= 0.15) & (
                (c.obj_quat_w[ids] * target.object_quat_w[ids]).sum(1).abs()
                >= np.cos(0.2)
            )
            single = self.active[self.host[ids]].sum(-1) == 1
            full = (
                self.env.episode_length_buf[ids].flatten()
                >= self.env.max_episode_length[ids].flatten()
            )
            self.counters[0] += (
                torch.stack([torch.ones_like(goal), goal, moved, single, full], dim=1)
                .float()
                .sum(0)
            )
            return
        c = self.command_manager
        h = self.host[ids]
        k = self.choice[ids]
        cross = h != k
        term = self.env.stats["termination"]
        safe = torch.ones_like(cross)
        for name in ("fall_over", "root_height_below"):
            if name in term.keys():
                safe &= ~term[name][ids].flatten().bool()
        hit, other = self.hit[ids].unbind(1)
        entered = self.phase()[ids] >= -10
        joint = self.joint[ids] & safe
        switch = (
            (self.active[k] & ~self.disabled[ids]) != self.active[self.other[ids]]
        ).any(1)
        vals = torch.stack(
            [
                torch.ones_like(hit),
                entered,
                hit,
                self.reached[ids],
                joint,
                ~safe,
                other,
                hit & ~other,
                other & ~hit,
                joint & ~other,
                switch,
                cross
                if self.strategy == "aligned" and not self.paired
                else torch.zeros_like(hit),
                self.violated[ids],
                *(
                    [
                        self.strict[ids] & ~self.violated[ids],
                        self.finished[ids] & safe & ~self.violated[ids],
                    ]
                    if self.rich
                    else []
                ),
            ],
            1,
        ).float()
        if self.program:
            vals = torch.cat(
                [vals, self.acquired[ids, None], (self.finished[ids] & safe)[:, None]],
                1,
            )
        if self.effects_curriculum:
            extra = torch.stack(
                [
                    self.acquired[ids] & ~self.switched[ids] & self.joint[ids] & safe,
                    self.early[ids],
                    self.switched[ids],
                    self.partial_success[ids] & safe,
                    self.free_goal[ids],
                ],
                1,
            )
            vals = torch.cat([vals, extra.float()], 1)
        bucket = torch.where(self.disabled[ids].any(-1), 2, cross.long())
        self.counters.index_add_(0, bucket, vals)
        if self.paired:
            keys = torch.stack(
                [ids, h, k, self.other[ids], c.local_ids[ids], c.time_steps[ids]], 1
            )
            for row, v in zip(keys.tolist(), vals[:, 1:].tolist()):
                self.records.setdefault(
                    row[0],
                    dict(
                        lane=row[0],
                        host=row[1],
                        request=row[2] % self.total,
                        quarter_turns=row[2] // self.total,
                        alternative=row[3] % self.total,
                        alternative_turns=row[3] // self.total,
                        target_frame=row[4],
                        held=bool(self.held[row[1]]),
                        steps=row[5],
                        **dict(zip(self.labels, v)),
                    ),
                )


class imitation_weight(ObservationV2):
    """Training-only loss weight. Excluded from all actor/critic encoder inputs."""

    def compute(self):
        return (1 - self.command_manager.hand_request.conflict())[:, None]

    def symmetry_transform(self):
        return SymmetryTransform(torch.arange(1), torch.ones(1))


class hand_execution(RewardV2):
    def _compute(self):
        return self.command_manager.hand_request.score()
