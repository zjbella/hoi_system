"""Portable deterministic Student2/3 inference. Only PyTorch is needed to run it.

Inference consumes present proprioception with its normal history, current
object features, long-term object goal, a hand request and recurrent state.
No demonstration, teacher, critic, simulator or motion loader is serialized.
"""

import argparse
import json
from pathlib import Path

import torch
from torch import nn


def layers(state, prefix):
    parts = []
    i = 0
    while prefix + str(i) + ".weight" in state:
        key = prefix + str(i) + "."
        dim, size = state[key + "weight"].shape
        parts.extend([nn.Linear(size, dim), nn.LayerNorm(dim), nn.Mish()])
        i += 3
    assert i
    model = nn.Sequential(*parts)
    model.load_state_dict(
        {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
    )
    return model


def linear(state, prefix):
    size, inputs = state[prefix + "weight"].shape
    f = nn.Linear(inputs, size)
    f.load_state_dict(
        {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
    )
    return f


def qpose(root: torch.Tensor, o: torch.Tensor):
    t = o[:, :3] - root[:, :3]
    w = root[:, 3:4]
    v = -root[:, 4:]
    x = 2.0 * torch.linalg.cross(v, t)
    p = t + w * x + torch.linalg.cross(v, x)
    # Same floating-point operation order as active_adaptation.utils.math.quat_mul.
    # Even small differences can be amplified by normalizing low-variance inputs.
    w1 = w.flatten()
    x1, y1, z1 = v.unbind(-1)
    w2, x2, y2, z2 = o[:, 3:].unbind(-1)
    ww = (z1 + x1) * (x2 + y2)
    yy = (w1 - y1) * (w2 + z2)
    zz = (w1 + y1) * (w2 - z2)
    xx = ww + yy + zz
    qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))
    s = qq - ww + (z1 - y1) * (y2 - z2)
    X = qq - xx + (x1 + w1) * (x2 + w2)
    Y = qq - yy + (w1 - x1) * (y2 + z2)
    Z = qq - zz + (z1 + y1) * (w2 - x2)
    # Scalar first. Policy uses a row-major 3x2 matrix, while the generator
    # separately stores the two rotation columns.
    scale = 2.0 / torch.stack((s, X, Y, Z), -1).square().sum(-1).clamp_min(1.0e-9)
    r = torch.stack(
        (
            1 - scale * (Y * Y + Z * Z),
            scale * (X * Y - s * Z),
            scale * (X * Y + s * Z),
            1 - scale * (X * X + Z * Z),
            scale * (X * Z - s * Y),
            scale * (Y * Z + s * X),
        ),
        1,
    )
    return torch.cat((p, r), 1)


class Controller(nn.Module):
    def __init__(self, s):
        super().__init__()
        keys = s["in_keys"]
        stats = s["preproc"]

        def stat(name):
            return torch.cat(
                [
                    stats["module." + str(keys.index(k)) + ".module." + name]
                    for k in ("policy", "extero", "longterm", "mode")
                ]
            )

        mu = stat("sum")
        std = (stat("ssq") - mu.square()).clamp_min(1.0e-5).sqrt()
        self.register_buffer("mean", mu)
        self.register_buffer("std", std)
        self.mode_dim = len(mu) - 812
        if self.mode_dim not in (33, 195):
            raise ValueError("Use a V2 checkpoint with width 33 or 195")
        recurrent = s["encoder_student_ema"]
        self.encoder = layers(recurrent, "module.1.module.mlp.")
        self.gru = nn.GRUCell(128, 128)
        self.norm = nn.LayerNorm(128)
        for suffix, m in [("gru", self.gru), ("ln", self.norm)]:
            p = "module.1.module.gru." + suffix + "."
            m.load_state_dict(
                {k[len(p) :]: v for k, v in recurrent.items() if k.startswith(p)}
            )
        self.latent = linear(recurrent, "module.1.module.out.")
        self.shared = layers(s["encoder_shared"], "module.1.module.layers.")
        self.condition = layers(s["encoder_condition"], "module.2.module.layers.")
        self.actor = layers(s["actor"], "module.0.module.0.module.layers.")
        self.action = linear(s["actor"], "module.0.module.1.module.actor_mean.")
        assert self.action.out_features == 41

    @torch.jit.export
    def object_goal(
        self, root: torch.Tensor, start: torch.Tensor, target: torch.Tensor
    ):
        g = qpose(root, target)
        initial = qpose(root, start)
        return torch.cat(
            (g, torch.zeros_like(g), initial, g.new_zeros((g.size(0), 54))), 1
        )

    @torch.jit.export
    def hand_command(
        self,
        active: torch.Tensor,
        centers: torch.Tensor,
        detail: torch.Tensor,
        ticks_left: torch.Tensor,
    ):
        d = detail.reshape(-1, 2, 3, 33)
        wrist = d[:, :, -1, :3]
        f = d[:, :, -1, 6:24].reshape(-1, 2, 6, 3)
        forward = nn.functional.normalize(f.mean(-2) - wrist, dim=-1, eps=1.0e-5)
        opposition = f[:, :, :2].mean(-2) - f[:, :, 2:].mean(-2)
        approach = wrist - d[:, :, -2, :3]
        mask = active.unsqueeze(-1).float()
        contacts = torch.cat((mask, centers * mask), 2).flatten(1)
        clock = (ticks_left.reshape(-1, 1).float() / 50.0).clamp(-1.0, 2.0)
        offsets = ((wrist - centers) * mask).flatten(1)
        detail_cmd = (torch.cat((forward, opposition, approach), -1) * mask).flatten(1)
        if self.mode_dim == 195:
            all_f = d[..., 6:24].reshape(-1, 2, 3, 6, 3)
            relative = (all_f - d[..., :3].unsqueeze(-2)).flatten(-2)
            soft = torch.exp(
                -torch.linalg.vector_norm(all_f - centers[:, :, None, None], dim=-1)
                / 0.055
            )
            detail_cmd = (
                torch.cat((d[..., :6], relative, soft), -1) * mask.unsqueeze(-1)
            ).flatten(1)
        return torch.cat((contacts, clock, offsets, detail_cmd), 1)

    def forward(
        self,
        policy: torch.Tensor,
        extero: torch.Tensor,
        longterm: torch.Tensor,
        mode: torch.Tensor,
        hidden: torch.Tensor,
        reset: torch.Tensor,
    ):
        v = (torch.cat((policy, extero, longterm, mode), 1) - self.mean) / self.std
        x = self.encoder(v)
        h = self.gru(x, hidden * (1.0 - reset.float().reshape(-1, 1)))
        predicted = self.latent(x + self.norm(h))
        a = torch.cat(
            (self.shared(v[:, :731]), predicted, self.condition(v[:, 731:])), 1
        )
        return self.action(self.actor(a)), h


def controller(file):
    data = torch.load(file, weights_only=False, map_location="cpu")
    return Controller(data["policy"]).requires_grad_(False).eval()


class Audit:
    """Compare deployment inputs, recurrent state and actions against live rollouts."""

    def __init__(self, file, device):
        self.model = torch.jit.script(controller(file).to(device))
        self.steps = 0
        self.diff = []

    def check(self, td, c, r, actor):
        # Isolate graph parity from tensor-core rounding. The simulator takes
        # its action *after* this function restores the normal matmul mode.
        old = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("highest")
            self._check(td, c, r, actor)
        finally:
            torch.set_float32_matmul_precision(old)

    def _check(self, td, c, r, actor):
        g = c.goal_target
        root = torch.cat((c.robot_anchor_pos_w, c.robot_anchor_quat_w), 1)
        start = torch.cat((g.object_initial_pos_w, g.object_initial_quat_w), 1)
        goal = torch.cat((g.object_pos_w, g.object_quat_w), 1)
        longterm = self.model.object_goal(root, start, goal)
        k = r.choice
        mode = self.model.hand_command(
            r.active[k], r.center[k], r.program_detail[k], -r.phase()
        )
        # TorchRL seeds a reset row with the zero observation. Only compare live
        # requests after the first simulator step. The deployment actor still
        # consumes the simulator's all-zero input for that one initial tick.
        init = td["is_init"].reshape(-1, 1)
        mode = torch.where(init, td["mode"], mode)
        longterm = torch.where(init, td["longterm"], longterm)
        a, h = self.model(
            td["policy"], td["extero"], longterm, mode, td["adapt_hx"], td["is_init"]
        )
        ref = actor(td.clone())
        raw_a, raw_h = self.model(
            td["policy"],
            td["extero"],
            td["longterm"],
            td["mode"],
            td["adapt_hx"],
            td["is_init"],
        )
        differences = torch.stack(
            [
                (x - y).abs().max()
                for x, y in [
                    (mode, td["mode"]),
                    (longterm, td["longterm"]),
                    (a, ref["action"]),
                    (h, ref["next", "adapt_hx"]),
                    (raw_a, ref["action"]),
                    (raw_h, ref["next", "adapt_hx"]),
                ]
            ]
        )
        if self.steps in (0, 1):
            print(
                "Portable mode/goal/action/hidden validation",
                differences.cpu().tolist(),
                flush=True,
            )
            torch.testing.assert_close(mode, td["mode"], rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(longterm, td["longterm"], rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(raw_a, ref["action"], rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(
                raw_h, ref["next", "adapt_hx"], rtol=1e-5, atol=1e-5
            )
        self.steps += 1
        self.diff.append(differences)

    def finish(self, output):
        mx = torch.stack(self.diff).amax(0)
        metrics = dict(
            zip(
                (
                    "mode",
                    "goal",
                    "action",
                    "hidden",
                    "action_same_input",
                    "hidden_same_input",
                ),
                mx.tolist(),
            )
        )
        print("Maximum absolute error on", self.steps, "steps", metrics, flush=True)
        # A 5e-7 change in the rotation entries from the quaternion kernels
        # can give 1.6e-4 after division by the observation std floor 0.00316.
        # Test exact-input parity separately, including the recurrent state.
        assert (mx < mx.new_tensor([1e-5, 1e-5, 1e-3, 1e-3, 1e-5, 1e-5])).all()
        output.write_text(
            json.dumps({"steps": self.steps, "max_abs": metrics}, indent=2)
        )


def export(file, d):
    m = controller(file)
    d.mkdir(parents=True, exist_ok=True)
    compiled = torch.jit.script(m)
    compiled.save(str(d / "actor.pt"))
    loaded = torch.jit.load(str(d / "actor.pt"))
    for n in (1, 5):
        inputs = [torch.randn(n, k) for k in (545, 186, 81, m.mode_dim, 128, 1)]
        inputs[-1] = inputs[-1] > 0
        torch.testing.assert_close(loaded(*inputs), m(*inputs))
    spec = {
        "inputs": {
            "policy": 545,
            "extero": 186,
            "longterm": 81,
            "mode": m.mode_dim,
            "hidden": 128,
            "reset": 1,
        },
        "outputs": {"action": 41, "next_hidden": 128},
        "reset_semantics": "Use zero observation and hidden tensors with reset=True at the first simulator tick. Then use the measured state and next_hidden.",
        "goal_pose": "[x,y,z,w,qx,qy,qz]",
        "policy_hz": 50,
        "actions": "Normalized joint-position commands. Apply the Isaac JointPosition map before any actuators.",
        "controller": str(file.resolve()),
    }
    (d / "contract.json").write_text(json.dumps(spec, indent=2))
    print("Exported controller", d / "actor.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("directory", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(2)
    export(args.checkpoint, args.directory)
