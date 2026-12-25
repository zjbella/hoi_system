"""Runtime bridge from selected generator requests to the exported G1 actor.

No simulator, demonstration index or teacher dependency. The caller supplies
present robot signals and the history tensors defined by the sensor contract.
All poses are expressed in one common world frame, wxyz quaternions.
"""

import json
from pathlib import Path

import torch


class LiveController:
    def __init__(self, directory, pool, device, origins=None):
        path = Path(directory)
        contract = json.loads((path / "contract.json").read_text())
        if not Path(contract["controller"]).samefile(str(pool["policy"])):
            raise ValueError(
                "Exported policy does not match the measured proposal model."
            )
        if "abstain" in pool and pool["abstain"].any():
            raise ValueError("Unsupported geometry. Do not execute fallback poses.")
        self.model = torch.jit.load(str(path / "actor.pt"), map_location=device).eval()

        def fetch(key):
            return torch.as_tensor(pool[key], device=device)

        self.clock = fetch("clock").long()
        self.active = fetch("active").bool()
        self.center = fetch("center").float()
        self.detail = fetch("detail").float()
        self.start = torch.cat(
            (fetch("reset_object_pos_w"), fetch("reset_object_quat_w")), 1
        ).float()
        self.goal = torch.cat((fetch("goal"), fetch("quat")), 1).float()
        if origins is not None:
            self.start[:, :3] += origins
            self.goal[:, :3] += origins
        if not self.active.all():
            raise ValueError("This release supports only bimanual requests")

    @torch.inference_mode()
    def commands(self, root, ticks, reset):
        init = reset.bool().reshape(-1, 1)
        goal = self.model.object_goal(root, self.start, self.goal)
        mode = self.model.hand_command(
            self.active, self.center, self.detail, self.clock - ticks.reshape(-1)
        )
        return goal.masked_fill(init, 0.0), mode.masked_fill(init, 0.0)

    @torch.inference_mode()
    def __call__(self, policy, extero, root, ticks, hidden, reset):
        goal, mode = self.commands(root, ticks, reset)
        return self.model(policy, extero, goal, mode, hidden, reset)
