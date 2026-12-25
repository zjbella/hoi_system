"""Create the external input once. No request or reference indices are included in the file."""

import numpy as np

p = np.load("outputs/support01/pool.npz")
ix = (p["split"] == 2) & (p["lane"] == 0)
z = np.load("data/smalltable_42clip_var5.npz")
i = np.r_[0, np.cumsum(z["motion_lengths"])[:-1]][p["host"][ix]]
state = {
    k: z[k][i]
    for k in (
        "joint_pos",
        "joint_vel",
        "object_pos_w",
        "object_quat_w",
        "object_lin_vel_w",
        "object_ang_vel_w",
    )
}
state.update(
    root_pos_w=z["body_pos_w"][i, 0],
    root_quat_w=z["body_quat_w"][i, 0],
    root_lin_vel_w=np.zeros((len(i), 3)),
    root_ang_vel_w=np.zeros((len(i), 3)),
    goal_pos_w=p["goal"][ix].copy(),
    goal_quat_w=p["quat"][ix],
)
angle = np.random.default_rng(123).uniform(-np.pi, np.pi, len(i))
state["goal_pos_w"][:, :2] += 0.08 * np.stack([np.cos(angle), np.sin(angle)], 1)
np.savez("outputs/shifted.npz", **state)
