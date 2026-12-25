import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/hoi1"))
import torch
from compact import compact
from effects import (
    clearance,
    extract_responses,
    inverse,
    logmap,
    multiply,
    physical_metrics,
    rotate,
    streak,
)


def check():
    q = torch.tensor([[0.5, 0.5, 0.5, 0.5]])
    torch.testing.assert_close(multiply(q, inverse(q)), torch.tensor([[1.0, 0, 0, 0]]))
    v = torch.randn(1, 3)
    torch.testing.assert_close(rotate(inverse(q), rotate(q, v)), v)
    torch.testing.assert_close(logmap(q), logmap(-q))
    mask = torch.tensor([[1], [1], [1], [0], [1], [1], [1], [1]]).bool()
    assert streak(mask, 3).squeeze(1).tolist() == [0, 0, 1, 0, 0, 0, 1, 1]
    assert not streak(mask, 12).any()
    # Wrist direction, opposition and approach all transform as vectors under reflection.
    r = torch.randn(15, 2, 3, 33)
    mirrored = r.flip(1).clone()
    mirrored[..., :24].unflatten(-1, (8, 3))[..., 1].neg_()
    t = torch.tensor([1.0, -1.0, 1.0]).repeat(3)
    torch.testing.assert_close(
        compact(mirrored.flatten(2)), compact(r.flatten(2)).flip(1) * t
    )
    # Sustained 75% lift, ballistic launch, one corner tilt, slide, no measured contact,
    # late fall, truncated contact. Inputs are time-major, poses wxyz.
    vertices = torch.cartesian_prod(
        torch.tensor([-0.18, 0.18]),
        torch.tensor([-0.18, 0.18]),
        torch.tensor([-0.35, 0.0]),
    )
    n, T = 7, 80
    start = torch.tensor([[0.0, 0, 0.35, 1.0, 0, 0, 0]]).repeat(n, 1)
    goal = start.clone()
    goal[:, 2] += 0.4
    goal[3] = start[3]
    goal[3, 0] += 0.4
    poses = start[None].repeat(T, 1, 1)
    poses[15:, [0, 4, 5, 6], 2] += 0.3
    poses[15:20, 1, 2] += 0.5
    poses[15:, 3, 0] += 0.35
    poses[15:, 2, 3:7] = torch.tensor([2**-0.5, 0, 2**-0.5, 0])
    poses[15:, 2, 2] = 0.18
    torch.testing.assert_close(clearance(poses[-1, 2:3], vertices), torch.tensor([0.0]))
    both = torch.ones((T, n), dtype=torch.bool)
    both[:, 4] = False
    event = torch.zeros_like(both)
    event[9] = True
    event[:, 4] = False
    live = torch.ones_like(both)
    live[20:, 6] = False
    fall = torch.zeros(n, dtype=torch.bool)
    fall[5] = True
    data = physical_metrics(
        start,
        goal,
        torch.cat((poses, torch.zeros(T, n, 3)), -1),
        live,
        event,
        event,
        both,
        fall,
        torch.arange(T)[:, None] - 10,
        torch.ones(n),
        vertices,
    )
    assert data["retained_lift"].tolist() == [1, 0, 0, 0, 0, 0, 0]
    assert data["lost_lift"].tolist() == [0, 0, 0, 0, 0, 1, 0]
    # Same height with 180 degree yaw: wrong labelled object orientation,
    # no drop and no tip. Losing two contact samples is tolerable, three is not.
    spun = poses.clone()
    spun[40:, 0, 3:] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    for nmiss in (0, 2, 3):
        intermittent = both.clone()
        if nmiss:
            intermittent[-nmiss:, 0] = False
        v2 = physical_metrics(
            start,
            goal,
            torch.cat((spun, torch.zeros(T, n, 3)), -1),
            live,
            event,
            event,
            intermittent,
            fall,
            torch.arange(T)[:, None] - 10,
            torch.ones(n),
            vertices,
        )
        assert v2["end_supported"][0] == (nmiss <= 2)
        assert v2["supported_lift"][0] and v2["end_high"][0]
        assert v2["yaw_miss"][0] and v2["lost_lift_v1"][0]
        assert not v2["lost_lift"][0] and not v2["retained_lift"][0]
        assert not v2["tipped"][0] and v2["tipped"][2]
        assert not v2["end_supported"][5]
    dropped = poses.clone()
    dropped[55:, 0] = start[0]
    later = physical_metrics(
        start,
        goal,
        torch.cat((dropped, torch.zeros(T, n, 3)), -1),
        live,
        event,
        event,
        both,
        fall,
        torch.arange(T)[:, None] - 10,
        torch.ones(n),
        vertices,
    )
    assert (
        later["lost_lift"][0] and later["partial"][0] and not later["retained_lift"][0]
    )
    assert data["partial"].tolist() == [1, 0, 0, 1, 0, 0, 0]
    assert data["slide"].tolist() == [0, 0, 0, 1, 0, 0, 0]
    assert data["valid_50"].tolist() == [1, 1, 1, 1, 0, 1, 0]
    assert data["held_lift"][0] > 0.29 and data["held_lift"][1] < 0.01
    assert data["effect_15"][4].abs().sum() == 0
    # Coordinate-frame invariance under rotations about gravity.
    y = torch.tensor([2**-0.5, 0, 0, 2**-0.5])

    def turn(pose):
        r = y.expand_as(pose[..., 3:])
        return torch.cat([rotate(r, pose[..., :3]), multiply(r, pose[..., 3:])], -1)

    alt = physical_metrics(
        turn(start),
        turn(goal),
        torch.cat((turn(poses), torch.zeros(T, n, 3)), -1),
        live,
        event,
        event,
        both,
        fall,
        torch.arange(T)[:, None] - 10,
        torch.ones(n),
        vertices,
    )
    for k in ["partial", "carry", "effect_15", "held_lift", "clearance_goal"]:
        torch.testing.assert_close(data[k], alt[k], atol=1e-6, rtol=1e-4)
    # The recorded middle knot is the same third confirmed touch used by the
    # physical-effect targets, even when a different grip started earlier.
    seq = torch.zeros(90, 3, 67)
    seq[..., 3] = 1
    seq[..., 63] = 1
    seq[..., 60] = torch.arange(90)[:, None] * 0.01
    seen = torch.ones(90, 3, dtype=torch.bool)
    seen[70:, 1] = False
    match = torch.zeros_like(seen)
    match[56:60, :2] = True
    clips = extract_responses(list(seq.unbind(0)), seen, match)
    assert clips["motion_valid"].tolist() == [True, False, False]
    assert clips["event_tick"].tolist() == [57, 57, -1]
    torch.testing.assert_close(
        clips["motion"][0, [0, 9, 12], 60], torch.tensor([0.11, 0.56, 0.71])
    )
    print(
        "PASS compact symmetry, quaternion, causality, partial progress, load, drop, tip, fall, censoring, yaw"
    )


if __name__ == "__main__":
    check()
