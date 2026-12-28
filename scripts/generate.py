"""Proposal generation and deployable selection. Does not require a motion dataset.

Deployment needs the object mesh, robot MJCF, link order, conditioned flow(s) and
an outcome head for the frozen actor. It never consumes physics labels.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from deploy import infrastructure, prepare, propose, task
from effect_flow import sample, object_features
from outcomes import EVENTS, infer, read
from propose import decode

INPUTS = (
    "joint_pos",
    "joint_vel",
    "root_pos_w",
    "root_quat_w",
    "root_lin_vel_w",
    "root_ang_vel_w",
    "object_pos_w",
    "object_quat_w",
    "object_lin_vel_w",
    "object_ang_vel_w",
    "goal_pos_w",
    "goal_quat_w",
)
TRANSFER = (
    "center",
    "active",
    "arm",
    "path",
    "detail",
    "effect",
    "clip",
    "quality",
    "miss",
    "penetration",
)


def load(file):
    from artifact_paths import artifact_path

    data = torch.load(file, map_location="cpu", weights_only=True)
    if isinstance(data, dict) and isinstance(data.get("actor"), str):
        data["actor"] = str(artifact_path(data["actor"]))
    return data


def state(x, nominal=1.26648605):
    z = {key: np.asarray(x[key], dtype=np.float32) for key in INPUTS}
    n = len(z["joint_pos"])
    for key, v in z.items():
        dim = 53 if key.startswith("joint_") else (4 if "quat" in key else 3)
        assert v.shape == (n, dim) and np.isfinite(v).all(), key
        if "quat" in key:
            np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, atol=0.0001)
    mass = np.broadcast_to(x.get("mass_kg", nominal), (n,)).astype("f") / nominal
    assert ((mass >= 0.5) & (mass <= 2.0)).all(), (
        "Mass outside documented experiment envelope"
    )
    clock = np.broadcast_to(x.get("clock", 165), (n,)).astype(np.int64)
    assert ((clock >= 45) & (clock <= 330)).all()
    return z, mass, clock


def repeat(x, k):
    return np.repeat(x, k, axis=0)


def attach(proposals, c, mass, clock, k):
    proposals.update(
        task=repeat(c, k), mass_ratio=repeat(mass, k), clock=repeat(clock, k)
    )
    return proposals


def physical_set(
    c,
    mass,
    clock,
    ck,
    k,
    seed,
    names,
    repair=0,
    noise_group=None,
    *,
    object_name="smalltable",
    object_geom=None,
    intent=None,
):
    """Pure learned sampler. No exemplar-neighbour search in this branch."""
    # This decoder and the calibrated outcome head only know the smalltable collider.
    if np.any(np.asarray(object_name).astype(str) != "smalltable"):
        raise ValueError(
            "Only smalltable is calibrated for execution. Use --samples-only for other meshes."
        )
    if object_geom is not None:
        known = object_features({"task": c})
        if not np.allclose(
            object_features(dict(task=c, object_geom=object_geom)), known
        ):
            raise ValueError(
                "Geometry differs from the smalltable collider. Use --samples-only."
            )
    x, post = sample(
        c,
        mass,
        clock,
        ck,
        k,
        seed,
        noise_group=noise_group,
        object_name=object_name,
        object_geom=object_geom,
        intent=intent,
        full_response=True,
    )
    fk, bounds = infrastructure(names, "cpu")
    x = prepare(torch.from_numpy(x), fk)
    if repair:
        from genrl.contact.geometry import correct_pose

        geom = decode(fk, x, bounds)
        n = geom["center"]
        # Limit optimization to kinematic alignment. The changing object after
        # touch stays an output, never an observed future reference.
        new = correct_pose(x[:, :10], n, geom["active"], fk, bounds, iterations=repair)
        x[:, :10] = new
    r = decode(fk, x, bounds)
    p = {key: v.detach().numpy() for key, v in r.items()}
    p.update(clip=x.detach().numpy(), predicted_response=post[:, :8])
    if post.shape[1] == 20:
        p["forecast"] = post
    assert np.isfinite(p["clip"]).all()
    return attach(p, c, mass, clock, k)


def pretrained(c, mass, clock, d, k, seed, names):
    v = propose(c, load(d / "flow.pt"), names, k, seed, support=load(d / "support.pt"))
    p = {key: v[key] for key in TRANSFER}
    return attach(p, c, mass, clock, k)


def posterior(p, head, n, temperature=0.28):
    """KL-regularized categorical policy over live generator samples."""
    f = infer(p, head)
    # Suppress unsupported poses smoothly and explicitly report the validity mask.
    penalty = (
        np.maximum(0, p["miss"] - 0.025) / 0.04
        + np.maximum(0, p["penetration"] - 0.018) / 0.025
    )
    utility = f["utility"] - 0.20 * f["uncertainty"] - 0.6 * penalty
    ok = (p["miss"] <= 0.060) & (p["penetration"] <= 0.035)
    supported = ok.reshape(n, -1).any(1)
    logits = utility.reshape(n, -1) / temperature
    logits = np.where(ok.reshape(n, -1) | ~supported[:, None], logits, -1e5)
    w = np.exp(logits - logits.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    f.update(prob=w, valid=ok, abstain=~supported)
    return f


def choose(p, f, n, draw_seed=None):
    w = f["prob"]
    ix = w.argmax(1)
    if draw_seed is not None:
        idx = np.random.default_rng(draw_seed).uniform(size=len(w))
        ix = (idx[:, None] > w.cumsum(1)).sum(1).clip(max=w.shape[1] - 1)
    sel = np.arange(n) * w.shape[1] + ix
    return {key: p[key][sel] for key in TRANSFER} | {
        "proposal": ix,
        "choice_probs": w,
        "events": f["events"][sel],
        "effects": f["effects"][sel],
        "abstain": f["abstain"],
        "uncertainty": f["uncertainty"][sel],
    }


def binding(z, clock, mass, head):
    """The simulator reserves a valid metadata slot, fully overwritten on reset."""
    n = len(clock)
    return dict(
        host=np.zeros(n, dtype="i8"),
        lane=np.zeros(n, dtype="i8"),
        policy=np.asarray(head["actor"]),
        goal=z["goal_pos_w"],
        quat=z["goal_quat_w"],
        clock=clock,
        mass_ratio=mass,
        **{"reset_" + k: v for k, v in z.items() if not k.startswith("goal_")},
    )


def deploy(
    x, head, flow, k=8, seed=370, links="configs/links.npz", repair=0, noise_group=None
):
    if head["profile"] != flow["profile"] or head["actor"] != flow["actor"]:
        raise ValueError(
            "Calibrate the response flow and selector for the same executor and physics"
        )
    z, mass, clock = state(x)
    c = task(z)
    p = physical_set(
        c,
        mass,
        clock,
        flow,
        k,
        seed,
        np.load(links),
        repair,
        noise_group=noise_group,
        object_name=x.get("object_name", "smalltable"),
        object_geom=x.get("object_geom"),
        intent=x.get("intent"),
    )
    f = posterior(p, head, len(c))
    out = choose(p, f, len(c))
    out.update(
        binding(z, clock, mass, head),
        event_names=np.asarray(head.get("events", EVENTS)),
        task=c,
        predicted_response=p["predicted_response"][
            np.arange(len(c)) * k + out["proposal"]
        ],
    )
    selected = np.arange(len(c)) * k + out["proposal"]
    if "forecast" in p:
        out["forecast"] = p["forecast"][selected]
    if "success_prob" in f:
        out["success_prob"] = f["success_prob"][selected]
        out["success_labels"] = np.asarray(head["rerank"]["labels"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "input",
        type=Path,
        help="Environment-local state, goal, optional mass_kg and clock (50Hz)",
    )
    ap.add_argument("directory", type=Path, help="response_flow.pt and effects.pt")
    ap.add_argument("output", type=Path)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=370)
    ap.add_argument("--repair", type=int, default=0)
    ap.add_argument(
        "--samples-only",
        action="store_true",
        help="Save raw flow knots and predicted effects, without the smalltable-specific decoder or selector.",
    )
    args = ap.parse_args()
    torch.set_num_threads(3)
    inputs = read(args.input)
    flow = load(args.directory / "response_flow.pt")
    if args.samples_only:
        if args.repair:
            ap.error("Repair needs a calibrated collider")
        z, mass, clock = state(inputs)
        c = task(z)
        clips, effects = sample(
            c,
            mass,
            clock,
            flow,
            args.k,
            args.seed,
            object_name=inputs.get("object_name", "smalltable"),
            object_geom=inputs.get("object_geom"),
            intent=inputs.get("intent"),
            fixed_clip=inputs.get("fixed_clip"),
            full_response=True,
        )
        args.output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.output / "samples.npz",
            clip=clips,
            predicted_response=effects[:, :8],
            **({"forecast": effects} if effects.shape[1] == 20 else {}),
            row=repeat(np.arange(len(c)), args.k),
            seed=args.seed,
            k=args.k,
            **(
                {"object_geom": object_features(dict(inputs, task=c))}
                if flow.get("geom_dim")
                else {}
            ),
        )
        return
    if "fixed_clip" in inputs:
        raise ValueError("Use --samples-only to forecast a fixed clip")
    model = load(args.directory / "effects.pt")
    out = deploy(
        inputs,
        model,
        flow,
        args.k,
        args.seed,
        repair=args.repair,
    )
    execution = args.directory / "execution.pt"
    if execution.is_file():
        from intent_execution import predict
        from feedback_cycle import digest

        readout = load(execution)
        if (
            Path(model["actor"]).is_file()
            and digest(Path(model["actor"])) != readout["actor_sha"]
        ):
            raise ValueError("Execution model calibrated for another actor")
        out["expected_effect"] = predict(out, readout)
    support = args.directory / "support_estimate.pt"
    if support.is_file():
        from support_estimate import annotate, digest

        calibration = load(support)
        if digest(args.directory / "effects.pt") != calibration["selector"]:
            raise ValueError("Re-fit support estimates on this selector")
        annotate(out, calibration)
    from payload import forecast_loads

    out.update(forecast_loads(out, model))
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / "pool.npz", **out)
    print(
        "Candidates unsupported (requires replanning):",
        int(out["abstain"].sum()),
        "/",
        len(out["host"]),
    )
    if out["abstain"].any():
        raise SystemExit(3)


if __name__ == "__main__":
    main()
