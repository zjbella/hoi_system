"""Coherent mass and inertia settings for the dynamic Isaac table."""

import torch


def configure(view, profile):
    mass, inertia = view.get_masses().clone(), view.get_inertias().clone()
    n = len(mass)
    old = mass.clone()
    indices = torch.arange(n)
    if profile in ("legacy", "consistent"):
        mass.fill_(0.2)
        view.set_masses(mass, indices)
        if profile == "consistent":
            inertia *= (mass / old).reshape(n, *([1] * (inertia.ndim - 1)))
            view.set_inertias(inertia, indices)
    elif profile != "weave":
        raise ValueError(f"Unknown object physics {profile}")
    torch.testing.assert_close(view.get_masses(), mass)
    torch.testing.assert_close(view.get_inertias(), inertia)
    mat = inertia.reshape(n, 3, 3)
    principal = torch.linalg.eigvalsh(mat[0])
    print(
        "Rigid table profile",
        profile,
        "spawn mass",
        float(old.flatten()[0]),
        "kg",
        float(mass.flatten()[0]),
        "principal inertias",
        principal.tolist(),
        "inertia trace / kg",
        float(principal.sum() / mass.flatten()[0]),
        flush=True,
    )
    if profile != "legacy":
        # For this specific table the CAD volume is 0.00606 m^3. Allow for
        # the convex collision approximation. Refuse inconsistent asset files.
        if profile == "weave" and not (0.90 < float(mass.flatten()[0]) < 1.65):
            raise ValueError("Unexpected mass for density-200 smalltable")
        if not (0.055 < float(principal.sum() / mass.flatten()[0]) < 0.115):
            raise ValueError("Inconsistent inertia for smalltable")
        if not (principal[0] > 0 and principal[2] < principal[:2].sum()):
            raise ValueError("Invalid rigid-body principal moments")
