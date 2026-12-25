"""Open the direct goal/request branch without a discontinuous policy change.

Student1's GRU already sees goal + request. The separate condition MLP saw only
zero before the switch. Use the learnable affine gain on its existing LayerNorm
as a zero gate. Its previous constant output becomes the new bias, so the
actor/critic start with the same inputs and gradients can open the gate.
Only for the first Student1 -> Student2 handoff. Not for an existing Student2.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

PREFIX = "module.2.module.layers."


@torch.no_grad()
def initialize(s):
    a = s["encoder_condition"]
    w, b, g, h = (a[PREFIX + k] for k in ("0.weight", "0.bias", "1.weight", "1.bias"))
    if w.shape[0] != len(b) or g.shape != h.shape or g.shape != b.shape:
        raise ValueError("Unexpected conditioning MLP")
    if torch.count_nonzero(g) == 0:
        raise ValueError("This projection was already initialized")
    # These shared modules are serialized under multiple keys. Protect against
    # an archive that lost sharing and could overwrite the parameters on load.
    for name in ("teacher_obs", "student_obs"):
        for v in (g, h):
            if not any(u.data_ptr() == v.data_ptr() for u in s[name].values()):
                raise ValueError(
                    "Unexpected copy of conditioning parameters in " + name
                )
    x = torch.randn(128, w.size(1), generator=torch.Generator().manual_seed(71))

    def apply(x):
        return F.mish(F.layer_norm(F.linear(x, w, b), b.shape, g, h, 1e-5))

    original = apply(torch.zeros_like(x))
    shock = apply(x) - original
    constant = F.layer_norm(b, b.shape, g, h, 1.0e-5)
    h.copy_(constant)
    g.zero_()
    after = apply(x)
    torch.testing.assert_close(original, after, rtol=0, atol=2e-6)
    return {
        "dim": w.shape[1],
        "unmasked_feature_mae": float(shock.abs().mean()),
        "preserved_feature_max_error": float((after - original).abs().max()),
    }


def audit(s, obs):
    """Compare the initialized Student2 with the S1 EMA rollout at live observations."""
    import numpy as np
    from export_student import Controller

    data = np.load(obs)
    inputs = tuple(
        torch.from_numpy(data[k])
        for k in ("proprio", "extero", "longterm", "mode", "adapt_hx", "is_init")
    )
    model = Controller(s).requires_grad_(False).eval()
    before = model(*inputs)[0]
    with torch.no_grad():
        model.condition[0].weight.zero_()
    masked = model(*inputs)[0]
    score = initialize(s)
    fitted = Controller(s).requires_grad_(False).eval()
    after = fitted(*inputs)[0]
    torch.testing.assert_close(masked, after, rtol=0, atol=1.0e-5)
    score.update(
        unmasked_action_mae=float((before - masked).abs().mean()),
        unmasked_action_peak=float((before - masked).abs().max()),
        initialized_action_peak=float((after - masked).abs().max()),
        n=len(after),
    )
    return score


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("target", type=Path)
    ap.add_argument("--probe", type=Path)
    a = ap.parse_args()
    if a.target.resolve() == a.source.resolve():
        raise ValueError("Do not overwrite a trained checkpoint")
    ck = torch.load(a.source, weights_only=False, map_location="cpu")
    stat = audit(ck["policy"], a.probe) if a.probe else initialize(ck["policy"])
    stat.update(source=str(a.source.resolve()))
    a.target.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.target.with_suffix(".tmp")
    torch.save(ck, tmp)
    tmp.replace(a.target)
    a.target.with_suffix(".json").write_text(json.dumps(stat, indent=2))
    print("Conditional transfer:", stat)
