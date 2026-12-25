"""Controlled reference-state initialization. Never enter a student input.

The training comparison uses a fixed mixture of ordinary starts (25%),
approaches (50%) and states across the whole demonstration (25%). Evaluation
uses full episodes, except when an explicit, separately named probe is run.
"""

import torch

PROBES = ("origin", "approach", "before", "engaged")


def restart(onset, event, goal, random_values):
    # Sample 0.12–0.90 s before any hand contact. In the third component we
    # also let the teacher experience the transfer after the grip is in place.
    u, t = random_values.unbind(-1)
    approach = onset - (6 + 40 * t).long()
    any_frame = (t * (goal - 20).clamp_min(1)).long()
    frame = torch.where(u < 0.25, 0, torch.where(u < 0.75, approach, any_frame))
    return torch.minimum(frame.clamp_min(0), (goal - 20).clamp_min(0))


def probe(onset, event, goal):
    # All requests have at least 20 ticks between cue and the scored goal.
    return torch.stack(
        [
            torch.zeros_like(event),
            onset - 25,
            onset - 4,
            torch.minimum(event + 5, goal - 10),
        ],
        1,
    ).clamp_min(0)


def rsi_start(command, request, ids):
    if hasattr(request, "probe_start"):
        assert request.paired and request.tracking_only
        return request.probe_start[ids]
    if command.rsi and not getattr(request, "paired", False):
        if not getattr(request, "tracking_only", False):
            raise ValueError("Contact restarts are reserved for the tracking teacher.")
        h = request.bank.sample_for_reference(command.clip_ids[ids])
        return restart(
            request.onset[h],
            request.event[h],
            command.local_ids[ids],
            torch.rand((len(ids), 2), device=command.device),
        )
    return None
