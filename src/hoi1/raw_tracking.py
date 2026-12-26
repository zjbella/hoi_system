"""Full sequence tracking and common evaluation times, independent of mode banks."""

import json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


def source_ids(path):
    with np.load(path, allow_pickle=False) as f:
        names = [str(k).removesuffix("__policy_rollout") for k in f["motion_names"]]
    with np.load(ROOT / "data/smalltable_42clip_var5.npz", allow_pickle=False) as f:
        original = list(f["motion_names"])
    ordered = {n: i for i, n in enumerate(original)}
    if len(set(names)) != len(names) or len(original) != 210:
        raise ValueError("Inconsistent source motion names")
    return np.array([ordered[k] for k in names], dtype=np.int64)


def training_ids(motion, device):
    source = torch.tensor(source_ids(motion.motion_path), device=device)
    if motion.num_clips not in (len(source), 2 * len(source)):
        raise ValueError("Unknown mirror layout")
    local = torch.arange(motion.num_clips, device=device)
    train = source[local % len(source)] // 5 % 5 > 1
    return local[train]


def matched_schedule(req, cmd, fi):
    """One horizon per source. Use each archive's own pose at that same time.
    'active' is a reporting stratum, not a command. Labels in the reward
    and loss of contact criterion always come from the selected archive.
    """
    m = cmd.motion
    source = source_ids(m.motion_path)
    cues = json.loads((ROOT / "configs/reference_events.json").read_text())
    with np.load(ROOT / "data/smalltable_42clip_var5.npz", allow_pickle=False) as a:
        canonical = list(a["motion_names"])
        assert list(cues) == canonical
        lens = a["motion_lengths"]
        event = np.array(list(cues.values()))
        labels = (a["contact_label"][:, fi] > 0).reshape(-1, 2, 6).any(2)
        pos = a["object_pos_w"]
    start = np.cumsum(lens) - lens
    at = labels[start + event]
    target = []
    for s, n, e in zip(start, lens, event):
        ix = np.flatnonzero(
            labels[s : s + n].any(-1)
            & (np.linalg.norm(pos[s : s + n] - pos[s], axis=1) > 0.20)
            & (np.arange(n) >= e + 20)
        )
        target.append(ix[len(ix) // 2])
    with np.load(m.motion_path, allow_pickle=False) as r:
        assert np.array_equal(lens[source], r["motion_lengths"])
        contact = (r["contact_label"][:, fi] > 0).any(1)
    onset = []
    for s, n in zip(np.cumsum(lens[source]) - lens[source], lens[source]):
        ix = np.flatnonzero(contact[s : s + n])
        onset.append(ix[0] if len(ix) else -1)

    def tensor(x):
        return torch.as_tensor(x, device=req.device).repeat(
            (m.num_clips // len(source),) + (1,) * (np.ndim(x) - 1)
        )

    req.source_ids = tensor(source)
    req.active = tensor(at[source]).clone()
    req.active[len(source) :] = req.active[len(source) :].flip(1)
    req.event = tensor(event[source])
    req.eval_goal = tensor(np.array(target)[source])
    req.onset = tensor(np.array(onset))
    req.held = req.source_ids // 5 % 5 == 0
