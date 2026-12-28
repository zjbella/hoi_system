"""Train a small offline denoising prior on four-frame reference windows."""
from pathlib import Path

import torch
from torch import nn

from generator_eval_common import load_windows, reference_shim
from genrl.data.segments import JOINT_POS, OBJECT_POS, OBJECT_VEL


class MotionScorer(nn.Module):
    """Predict the noise added to a standardized motion window at noise level t."""
    def __init__(self, frames, features):
        super().__init__()
        size = frames * features
        self.net = nn.Sequential(nn.Linear(size + 1, 512), nn.SiLU(),
                                 nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, size))

    def forward(self, noisy, t):
        return self.net(torch.cat((noisy.flatten(1), t.flatten(1)), 1)).reshape_as(noisy)


def denoising_error(model, windows, t, noise):
    angle = t * (torch.pi / 2)
    noisy = angle.cos() * windows + angle.sin() * noise
    return (model(noisy, t) - noise).square().mean(dim=(1, 2))


def main():
    torch.manual_seed(123)
    root = reference_shim("remote_weave", "train", ["smalltable"],
                          workdir="logs/reference_scorer_smalltable_shim")
    raw, hz, _, _, names = load_windows(root, "train", ["smalltable"])
    groups = sorted(set(names))
    order = torch.randperm(len(groups))
    held = {groups[i] for i in order[:len(groups)//8].tolist()}
    val_mask = torch.tensor([n in held for n in names])
    train = raw[~val_mask].cuda()
    mean = train.mean((0, 1))
    std = train.std((0, 1)).clamp_min(.01)
    def windows(x):
        return ((x-mean)/std).unfold(1, 4, 1).transpose(2, 3).reshape(-1, 4, x.shape[-1])
    data = windows(train)
    val = windows(raw[val_mask].cuda())
    model = MotionScorer(4, raw.shape[-1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0003)
    output = Path("outputs/reference_scorer_smalltable")
    output.mkdir(exist_ok=True)
    noise = torch.randn_like(val)
    t = torch.full_like(val[:, :1, :1], .25)
    for step in range(1, 2001):
        batch = data[torch.randint(len(data), (128,), device="cuda")]
        loss = denoising_error(model, batch, .02+.96*torch.rand_like(batch[:, :1, :1]),
                               torch.randn_like(batch)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 200 == 0:
            with torch.no_grad():
                scores = []
                for slide in (0., .05, .20):
                    altered = val.clone()
                    altered[..., OBJECT_POS.start] += torch.linspace(
                        0, slide, 4, device="cuda") / std[OBJECT_POS.start]
                    scores.append(denoising_error(model, altered, t, noise).mean().item())
                print(step, "train", loss.item(), "heldout mse slide 0/5/20 cm", scores, flush=True)
    torch.save(dict(model=model.state_dict(), mean=mean.cpu(), std=std.cpu(), frames=4,
                    hz=hz, heldout=sorted(held)), output / "step_2000.pt")
    with torch.no_grad():
        base = denoising_error(model, val, t, noise)
        for name, channel, profile, amounts in [
            ("slide_m", OBJECT_POS.start, [0, 1/3, 2/3, 1], (.05, .20)),
            ("joint_jitter_rad", JOINT_POS, [0, 1, -1, 1], (.05, .20)),
            ("velocity_mismatch_mps", OBJECT_VEL.start, [1]*4, (.05, .20)),
        ]:
            for amount in amounts:
                altered = val.clone()
                offset = torch.tensor(profile, device="cuda") * amount
                if isinstance(channel, slice):
                    offset = offset[:, None]
                altered[..., channel] += offset / std[channel]
                delta = denoising_error(model, altered, t, noise) - base
                print(name, amount, "mean increase / fraction worse",
                      delta.mean().item(), (delta > 0).float().mean().item())


if __name__ == "__main__":
    main()
