"""Four-frame denoising prior for physical 10 Hz pre-contact motion."""
import torch
from torch import nn

from genrl.data.segments import OBJECT_POS


class MotionPrior(nn.Module):
    def __init__(self, features):
        super().__init__()
        size = 4 * features
        self.net = nn.Sequential(nn.Linear(size+1, 512), nn.SiLU(),
                                 nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, size))
        self.register_buffer("mean", torch.zeros(features))
        self.register_buffer("std", torch.ones(features))
        rng = torch.Generator().manual_seed(713)
        self.register_buffer("probes", torch.randn(3, 4, features, generator=rng))

    def windows(self, clips):
        w = clips.unfold(1, 4, 1).transpose(-1, -2).clone()
        pos = w[..., OBJECT_POS]
        w[..., OBJECT_POS] = pos - pos[..., :1, :]
        return w

    def error(self, w, t, noise):
        x = (w-self.mean)/self.std
        a = t * (torch.pi/2)
        noisy = a.cos()*x + a.sin()*noise
        pred = self.net(torch.cat([noisy.flatten(1), t.flatten(1)], 1)).reshape_as(x)
        return (pred-noise).square().mean((1, 2))

    def forward(self, clips):
        """One scalar reward per sliding window. Higher is better."""
        w = self.windows(clips).flatten(0, 1)
        err = 0.
        for t, probe in zip((.15, .35, .55), self.probes):
            level = w.new_full((len(w), 1, 1), t)
            for sign in (-1., 1.):
                err = err + self.error(w, level, sign*probe)
        return -(err/6).reshape(len(clips), -1)

    @classmethod
    def load(cls, path, device):
        state = torch.load(path, map_location="cpu", weights_only=True)
        prior = cls(len(state["mean"]))
        prior.load_state_dict(state)
        return prior.to(device).eval().requires_grad_(False)
