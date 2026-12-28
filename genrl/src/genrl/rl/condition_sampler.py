from typing import Callable

import torch


class InitialStateSampler:
    """
    Randomly interpolate two reference motions in pretrained FM latent space.

    Output:
        source: [B, T, D]       interpolated initial Gaussian latent
        prefix: [B, C, D]       interpolated pinned prefix
        geom:   [B, G]          object geometry
        alpha:  [B]             interpolation coefficients
    """

    def __init__(
        self,
        raw: torch.Tensor,
        geom: torch.Tensor,
        cond_steps: int,
        invert_fn: Callable,
        alpha_min: float = 0.0,
        alpha_max: float = 1.0,
        failure_sampling_fraction: float = 0.0,
        failure_ema: float = 0.95,
        device: str = "cuda",
    ):
        """Cache inversions of normalized reference clips with shared geometry."""
        assert raw.ndim == 3
        assert geom.ndim == 2
        assert raw.shape[0] == geom.shape[0]
        assert 0 <= cond_steps < raw.shape[1]
        assert 0.0 <= alpha_min <= alpha_max <= 1.0
        if not 0 <= failure_sampling_fraction < 1 or not 0 <= failure_ema < 1:
            raise ValueError("Failure sampling fraction and EMA must lie in [0, 1).")

        self.raw = raw.float().cpu()
        self.geom = geom.float().cpu()

        self.cond_steps = cond_steps
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.device = torch.device(device)
        self.failure_sampling_fraction = failure_sampling_fraction
        self.failure_ema = failure_ema

        self.invert_fn = invert_fn

        self.num_motions = raw.shape[0]

        if self.num_motions < 2:
            raise ValueError("At least two reference motions are required.")

        self._validate_geometry()

        self.latent_cache = torch.empty_like(self.raw)
        self._cached = torch.zeros(self.num_motions, dtype=torch.bool)
        self.difficulty = torch.ones(self.num_motions)

    def update_difficulty(self, left: torch.Tensor, right: torch.Tensor, cost: torch.Tensor):
        """Update source difficulty from completed rollouts, for future batches only."""
        ids = torch.cat((left.cpu().long(), right.cpu().long()))
        costs = torch.cat((cost.detach().float().cpu(), cost.detach().float().cpu()))
        totals = torch.zeros_like(self.difficulty)
        counts = torch.zeros_like(self.difficulty)
        totals.scatter_add_(0, ids, costs)
        counts.scatter_add_(0, ids, torch.ones_like(costs))
        seen = counts > 0
        self.difficulty[seen] = (
            self.failure_ema * self.difficulty[seen]
            + (1 - self.failure_ema) * totals[seen] / counts[seen]
        )

    def _validate_geometry(self):
        """
        Since this version is specifically for smalltable,
        all sampled motions should have the same geometry.
        """
        if self.geom.shape[0] <= 1:
            return

        reference = self.geom[0:1]
        max_diff = (self.geom - reference).abs().max().item()

        if max_diff > 1e-5:
            raise ValueError(
                f"Expected identical smalltable geometry, "
                f"but max geometry difference is {max_diff:.6g}."
            )

    def _sample_pairs(self, batch_size: int):
        """
        Independently sample two different motion indices per rollout.
        No grouping and no candidate expansion.
        """
        if self.failure_sampling_fraction:
            hard = self.difficulty.clamp_min(1e-3)
            probabilities = (
                (1 - self.failure_sampling_fraction) / self.num_motions
                + self.failure_sampling_fraction * hard / hard.sum()
            )
            left = torch.multinomial(probabilities, batch_size, replacement=True)
            right = torch.multinomial(probabilities, batch_size, replacement=True)
            same = right == left
            while same.any():
                right[same] = torch.multinomial(probabilities, int(same.sum()), replacement=True)
                same = right == left
        else:
            left = torch.randint(0, self.num_motions, (batch_size,))
            offset = torch.randint(1, self.num_motions, (batch_size,))
            right = (left + offset) % self.num_motions

        return left, right

    @torch.no_grad()
    def _ensure_latents(self, indices: torch.Tensor, chunk_size: int = 16):
        missing = indices[~self._cached[indices]]
        missing = torch.unique(missing, sorted=True)
        total = int(missing.numel())
        for start in range(0, total, chunk_size):
            ids = missing[start:start + chunk_size]
            motion = self.raw[ids].to(self.device)
            prefix = motion[:, :self.cond_steps]
            geom = self.geom[ids].to(self.device)
            latent = self.invert_fn(motion, prefix, geom)
            if latent.shape != motion.shape:
                raise ValueError(
                    f"invert_fn returned {latent.shape}, expected {motion.shape}"
                )
            self.latent_cache[ids] = latent.cpu()
            self._cached[ids] = True

    @torch.no_grad()
    def sample(self, batch_size: int):
        """
        Generate one independently interpolated initialization per rollout.
        """
        left, right = self._sample_pairs(batch_size)
        self._ensure_latents(torch.cat([left, right]))

        alpha = torch.empty(batch_size).uniform_(
            self.alpha_min,
            self.alpha_max,
        )

        z_a = self.latent_cache[left].to(self.device)
        z_b = self.latent_cache[right].to(self.device)

        prefix_a = self.raw[left, :self.cond_steps].to(self.device)
        prefix_b = self.raw[right, :self.cond_steps].to(self.device)

        alpha_device = alpha.to(self.device)

        weight = alpha_device[:, None, None]
        prefix = (1.0 - weight) * prefix_a + weight * prefix_b
        source = (1.0 - weight) * z_a + weight * z_b

        geom = self.geom[left].to(self.device)

        return {
            "source": source,
            "prefix": prefix,
            "geom": geom,
            "alpha": alpha_device,
            "left_ids": left,
            "right_ids": right,
        }
