"""Sanity check of the reverse sampler (src/diffusion.py, src/sde.py) with an
ANALYTIC score.

Idea: if the data are x0 ~ N(0, 1), the exact score of the training marginal
p_t is known in closed form. Plugging that exact score into a correct reverse
sampler must give back std ~= 1. Any deviation comes from the sampler itself,
not from the neural network.

Run:  python sanity_checks/check_sampler_gaussian.py      (needs torch)
Exits with status 1 if a std is off by more than TOL.
"""
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.diffusion import sample
from src.sde import SDEConfig, build_sde

TOL = 0.05


class ExactScore(nn.Module):
    """Score of p_t when x0 ~ N(0, 1): -x / Var(x_t)."""

    def __init__(self, sde):
        super().__init__()
        self.sde = sde

    def forward(self, x, t):
        mean, std = self.sde.marginal(torch.ones_like(x), t)
        return -x / (mean ** 2 + std.view(-1, 1, 1) ** 2)


if __name__ == "__main__":
    torch.manual_seed(0)
    failed = False
    print("target std = 1.000")
    for kind in ["ve", "vp", "gbm"]:
        for schedule in ["linear", "exponential", "cosine"]:
            sde = build_sde(SDEConfig(type=kind, schedule=schedule,
                                      sigma_min=0.01, sigma_max=1.0))
            # one series of length 4000 per batch element would share t anyway,
            # so a small batch with long series is enough and fast
            x = sample(ExactScore(sde), sde, (16, 1, 1000), n_steps=1000,
                       device="cpu")
            std = x.std().item()
            ok = abs(std - 1) <= TOL
            failed |= not ok
            print(f"{kind:4s} {schedule:12s} std = {std:.3f}  {'OK' if ok else 'FAIL'}")
    sys.exit(int(failed))
