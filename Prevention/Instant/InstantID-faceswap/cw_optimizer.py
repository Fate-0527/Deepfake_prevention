"""
Carlini & Wagner (CW) style protective perturbation against InstantID face-swap.

Goal (plan.md, Phase 1): craft an imperceptible noise on the SOURCE face so that the
ArcFace embedding InstantID receives no longer carries the source identity, while keeping
the perturbation minimal. CW recipe = tanh reparameterization + margin loss + soft Lp
penalty + binary search over the trade-off constant c.

Embedding target follows plan.md 3.1:
    D_id = 1 - cos(E_adv, E_clean)              # identity distance, larger = better protected
    f(delta) = max(margin_target - D_id, -kappa)  # margin-style hinge, stops once protected
    L(delta) = ||delta||_p  +  c * f(delta)

Built on the validated DifferentiableArcFace (gradients reach source pixels).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from differentiable_arcface import DifferentiableArcFace


@dataclass
class CWConfig:
    epsilon: float = 16.0 / 255.0     # box half-width of the tanh perturbation (in [0,1] scale)
    margin_target: float = 1.0        # D_id we consider "protected" (1.0 ~ orthogonal identity)
    kappa: float = 0.0                # confidence; loss stops pushing past margin + kappa
    lp: int = 2                       # Lp norm for the perturbation penalty (2 or 1)
    steps: int = 300                  # inner Adam steps per c
    lr: float = 5e-3
    bsearch_steps: int = 5            # outer binary-search iterations over c
    c_init: float = 1.0
    c_lo: float = 1e-3
    c_hi: float = 1e3
    rand_init: float = 1e-2           # random w init to escape the cos=1 gradient plateau


def _atanh(x: torch.Tensor) -> torch.Tensor:
    x = torch.clamp(x, -1 + 1e-6, 1 - 1e-6)
    return 0.5 * torch.log((1 + x) / (1 - x))


class CWProtector:
    """Optimizes a protective perturbation for a single source face.

    Image scale convention: works internally in [0,1]; the ArcFace module expects [0,255]
    so we scale on the way in.
    """

    def __init__(self, arc: DifferentiableArcFace, cfg: CWConfig = CWConfig()):
        self.arc = arc
        self.cfg = cfg
        self.device = arc.device

    def _embed01(self, x01: torch.Tensor, kps, theta) -> torch.Tensor:
        return self.arc.embed(x01 * 255.0, kps, theta)

    def protect(self, x01: torch.Tensor, kps: np.ndarray):
        """x01: (1,3,H,W) source image in [0,1]. Returns (x_adv01, info dict)."""
        cfg = self.cfg
        x01 = x01.to(self.device)
        # Fixed alignment (computed once on the clean image; EOT could jitter this later).
        theta = self.arc._theta(kps, x01.shape[-1], x01.shape[-2])

        with torch.no_grad():
            E_clean = F.normalize(self._embed01(x01, kps, theta), dim=-1)

        # tanh reparameterization around the clean image: x_adv = x01 + eps*tanh(w),
        # then clamped to a valid image. w starts at 0 (no perturbation).
        w = torch.zeros_like(x01, requires_grad=True)

        best = {"D_id": -1.0, "x_adv": x01.clone(), "linf": 0.0, "c": None}
        c = cfg.c_init
        c_lo, c_hi = cfg.c_lo, cfg.c_hi

        for bs in range(cfg.bsearch_steps):
            # Random start: cos(E_adv, E_clean)=1 at the clean point is a gradient plateau,
            # so a tiny perturbation is needed to get the optimizer moving.
            w.data.normal_(0, cfg.rand_init)
            opt = torch.optim.Adam([w], lr=cfg.lr)
            success_this_c = False
            for _ in range(cfg.steps):
                opt.zero_grad()
                delta = cfg.epsilon * torch.tanh(w)
                x_adv = torch.clamp(x01 + delta, 0.0, 1.0)
                E_adv = F.normalize(self._embed01(x_adv, kps, theta), dim=-1)

                D_id = 1.0 - (E_adv * E_clean).sum(dim=-1)              # (1,)
                f = torch.clamp(cfg.margin_target - D_id, min=-cfg.kappa)
                lp = (delta.flatten()).norm(p=cfg.lp)
                loss = lp + c * f.sum()

                loss.backward()
                opt.step()

                with torch.no_grad():
                    d = D_id.item()
                    linf = (x_adv - x01).abs().max().item()
                    if d >= cfg.margin_target - 1e-3:
                        success_this_c = True
                    if d > best["D_id"]:
                        best.update(D_id=d, x_adv=x_adv.detach().clone(),
                                    linf=linf, c=c)

            # Binary search: if protected, lower c (less distortion); else raise c.
            if success_this_c:
                c_hi = min(c_hi, c)
                c = (c_lo + c_hi) / 2
            else:
                c_lo = max(c_lo, c)
                c = (c_lo + c_hi) / 2 if c_hi < cfg.c_hi else c * 10

        return best["x_adv"], best
