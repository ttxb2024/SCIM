from __future__ import annotations

from collections.abc import Callable

import torch


class SAMAdamW(torch.optim.AdamW):
    """Replay the complete accumulation window at perturbed current parameters."""

    def __init__(self, params, *, rho: float, gradient_clip: float = 1.0, **kwargs):
        super().__init__(params, **kwargs)
        if rho <= 0:
            raise ValueError("SAM radius must be positive")
        self.rho = float(rho)
        self.gradient_clip = float(gradient_clip)
        self.replay_backward: Callable[[], None] | None = None
        self.replay_scale = 1.0

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None or self.replay_backward is None:
            raise RuntimeError("SAM requires a configured accumulated-batch replay")
        all_parameters = [p for group in self.param_groups for p in group["params"]]
        parameters = [p for p in all_parameters if p.grad is not None]
        norm = torch.stack([p.grad.detach().float().norm() for p in parameters]).norm()
        scale = self.rho / (norm + 1e-12)
        perturbations = [(p, p.grad.detach().clone() * scale) for p in parameters]
        for parameter, delta in perturbations:
            parameter.add_(delta)
        self.zero_grad(set_to_none=True)
        try:
            with torch.enable_grad():
                self.replay_backward()
        finally:
            for parameter, delta in perturbations:
                parameter.sub_(delta)
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is not None:
                    parameter.grad.div_(self.replay_scale)
                    if not bool(torch.isfinite(parameter.grad).all()):
                        raise FloatingPointError("SAM replay produced non-finite gradients")
        torch.nn.utils.clip_grad_norm_(all_parameters, self.gradient_clip)
        return super().step()
