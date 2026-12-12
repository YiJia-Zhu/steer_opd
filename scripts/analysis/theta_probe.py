"""Isolated vLLM general plugin for the angle ablation. No training registry edits."""

import os
from pathlib import Path
import torch
from steer_opd.operators import slerp

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / os.getenv("THETA_OUTPUT", "outputs/step_6_summary/dapo_v1/sphvmf_theta")
NAME = "steer_opd_research_theta_axis"


def angle_fraction(h, t, s, alpha):
    """Return direction and fraction for delta = alpha * w * theta, capped at phi."""
    dtype = torch.float64 if h.dtype == torch.float64 else torch.float32
    eps = torch.finfo(dtype).eps
    u = torch.nn.functional.normalize(h.to(dtype), dim=-1, eps=eps)
    t = t.to(device=h.device, dtype=dtype)
    s = s.to(device=h.device, dtype=dtype)
    tn, sn = t.norm(), s.norm()
    t, s = t / tn.clamp_min(eps), s / sn.clamp_min(eps)
    chord = s - t
    n = chord.norm()
    axis = chord / n.clamp_min(eps)
    # Half-angle identity stays well-conditioned for close prototypes.
    theta = 2 * torch.atan2(n, (s + t).norm())
    margin = (u * (-chord)).sum(-1, keepdim=True)
    w = (2 * torch.sigmoid(30 * margin) - 1).clamp_min(0)
    # Only active tokens need division. For these phi >= pi/2.
    phi = torch.acos((-margin / n.clamp_min(eps)).clamp(-1, 1))
    fraction = (alpha * w * theta / phi.clamp_min(eps)).clamp(0, 1)
    valid = (tn > eps) & (sn > eps) & (n > eps)
    return axis, torch.where(valid, fraction, torch.zeros_like(fraction))


def apply_theta(h, t, s, alpha):
    axis, fraction = angle_fraction(h, t, s, alpha)
    return slerp(h, axis, fraction)


def register():
    from steer_opd.easysteer_plugin import (
        register as base_register,
        SPHERICAL_VMF_AXIS_ALGORITHM,
    )
    from vllm.model_hooks.steering.algorithms.registry import ALGORITHM_REGISTRY
    from vllm.model_hooks.steering.capabilities import ALGORITHM_CAPABILITIES

    base_register()
    if NAME in ALGORITHM_REGISTRY:
        assert getattr(ALGORITHM_REGISTRY[NAME], "theta_probe", False)
        return

    class ThetaAxis(ALGORITHM_REGISTRY[SPHERICAL_VMF_AXIS_ALGORITHM]):
        theta_probe = True

        def _transform(self, hidden_state, params):
            return apply_theta(hidden_state, params["h1"], params["h2"], self.alpha)

    ALGORITHM_REGISTRY[NAME] = ThetaAxis
    ALGORITHM_CAPABILITIES[NAME] = ALGORITHM_CAPABILITIES[SPHERICAL_VMF_AXIS_ALGORITHM]
