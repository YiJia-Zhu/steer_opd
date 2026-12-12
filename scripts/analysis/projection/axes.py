"""Residual vmf axis for the isolated study. Never register in production."""

import os
import sys

import torch

from steer_opd.operators import slerp

NAME = "sphvmf_history_chord"
EPS = 1e-8


def unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(EPS)


def directions(g, p):
    if p is None or p.norm() <= EPS:
        return g, g, "no_history"
    e = unit(p)
    r = g - g.dot(e) * e
    if r.norm() <= EPS:
        return torch.zeros_like(g), torch.zeros_like(g), "zero_residual"
    u = unit(g)
    z = torch.randn(g.shape, generator=torch.Generator().manual_seed(42), dtype=g.dtype)
    z = unit(z - z.dot(u) * u)
    rho = (r.norm() / g.norm()).clamp(0, 1)
    rand = r.norm() * (rho * u + (1 - rho**2).sqrt() * z)
    assert abs(float(r.dot(e))) < 1e-6
    assert abs(float(rand.norm() - r.norm())) < 1e-6
    assert abs(float(rand.dot(g) - r.dot(g))) < 1e-6
    return r, rand, "history"


def gate(h, d):
    margin = (unit(h.float()) * d.to(h.device, torch.float32)).sum(-1, keepdim=True)
    return (2 * torch.sigmoid(30 * margin) - 1).clamp_min(0)


def apply_axis(h, d, alpha):
    d = d.to(device=h.device, dtype=torch.float32)
    return slerp(h, -unit(d), gate(h, d) * alpha)


def register():
    from vllm.model_hooks.steering.algorithms.registry import ALGORITHM_REGISTRY
    from vllm.model_hooks.steering.capabilities import ALGORITHM_CAPABILITIES

    from steer_opd.easysteer_plugin import SPHERICAL_VMF_AXIS_ALGORITHM
    from steer_opd.easysteer_plugin import register as original

    original()
    if NAME in ALGORITHM_REGISTRY:
        return

    class Residual(ALGORITHM_REGISTRY[SPHERICAL_VMF_AXIS_ALGORITHM]):
        def _transform(self, hidden_state, params):
            return apply_axis(hidden_state, params["h1"], self.alpha)

    ALGORITHM_REGISTRY[NAME] = Residual
    ALGORITHM_CAPABILITIES[NAME] = ALGORITHM_CAPABILITIES[SPHERICAL_VMF_AXIS_ALGORITHM]


def install(out):
    from steer_opd.easysteer_static import _CONCEPT_PAIR_ALGOS

    folder = out / "plugin"
    meta = folder / "sphvmf_study-0.1.dist-info"
    meta.mkdir(exist_ok=True, parents=True)
    (meta / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: sphvmf-study\nVersion: 0.1\n"
    )
    (meta / "entry_points.txt").write_text(
        "[vllm.general_plugins]\nsphvmf_study = axes:register\n"
    )
    sys.path.insert(0, str(folder))
    os.environ["PYTHONPATH"] = str(folder) + os.pathsep + os.getenv("PYTHONPATH", "")
    register()
    _CONCEPT_PAIR_ALGOS[NAME] = NAME
