"""Isolated vLLM general plugin for V6.1 offline diagnostic: original Spherical Steering (arXiv:2602.08169)
proto-SLERP with dynamically estimated kappa_LDA carried by ||h1||.

No edits to src/steer_opd/ are required.
"""

from pathlib import Path
import torch
from steer_opd.operators import slerp

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/step_6_summary/dapo_v1/v61_offline_diag"
NAME = "steer_opd_research_v61_lda_proto"


def apply_v61_proto(hidden_state, h1, h2, alpha, beta=0.0):
    """Exact original Spherical Steering (You et al., arXiv:2602.08169):
      - h1 = kappa * u_src (here u_src = u_{S+,T}, ||h1|| = kappa_LDA)
      - h2 = u_dst         (here u_dst = u_{S-,T})
      - Delta = p_src - p_dst = tanh(0.5 * kappa * (u_h . (u_src - u_dst)))
      - Active when Delta > beta (default 0.0); t = clamp(alpha * Delta, 0, 1)
      - Norm-preserving SLERP toward u_dst.
    """
    if alpha <= 0.0:
        return hidden_state
    dtype = torch.float64 if hidden_state.dtype == torch.float64 else torch.float32
    eps = torch.finfo(dtype).eps
    h = hidden_state.to(dtype)
    t_vec = h1.to(device=h.device, dtype=dtype)
    s_vec = h2.to(device=h.device, dtype=dtype)
    tn = t_vec.norm()
    sn = s_vec.norm()
    if not torch.isfinite(tn) or not torch.isfinite(sn) or float(tn) <= eps or float(sn) <= eps:
        return hidden_state
    dyn_kappa = float(tn.item())
    u_src = t_vec / tn
    u_dst = s_vec / sn
    if float((u_src - u_dst).norm().item()) < 1e-8:
        return hidden_state
    h_norm = h.norm(dim=-1, keepdim=True)
    valid_h = h_norm > eps
    u_h = h / h_norm.clamp_min(eps)
    margin = (u_h * (u_src - u_dst)).sum(dim=-1, keepdim=True)
    delta = torch.tanh(0.5 * dyn_kappa * margin)
    active = valid_h & (delta > float(beta))
    frac = (float(alpha) * delta).clamp(0.0, 1.0)
    frac = torch.where(active, frac, torch.zeros_like(frac))
    return slerp(hidden_state, u_dst, frac)


def register():
    from steer_opd.easysteer_plugin import (
        register as base_register,
        SPHERICAL_VMF_PROTO_ALGORITHM,
    )
    from vllm.model_hooks.steering.algorithms.registry import ALGORITHM_REGISTRY
    from vllm.model_hooks.steering.capabilities import ALGORITHM_CAPABILITIES

    base_register()
    if NAME in ALGORITHM_REGISTRY:
        assert getattr(ALGORITHM_REGISTRY[NAME], "v61_proto_probe", False)
        return

    class V61LdaProto(ALGORITHM_REGISTRY[SPHERICAL_VMF_PROTO_ALGORITHM]):
        v61_proto_probe = True

        def _transform(self, hidden_state, params):
            return apply_v61_proto(hidden_state, params["h1"], params["h2"], self.alpha)

    ALGORITHM_REGISTRY[NAME] = V61LdaProto
    ALGORITHM_CAPABILITIES[NAME] = ALGORITHM_CAPABILITIES[SPHERICAL_VMF_PROTO_ALGORITHM]
