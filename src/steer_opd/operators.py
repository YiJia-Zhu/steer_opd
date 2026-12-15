"""Shared tensor math for HF and engine steering; no scheduler state."""

import math

import torch


_SLERP_OPERATORS = (
    "slerp",
    "deficit_slerp",
    "unit_deficit_slerp",
    "bridge_deficit_slerp",
    "bridge2_deficit_slerp",
    "spherical_vmf_proto",
    "spherical_vmf_axis",
    "spherical_contraction",
    "spherical_vmf_soft_axis",
    "spherical_vmf_lda_axis",
    "spherical_vmf_lda_proj_axis",
    "spherical_vmf_lda_proto",
)


def validate_operator(operator, strength):
    if operator not in ("additive", *_SLERP_OPERATORS):
        raise ValueError("Unknown steering operator")
    if isinstance(strength, bool) or not math.isfinite(strength) or strength < 0 or (operator in _SLERP_OPERATORS and strength > 1):
        raise ValueError("Slerp alpha must be in [0,1]; additive strength must be nonnegative")


def spherical_contraction(hidden, axis, beta):
    """Shrink only negative unit projections, preserving norm and residual orientation.

    beta is computed once for the batch from the initial and current gaps.
    Skip the degenerate pole, where the closest residual direction is undefined.
    """
    validate_operator("spherical_contraction", beta)
    if beta == 0:
        return hidden
    dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    eps = torch.finfo(dtype).eps
    h = hidden.to(dtype)
    axis = axis.to(h)
    axis_norm = axis.norm(dim=-1, keepdim=True)
    v = axis / axis_norm.clamp_min(eps)
    norm = h.norm(dim=-1, keepdim=True)
    x = h / norm.clamp_min(eps)
    z = (x * v).sum(dim=-1, keepdim=True).clamp(-1, 1)
    residual = x - z * v
    length = residual.norm(dim=-1, keepdim=True)
    new_z = z * (1 - beta)
    new_length = (1 - new_z.square()).clamp_min(0).sqrt()
    moved = norm * (new_z * v + residual * (new_length / length.clamp_min(eps)))
    active = (z < 0) & (axis_norm > eps) & (norm > eps) & (length > eps)
    return torch.where(active, moved, h).to(hidden.dtype)


def spherical_vmf_lda_axis(hidden, mu_t, mu_s, alpha, kappa=30.0):
    """vMF confidence gate (dynamic 1D-LDA kappa) + theta-scaled geodesic rotation along SV.

    Rotates hidden along unit contrastive axis v = normalize(u_s - u_t) while preserving norm:
      - theta = 2 * atan2(||u_s - u_t||, ||u_s + u_t||)
      - m = u_h . (u_t - u_s)
      - w = max(0, 2 * sigmoid(kappa * m) - 1) = max(0, tanh(0.5 * kappa * m))
      - delta = alpha * w * theta (exact geodesic angle budget, capped at phi)
    """
    validate_operator("spherical_vmf_lda_axis", alpha)
    if isinstance(kappa, bool) or not math.isfinite(kappa) or kappa < 0:
        raise ValueError("vMF kappa must be finite and nonnegative")
    if alpha == 0 or kappa == 0:
        return hidden
    dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    eps = torch.finfo(dtype).eps
    h = hidden.to(dtype)
    t = mu_t.to(device=h.device, dtype=dtype)
    s = mu_s.to(device=h.device, dtype=dtype)
    tn, sn = t.norm(), s.norm()
    if not torch.isfinite(tn) or not torch.isfinite(sn) or float(tn) <= eps or float(sn) <= eps:
        return hidden
    u_t = t / tn
    u_s = s / sn
    chord = u_s - u_t
    chord_norm = chord.norm()
    if not torch.isfinite(chord_norm) or float(chord_norm) < 1e-8:
        return hidden
    axis = chord / chord_norm
    theta = 2.0 * torch.atan2(chord_norm, (u_s + u_t).norm())
    h_norm = h.norm(dim=-1, keepdim=True)
    valid_h = h_norm > eps
    u_h = h / h_norm.clamp_min(eps)
    margin = (u_h * (-chord)).sum(dim=-1, keepdim=True)
    p_t = torch.sigmoid(float(kappa) * margin)
    w = (2.0 * p_t - 1.0).clamp_min(0.0)
    phi = torch.acos((u_h * axis).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0))
    fraction = (float(alpha) * w * theta / phi.clamp_min(eps)).clamp(0.0, 1.0)
    fraction = torch.where(valid_h & (w > 0), fraction, torch.zeros_like(fraction))
    return slerp(hidden, axis, fraction)


def spherical_vmf_lda_proj_axis(hidden, gate_vec, theta_target, alpha):
    """V5.1: Keep V5's 1D-LDA gate & theta angle budget, rotate along history-orthogonalized axis v_perp.

    Payload encoding (zero EasySteer ConceptPair protocol changes):
      - gate_vec     = kappa_LDA * g_k   where g_k = u_t - u_s (so u_h . gate_vec = kappa_LDA * m)
      - theta_target = theta * v_perp    where theta = angle(u_t, u_s) and ||v_perp|| = 1
    Exact math (V5 doc Section 7.1):
      - w = max(0, 2 * sigmoid(u_h . gate_vec) - 1) in [0, 1]
      - delta = alpha * w * theta
      - phi = arccos(clamp(u_h . v_perp, -1, 1))
      - actual rotation angle = min(delta, phi) along v_perp via norm-preserving SLERP.
    """
    validate_operator("spherical_vmf_lda_proj_axis", alpha)
    if alpha == 0:
        return hidden
    dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    eps = torch.finfo(dtype).eps
    h = hidden.to(dtype)
    gv = gate_vec.to(device=h.device, dtype=dtype)
    tt = theta_target.to(device=h.device, dtype=dtype)
    gv_norm = gv.norm()
    theta = tt.norm()
    if (not torch.isfinite(gv_norm) or not torch.isfinite(theta)
            or float(gv_norm) <= eps or float(theta) <= eps):
        return hidden
    v_perp = tt / theta
    h_norm = h.norm(dim=-1, keepdim=True)
    valid_h = h_norm > eps
    u_h = h / h_norm.clamp_min(eps)
    kappa_margin = (u_h * gv).sum(dim=-1, keepdim=True)
    p_t = torch.sigmoid(kappa_margin)
    w = (2.0 * p_t - 1.0).clamp_min(0.0)
    phi = torch.acos((u_h * v_perp).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0))
    fraction = (float(alpha) * w * theta / phi.clamp_min(eps)).clamp(0.0, 1.0)
    fraction = torch.where(valid_h & (w > 0), fraction, torch.zeros_like(fraction))
    return slerp(hidden, v_perp, fraction)


def spherical_vmf_lda_proto(hidden, mu_src, mu_dst, alpha, kappa=30.0, beta=0.0):
    """Original Spherical Steering (You et al., arXiv:2602.08169) proto-SLERP with dynamic 1D-LDA kappa.

    Rotates hidden along the geodesic directly toward target prototype u_dst while preserving norm:
      - u_src = normalize(mu_src), u_dst = normalize(mu_dst)
      - m = u_h . (u_src - u_dst)
      - Delta = p_src - p_dst = tanh(0.5 * kappa * m)
      - Active strictly when Delta > beta (default 0.0); t = clamp(alpha * Delta, 0, 1)
      - h' = ||h|| * SLERP(u_h, u_dst, t).
    """
    validate_operator("spherical_vmf_lda_proto", alpha)
    if isinstance(kappa, bool) or not math.isfinite(kappa) or kappa < 0:
        raise ValueError("vMF kappa must be finite and nonnegative")
    if alpha == 0 or kappa == 0:
        return hidden
    dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    eps = torch.finfo(dtype).eps
    h = hidden.to(dtype)
    src = mu_src.to(device=h.device, dtype=dtype)
    dst = mu_dst.to(device=h.device, dtype=dtype)
    sn, dn = src.norm(), dst.norm()
    if not torch.isfinite(sn) or not torch.isfinite(dn) or float(sn) <= eps or float(dn) <= eps:
        return hidden
    u_src = src / sn
    u_dst = dst / dn
    if not torch.isfinite((u_dst - u_src).norm()) or float((u_dst - u_src).norm()) < 1e-8:
        return hidden
    h_norm = h.norm(dim=-1, keepdim=True)
    valid_h = h_norm > eps
    u_h = h / h_norm.clamp_min(eps)
    margin = (u_h * (u_src - u_dst)).sum(dim=-1, keepdim=True)
    delta = torch.tanh(0.5 * float(kappa) * margin)
    fraction = (float(alpha) * delta).clamp(0.0, 1.0)
    fraction = torch.where(valid_h & (delta > float(beta)), fraction, torch.zeros_like(fraction))
    return slerp(hidden, u_dst, fraction)


def slerp(hidden, direction, alpha):
    """Rotate by alpha of the angle to v, preserving h's norm.

    Zero h/v and alpha=0 are exact no-ops. At the antipode use the
    least-aligned coordinate axis as a deterministic great-circle tangent.
    direction is [H] or broadcastable, e.g. [B,1,H].
    alpha may be a scalar in [0,1] or a broadcastable tensor with entries in [0,1].
    """
    is_tensor_alpha = isinstance(alpha, torch.Tensor)
    if is_tensor_alpha:
        if not torch.isfinite(alpha).all() or bool((alpha < 0).any()) or bool((alpha > 1).any()):
            raise ValueError("Slerp tensor alpha must be finite and in [0,1]")
        if not bool((alpha > 0).any()):
            return hidden
    else:
        validate_operator("slerp", alpha)
        if alpha == 0:
            return hidden
    if hidden.shape[-1] < 2:
        raise ValueError("Slerp needs at least two hidden dimensions")
    dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    h = hidden.to(dtype)
    v = direction.to(device=hidden.device, dtype=dtype)
    hn, vn = h.norm(dim=-1, keepdim=True), v.norm(dim=-1, keepdim=True)
    eps = torch.finfo(dtype).eps
    valid = (hn > eps) & (vn > eps)
    u, target = h / hn.clamp_min(eps), v / vn.clamp_min(eps)
    dot = (u * target).sum(-1, keepdim=True).clamp(-1, 1)
    # Avoid undefined atan2(0,0) gradients, including unselected branches.
    dot = torch.where(valid, dot, torch.ones_like(dot))
    tangent = target - dot * u
    tangent_norm = tangent.norm(dim=-1, keepdim=True)
    basis = torch.nn.functional.one_hot(u.abs().argmin(-1), h.shape[-1]).to(dtype)
    fallback = basis - (basis * u).sum(-1, keepdim=True) * u
    fallback = fallback / fallback.norm(dim=-1, keepdim=True).clamp_min(eps)
    tangent_unit = torch.where(tangent_norm > eps, tangent / tangent_norm.clamp_min(eps), fallback)
    alpha_val = alpha.to(device=hidden.device, dtype=dtype) if is_tensor_alpha else alpha
    angle = torch.atan2(tangent_norm, dot) * alpha_val
    rotated = (angle.cos() * u + angle.sin() * tangent_unit) * hn
    rotated = rotated * hn / rotated.norm(dim=-1, keepdim=True).clamp_min(eps)
    unchanged = ~valid | ((tangent_norm <= eps) & (dot >= 0))
    if is_tensor_alpha:
        unchanged = unchanged | (alpha_val <= 0)
    return torch.where(unchanged, h, rotated).to(hidden.dtype)


def transform(hidden, vector, strength=1.0, operator="additive"):
    validate_operator(operator, strength)
    if strength == 0:
        return hidden
    if operator == "spherical_contraction":
        return spherical_contraction(hidden, vector, strength)
    if operator == "slerp":
        return slerp(hidden, vector, strength)
    return hidden + vector.to(hidden) * strength
