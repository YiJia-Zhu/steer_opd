"""EasySteer general plugin: register the project's Slerp tensor algorithm.

The fork's registry and authoring capabilities both need the same name.
Use split mode: this plugin does not claim a full-graph Slerp kernel.
"""

from steer_opd.operators import (
    slerp,
    spherical_contraction,
    spherical_vmf_lda_axis,
    spherical_vmf_lda_proj_axis,
    spherical_vmf_lda_proto,
    validate_operator,
)


ALGORITHM = "steer_opd_slerp"
NORM_ADD_ALGORITHM = "steer_opd_norm_add"
DEFICIT_SLERP_ALGORITHM = "steer_opd_deficit_slerp"
UNIT_DEFICIT_SLERP_ALGORITHM = "steer_opd_unit_deficit_slerp"
BRIDGE_DEFICIT_SLERP_ALGORITHM = "steer_opd_bridge_deficit_slerp"
BRIDGE2_DEFICIT_SLERP_ALGORITHM = "steer_opd_bridge2_deficit_slerp"
SPHERICAL_VMF_PROTO_ALGORITHM = "steer_opd_spherical_vmf_proto"
SPHERICAL_CONTRACTION_ALGORITHM = "steer_opd_spherical_contraction"
SPHERICAL_VMF_AXIS_ALGORITHM = "steer_opd_spherical_vmf_axis"
SPHERICAL_VMF_SOFT_AXIS_ALGORITHM = "steer_opd_spherical_vmf_soft_axis"
SPHERICAL_VMF_LDA_AXIS_ALGORITHM = "steer_opd_spherical_vmf_lda_axis"
SPHERICAL_VMF_LDA_PROJ_AXIS_ALGORITHM = "steer_opd_spherical_vmf_lda_proj_axis"
SPHERICAL_VMF_LDA_PROTO_ALGORITHM = "steer_opd_spherical_vmf_lda_proto"


def register():
    """Called by vLLM's general-plugin loader in parent and worker processes."""
    try:
        from vllm.model_hooks.steering.algorithms.base import BaseSteerVectorAlgorithm
        from vllm.model_hooks.steering.algorithms.registry import ALGORITHM_REGISTRY
        from vllm.model_hooks.steering.capabilities import ALGORITHM_CAPABILITIES, AlgorithmCapabilities
    except ImportError:
        return False  # Upstream vLLM and the old EasySteer API are not this fork.
    if ALGORITHM in ALGORITHM_REGISTRY:
        if not getattr(ALGORITHM_REGISTRY[ALGORITHM], "_steer_opd_slerp", False):
            raise RuntimeError("A different plugin already owns the project Slerp algorithm name")
    else:
        class SlerpAlgorithm(BaseSteerVectorAlgorithm):
            graph_family = None
            _steer_opd_slerp = True

            def set_payload(self, payload, scale_factor=1.0):
                validate_operator("slerp", float(scale_factor))
                if payload is None:
                    raise ValueError("Slerp needs a direction payload")
                # Scaling v would disappear during unit normalization. Scale is
                # the interpolation angle fraction, kept separately from v.
                self.payload = payload
                self.alpha = float(scale_factor)

            def _transform(self, hidden_state, params):
                return slerp(hidden_state, params, self.alpha)

        ALGORITHM_REGISTRY[ALGORITHM] = SlerpAlgorithm
        ALGORITHM_CAPABILITIES[ALGORITHM] = AlgorithmCapabilities("direction", "none")

    if NORM_ADD_ALGORITHM in ALGORITHM_REGISTRY:
        if not getattr(ALGORITHM_REGISTRY[NORM_ADD_ALGORITHM], "_steer_opd_norm_add", False):
            raise RuntimeError("A different plugin already owns the project NormAdd algorithm name")
    else:
        class NormAddAlgorithm(BaseSteerVectorAlgorithm):
            graph_family = None
            _steer_opd_norm_add = True

            def set_payload(self, payload, scale_factor=1.0):
                validate_operator("additive", float(scale_factor))
                if payload is None:
                    raise ValueError("NormAdd needs a direction payload")
                self.payload = payload
                self.alpha = float(scale_factor)

            def _transform(self, hidden_state, params):
                if self.alpha == 0:
                    return hidden_state
                values = hidden_state.float()
                return (values + (self.alpha * values.norm(dim=-1, keepdim=True)) * params.to(values)).to(hidden_state.dtype)

        ALGORITHM_REGISTRY[NORM_ADD_ALGORITHM] = NormAddAlgorithm
        ALGORITHM_CAPABILITIES[NORM_ADD_ALGORITHM] = AlgorithmCapabilities("direction", "none")

    if DEFICIT_SLERP_ALGORITHM in ALGORITHM_REGISTRY:
        if not getattr(ALGORITHM_REGISTRY[DEFICIT_SLERP_ALGORITHM], "_steer_opd_deficit_slerp", False):
            raise RuntimeError("A different plugin already owns the project DeficitSlerp algorithm name")
    else:
        import torch

        class DeficitSlerpAlgorithm(BaseSteerVectorAlgorithm):
            graph_family = None
            _steer_opd_deficit_slerp = True

            def set_payload(self, payload, scale_factor=1.0):
                validate_operator("slerp", float(scale_factor))
                if not isinstance(payload, dict) or "h1" not in payload or "h2" not in payload:
                    raise ValueError("DeficitSlerp needs a ConceptPair payload with h1 (mu_T) and h2 (mu_S)")
                self.payload = payload
                self.alpha = float(scale_factor)

            def _transform(self, hidden_state, params):
                if self.alpha == 0:
                    return hidden_state
                dtype = torch.float64 if hidden_state.dtype == torch.float64 else torch.float32
                h = hidden_state.to(dtype)
                mu_t = params["h1"].to(device=h.device, dtype=dtype)
                mu_s = params["h2"].to(device=h.device, dtype=dtype)
                diff = mu_s - mu_t
                norm_d = diff.norm()
                if not torch.isfinite(norm_d) or float(norm_d) < 1e-8:
                    return hidden_state
                v = diff / norm_d
                deficit = ((mu_s - h) * v).sum(dim=-1, keepdim=True) / norm_d
                alpha_t = deficit.clamp(0.0, 1.0) * self.alpha
                return slerp(hidden_state, v, alpha_t)

        ALGORITHM_REGISTRY[DEFICIT_SLERP_ALGORITHM] = DeficitSlerpAlgorithm
        ALGORITHM_CAPABILITIES[DEFICIT_SLERP_ALGORITHM] = AlgorithmCapabilities("concept_pair", "none")

    def _register_unit_deficit(algo_name, marker_attr, mode):
        if algo_name in ALGORITHM_REGISTRY:
            if not getattr(ALGORITHM_REGISTRY[algo_name], marker_attr, False):
                raise RuntimeError(f"A different plugin already owns {algo_name}")
            return
        import torch

        class _UnitSphereDeficitSlerp(BaseSteerVectorAlgorithm):
            graph_family = None

            def set_payload(self, payload, scale_factor=1.0):
                validate_operator("slerp", float(scale_factor))
                if not isinstance(payload, dict) or "h1" not in payload or "h2" not in payload:
                    raise ValueError(f"{algo_name} needs a ConceptPair payload with h1 (mu_T) and h2 (mu_S)")
                self.payload = payload
                self.alpha = float(scale_factor)

            def _transform(self, hidden_state, params):
                if self.alpha == 0:
                    return hidden_state
                dtype = torch.float64 if hidden_state.dtype == torch.float64 else torch.float32
                h = hidden_state.to(dtype)
                mu_t = params["h1"].to(device=h.device, dtype=dtype)
                mu_s = params["h2"].to(device=h.device, dtype=dtype)
                eps = torch.finfo(dtype).eps
                u_h = h / h.norm(dim=-1, keepdim=True).clamp_min(eps)
                u_t = mu_t / mu_t.norm().clamp_min(eps)
                u_s = mu_s / mu_s.norm().clamp_min(eps)
                diff_u = u_s - u_t
                norm_du = diff_u.norm()
                if not torch.isfinite(norm_du) or float(norm_du) < 1e-8:
                    return hidden_state
                v_u = diff_u / norm_du
                z = ((u_s - u_h) * v_u).sum(dim=-1, keepdim=True) / norm_du
                if mode == "clamp":
                    w = z.clamp(0.0, 1.0)
                else:
                    z_pos = z.clamp_min(0.0)
                    w = (2.0 * z_pos) / (1.0 + z_pos * z_pos)
                    if mode == "bridge2":
                        w = w * w
                alpha_t = (w * self.alpha).clamp(0.0, 1.0)
                return slerp(hidden_state, v_u, alpha_t)

        setattr(_UnitSphereDeficitSlerp, marker_attr, True)
        ALGORITHM_REGISTRY[algo_name] = _UnitSphereDeficitSlerp
        ALGORITHM_CAPABILITIES[algo_name] = AlgorithmCapabilities("concept_pair", "none")

    _register_unit_deficit(UNIT_DEFICIT_SLERP_ALGORITHM, "_steer_opd_unit_deficit_slerp", "clamp")
    _register_unit_deficit(BRIDGE_DEFICIT_SLERP_ALGORITHM, "_steer_opd_bridge_deficit_slerp", "bridge")
    _register_unit_deficit(BRIDGE2_DEFICIT_SLERP_ALGORITHM, "_steer_opd_bridge2_deficit_slerp", "bridge2")

    def _register_spherical_vmf(algo_name, marker_attr, *, target_mode, gate_mode, kappa=30.0):
        """Spherical Steering (You et al., arXiv:2602.08169): vMF confidence gate + norm-preserving geodesic rotation.

        ConceptPair carries h1 = mu_T (undesired/source teacher prototype) and h2 = mu_S (desired/target student prototype).
        - target_mode='proto': paper-exact geodesic rotation toward unit prototype u_s.
        - target_mode='axis' : geodesic rotation along pure contrastive axis normalize(u_s - u_t) to avoid content collapse.
        - gate_mode='relu'   : w = relu(p_T - p_S) = relu(tanh(0.5 * kappa * (u_h.u_t - u_h.u_s))) in [0, 1].
        - gate_mode='soft'   : w = p_T = sigmoid(kappa * (u_h.u_t - u_h.u_s)) in (0, 1).
        """
        if algo_name in ALGORITHM_REGISTRY:
            if not getattr(ALGORITHM_REGISTRY[algo_name], marker_attr, False):
                raise RuntimeError(f"A different plugin already owns {algo_name}")
            return
        import torch

        class _SphericalVMFSteering(BaseSteerVectorAlgorithm):
            graph_family = None

            def set_payload(self, payload, scale_factor=1.0):
                validate_operator("slerp", float(scale_factor))
                if not isinstance(payload, dict) or "h1" not in payload or "h2" not in payload:
                    raise ValueError(f"{algo_name} needs a ConceptPair payload with h1 (mu_T) and h2 (mu_S)")
                self.payload = payload
                self.alpha = float(scale_factor)

            def _transform(self, hidden_state, params):
                if self.alpha == 0:
                    return hidden_state
                if target_mode == "lda_theta_proj_axis":
                    # V5.1: h1 = kappa * (u_t - u_s), h2 = theta * v_perp (||v_perp|| = 1).
                    return spherical_vmf_lda_proj_axis(hidden_state, params["h1"], params["h2"], self.alpha)
                dtype = torch.float64 if hidden_state.dtype == torch.float64 else torch.float32
                h = hidden_state.to(dtype)
                mu_t = params["h1"].to(device=h.device, dtype=dtype)
                mu_s = params["h2"].to(device=h.device, dtype=dtype)
                eps = torch.finfo(dtype).eps
                u_h = h / h.norm(dim=-1, keepdim=True).clamp_min(eps)
                u_t = mu_t / mu_t.norm().clamp_min(eps)
                u_s = mu_s / mu_s.norm().clamp_min(eps)
                diff_u = u_s - u_t
                norm_du = diff_u.norm()
                if not torch.isfinite(norm_du) or float(norm_du) < 1e-8:
                    return hidden_state
                if target_mode == "lda_theta_axis":
                    # Dynamic 1D-LDA kappa is carried by ||h1|| (with h1 = kappa * u_t, h2 = u_s).
                    dyn_kappa = float(mu_t.norm().item())
                    if not torch.isfinite(mu_t.norm()) or dyn_kappa <= 0.0:
                        return hidden_state
                    return spherical_vmf_lda_axis(hidden_state, mu_t, mu_s, self.alpha, kappa=dyn_kappa)
                if target_mode == "lda_proto":
                    # V6.1: Original Spherical Steering proto-SLERP with dynamic 1D-LDA kappa carried by ||h1||.
                    dyn_kappa = float(mu_t.norm().item())
                    if not torch.isfinite(mu_t.norm()) or dyn_kappa <= 0.0:
                        return hidden_state
                    return spherical_vmf_lda_proto(hidden_state, mu_t, mu_s, self.alpha, kappa=dyn_kappa)
                if target_mode == "contraction":
                    return spherical_contraction(hidden_state, diff_u, self.alpha)
                # Signed vMF log-odds: positive when h is closer to teacher prototype u_t than student prototype u_s.
                margin = (u_h * (u_t - u_s)).sum(dim=-1, keepdim=True)
                p_t = torch.sigmoid(float(kappa) * margin)
                if gate_mode == "relu":
                    w = (2.0 * p_t - 1.0).clamp_min(0.0)
                else:
                    w = p_t
                alpha_t = (w * self.alpha).clamp(0.0, 1.0)
                target = u_s if target_mode == "proto" else (diff_u / norm_du)
                return slerp(hidden_state, target, alpha_t)

        setattr(_SphericalVMFSteering, marker_attr, True)
        ALGORITHM_REGISTRY[algo_name] = _SphericalVMFSteering
        ALGORITHM_CAPABILITIES[algo_name] = AlgorithmCapabilities("concept_pair", "none")

    _register_spherical_vmf(
        SPHERICAL_VMF_PROTO_ALGORITHM, "_steer_opd_spherical_vmf_proto",
        target_mode="proto", gate_mode="relu", kappa=30.0,
    )
    _register_spherical_vmf(
        SPHERICAL_CONTRACTION_ALGORITHM, "_steer_opd_spherical_contraction",
        target_mode="contraction", gate_mode=None,
    )
    _register_spherical_vmf(
        SPHERICAL_VMF_AXIS_ALGORITHM, "_steer_opd_spherical_vmf_axis",
        target_mode="axis", gate_mode="relu", kappa=30.0,
    )
    _register_spherical_vmf(
        SPHERICAL_VMF_SOFT_AXIS_ALGORITHM, "_steer_opd_spherical_vmf_soft_axis",
        target_mode="axis", gate_mode="soft", kappa=30.0,
    )
    _register_spherical_vmf(
        SPHERICAL_VMF_LDA_AXIS_ALGORITHM, "_steer_opd_spherical_vmf_lda_axis",
        target_mode="lda_theta_axis", gate_mode="relu", kappa=None,
    )
    _register_spherical_vmf(
        SPHERICAL_VMF_LDA_PROJ_AXIS_ALGORITHM, "_steer_opd_spherical_vmf_lda_proj_axis",
        target_mode="lda_theta_proj_axis", gate_mode="relu", kappa=None,
    )
    _register_spherical_vmf(
        SPHERICAL_VMF_LDA_PROTO_ALGORITHM, "_steer_opd_spherical_vmf_lda_proto",
        target_mode="lda_proto", gate_mode="relu", kappa=None,
    )
    return True
