import torch
import torch.nn as nn
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm


def extract_mlp(model, layer_idx):
    mlp = model.model.layers[layer_idx].mlp
    print(mlp)
    return mlp


def wrap_mlp_for_verification(mlp_module, seq_len=16, hidden_dim=1536, dtype=torch.float32):
    # casts the extracted submodule in place; model itself otherwise untouched
    mlp_module.to(dtype=dtype)
    device = next(mlp_module.parameters()).device
    dummy = torch.zeros(1, seq_len, hidden_dim, dtype=dtype, device=device)
    bounded = BoundedModule(mlp_module, dummy)
    return bounded, dummy


def verify_forward_match(mlp_module, bounded_module, test_input, rtol=1e-3, atol=1e-4):
    with torch.no_grad():
        out_unwrapped = mlp_module(test_input)
        out_wrapped = bounded_module(test_input)
    diff = (out_unwrapped - out_wrapped).abs()
    return {
        "max_abs_diff": diff.max().item(),
        "mean_abs_diff": diff.mean().item(),
        "match": torch.allclose(out_unwrapped, out_wrapped, rtol=rtol, atol=atol),
    }


class ProjMLPWrapper(nn.Module):
    def __init__(self, mlp, r_hat):
        super().__init__()
        self.mlp = mlp
        self.register_buffer("r_hat", r_hat)

    def forward(self, x):
        y = self.mlp(x)
        return (y * self.r_hat).sum(dim=-1)


class FusedProjWrapper(nn.Module):
    """alpha-CROWN-compatible variant of ProjMLPWrapper.

    Precomputes v = r_hat @ down_proj.weight so the BoundMul node
    (gate * up) connects directly to a constant-weighted sum rather than
    through a full down_proj layer. This gives auto_LiRPA a 1×8960
    C-matrix at the BoundMul instead of an 8960×8960 identity, avoiding
    the dense-matrix OOM that ProjMLPWrapper triggers.
    """
    def __init__(self, mlp, r_hat):
        super().__init__()
        self.gate_proj = mlp.gate_proj
        self.up_proj = mlp.up_proj
        self.act_fn = mlp.act_fn
        v = (r_hat @ mlp.down_proj.weight).detach()   # [intermediate_dim]
        self.register_buffer("v", v)
        if mlp.down_proj.bias is not None:
            b = (r_hat * mlp.down_proj.bias).sum().detach().reshape(1)
        else:
            b = torch.zeros(1, dtype=v.dtype, device=v.device)
        self.register_buffer("v_bias", b)

    def forward(self, x):
        gate = self.act_fn(self.gate_proj(x))   # [1, 1, intermediate]
        up = self.up_proj(x)                     # [1, 1, intermediate]
        swiglu = gate * up                       # BoundMul: both inputs perturbed
        return (swiglu * self.v).sum(dim=-1) + self.v_bias  # [1, 1]


def ablate_mlp_inplace(mlp_module, r_hat):
    W = mlp_module.down_proj.weight  # [hidden_dim, intermediate_dim]
    before = (r_hat @ W).abs().max().item()
    proj = r_hat.unsqueeze(0) @ W    # [1, intermediate_dim]
    W_new = W - r_hat.unsqueeze(1) @ proj
    mlp_module.down_proj.weight.data.copy_(W_new)
    after = (r_hat @ mlp_module.down_proj.weight).abs().max().item()
    print(f"max |r_hat @ down_proj| before={before:.6f}  after={after:.2e}")


def compute_projection_bounds(wrapper, x0, epsilon, method="CROWN"):
    bounded_model = BoundedModule(wrapper, x0)
    ptb = PerturbationLpNorm(norm=float("inf"), eps=epsilon)
    x_bounded = BoundedTensor(x0, ptb)
    lb, ub = bounded_model.compute_bounds(x=(x_bounded,), method=method)
    with torch.no_grad():
        unperturbed = wrapper(x0)
    unp_max = unperturbed.abs().max().item()
    width_max = (ub - lb).max().item()
    return {
        "epsilon": epsilon,
        "lb_min": lb.min().item(),
        "ub_max": ub.max().item(),
        "interval_max_width": width_max,
        "unperturbed_max": unp_max,
        "tightness_ratio": width_max / max(unp_max, 1e-9),
    }


def compute_projection_bounds_alpha(wrapper, x0, epsilon, num_iters=20):
    try:
        bounded_model = BoundedModule(wrapper, x0)
        ptb = PerturbationLpNorm(norm=float("inf"), eps=epsilon)
        x_bounded = BoundedTensor(x0, ptb)
        bounded_model.set_bound_opts({"optimize_bound_args": {
            "iteration": num_iters,
            "lr_alpha": 0.1,
            "early_stop_patience": 5,
        }})
        lb, ub = bounded_model.compute_bounds(x=(x_bounded,), method="alpha-CROWN")
    except Exception as e:
        raise RuntimeError(f"alpha-CROWN failed (check auto_LiRPA version): {e}") from e
    with torch.no_grad():
        unperturbed = wrapper(x0)
    unp_max = unperturbed.abs().max().item()
    width_max = (ub - lb).max().item()
    return {
        "epsilon": epsilon,
        "lb_min": lb.min().item(),
        "ub_max": ub.max().item(),
        "interval_max_width": width_max,
        "unperturbed_max": unp_max,
        "tightness_ratio": width_max / max(unp_max, 1e-9),
    }
