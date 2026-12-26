"""
RTOFT: restarted tangent orthogonal finetuning, block parameterization (RTOFT-B).

Between two restorations the adapted weight is W (I + S), where S is skew-symmetric and
block diagonal with blocks of size b. No orthogonal matrix is built in the forward pass:

    y = x (I + S)^T W^T = (x - x S) W^T.

The drift ||S||_2 is the square root of the orthogonality defect ||(I + S)^T (I + S) - I||_2.
It is read after every optimizer step. When it reaches the tolerance tau, every adapted
matrix is restored:

    W <- W polar(I + S),    S <- 0.

The optimizer state is left as it is.
"""
import types

import peft
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft.utils import _get_submodules
from tqdm import tqdm


def transpose(weight, fan_in_fan_out):
    return weight.T if fan_in_fan_out else weight


class RTOFTBlockLayer(nn.Module):
    """Holds S = blockdiag(S_1, ..., S_{d/b}). The trainable entries are the strict lower triangles."""

    def __init__(self, d_in, block_size=32):
        super().__init__()
        if block_size < 2 or d_in % block_size != 0:
            raise ValueError(f"block_size={block_size} must be at least 2 and divide d_in={d_in}")
        self.d_in = d_in
        self.block_size = block_size
        self.num_blocks = d_in // block_size
        n_lower = block_size * (block_size - 1) // 2
        self.s_params = nn.Parameter(torch.zeros(self.num_blocks, n_lower))

        # Row k has +1 at the k-th entry of the strict lower triangle and -1 at its transpose,
        # so s_params @ skew_basis is a stack of flattened skew-symmetric blocks.
        rows, cols = torch.tril_indices(block_size, block_size, -1)
        basis = torch.zeros(n_lower, block_size * block_size)
        k = torch.arange(n_lower)
        basis[k, rows * block_size + cols] = 1.0
        basis[k, cols * block_size + rows] = -1.0
        self.register_buffer("skew_basis", basis, persistent=False)

    def skew_blocks(self, dtype=None):
        """S as a tensor of shape (d/b, b, b)."""
        dtype = dtype or self.s_params.dtype
        s = self.s_params.to(dtype) @ self.skew_basis.to(dtype)
        return s.view(self.num_blocks, self.block_size, self.block_size)

    def forward(self, x):
        """x -> x (I + S)^T = x - x S."""
        xb = x.reshape(*x.shape[:-1], self.num_blocks, self.block_size)
        xs = torch.einsum("...nb,nbc->...nc", xb, self.skew_blocks(x.dtype))
        return x - xs.reshape(x.shape)


# ---------- the drift trigger ----------

def rtoft_modules(model):
    """Yield (name, module) for every linear layer that carries an RTOFT adapter."""
    for name, module in model.named_modules():
        if hasattr(module, "rtoft"):
            yield name, module


@torch.no_grad()
def drift_reaches(model, tau):
    """
    Return (reached, drift), where reached says whether max ||S_i||_2 >= tau over all blocks of all
    adapted matrices.

    A skew-symmetric block satisfies ||(S_i / tau)^16||_F >= (||S_i||_2 / tau)^16. A block whose left side
    is below one is therefore below the tolerance, and the exact norm is computed only for the others.
    If there are none, drift is None. The test costs four batched matrix products per step.
    """
    blocks = torch.cat([m.rtoft["default"].skew_blocks(torch.float32) for _, m in rtoft_modules(model)])
    power = blocks / tau
    for _ in range(4):
        power = power @ power
    candidates = blocks[~(torch.linalg.matrix_norm(power) < 1.0)]
    if candidates.shape[0] == 0:
        return False, None
    drift = float(torch.linalg.matrix_norm(candidates, ord=2).max())
    return drift >= tau, drift


@torch.no_grad()
def max_drift(model):
    """max ||S_i||_2 over all blocks of all adapted matrices."""
    return max(
        float(torch.linalg.matrix_norm(m.rtoft["default"].skew_blocks(torch.float32), ord=2).max())
        for _, m in rtoft_modules(model)
    )


# ---------- the restoration ----------

@torch.no_grad()
def restore_orthogonality(model):
    """
    W <- W polar(I + S) and S <- 0 for every adapted matrix. The polar factor and its product with the
    weight are computed in single precision, whatever the precision of the model.
    Returns the number of restored matrices.
    """
    count = 0
    for _, module in rtoft_modules(model):
        layer = module.rtoft["default"]
        n, b = layer.num_blocks, layer.block_size

        eye = torch.eye(b, device=layer.s_params.device, dtype=torch.float32)
        u, _, vh = torch.linalg.svd(eye + layer.skew_blocks(torch.float32))
        q = u @ vh  # orthogonal polar factor of every block

        w = transpose(module.weight.data, module.fan_in_fan_out)  # (d_out, d_in)
        w_new = torch.einsum("onb,nbc->onc", w.float().reshape(w.shape[0], n, b), q).reshape(w.shape)
        module.weight.data.copy_(transpose(w_new, module.fan_in_fan_out).to(module.weight.dtype))

        layer.s_params.zero_()
        count += 1
    return count


# ---------- saving and loading: a restoration changes W, so W is stored with S ----------

@torch.no_grad()
def rtoft_state(model):
    return {
        name: {
            "s_params": module.rtoft["default"].s_params.detach().cpu().clone(),
            "weight": module.weight.detach().cpu().clone(),
        }
        for name, module in rtoft_modules(model)
    }


@torch.no_grad()
def load_rtoft_state(model, state):
    names = {name for name, _ in rtoft_modules(model)}
    if names != set(state):
        raise KeyError("The saved RTOFT state does not match the adapted modules of this model.")
    for name, module in rtoft_modules(model):
        module.rtoft["default"].s_params.copy_(state[name]["s_params"])
        module.weight.data.copy_(state[name]["weight"])


# ---------- patches on the host layer (peft.tuners.lora.Linear) ----------

def forward_rtoft(self, x):
    previous_dtype = x.dtype
    weight = transpose(self.weight, self.fan_in_fan_out)
    if self.disable_adapters and getattr(self, "merged", False):
        self.unmerge()
    if not self.disable_adapters and not getattr(self, "merged", False):
        x = self.rtoft["default"](x.to(self.weight.dtype))
    return F.linear(x.to(self.weight.dtype), weight, bias=self.bias).to(previous_dtype)


def get_delta_weight_rtoft(self, adapter):
    """W (I + S) - W = W S, in the storage orientation of the host layer."""
    layer = self.rtoft[adapter]
    w = transpose(self.weight, self.fan_in_fan_out)
    wb = w.float().reshape(w.shape[0], layer.num_blocks, layer.block_size)
    ws = torch.einsum("onb,nbc->onc", wb, layer.skew_blocks(torch.float32)).reshape(w.shape)
    return transpose(ws, self.fan_in_fan_out).to(self.weight.dtype)


def create_and_insert_rtoft(model, peft_config, block_size=32):
    """
    Put an RTOFT adapter on every target linear layer. The target layers have been replaced by
    peft.tuners.lora.Linear, which only serves as a host. Its low-rank factors are frozen and unused.
    """
    assert not isinstance(peft_config.target_modules, str)
    keys = [k for k, _ in model.named_modules() if any(k.endswith(t) for t in peft_config.target_modules)]
    if not keys:
        raise ValueError(f"Target modules {peft_config.target_modules} not found in the base model.")

    print(f"Inserting RTOFT-B with block size {block_size}.")
    for key in tqdm(keys):
        _, target, _ = _get_submodules(model, key)
        if not isinstance(target, peft.tuners.lora.Linear):
            raise NotImplementedError("Only peft.tuners.lora.Linear targets are supported.")

        d_in = transpose(target.weight, target.fan_in_fan_out).shape[1]
        layer = RTOFTBlockLayer(d_in, block_size=block_size)
        target.rtoft = nn.ModuleDict({"default": layer.to(target.weight.device)})
        target.forward = types.MethodType(forward_rtoft, target)
        target.get_delta_weight = types.MethodType(get_delta_weight_rtoft, target)

        for factors in (target.lora_A, target.lora_B):
            factors["default"].weight.requires_grad = False
