# Heterogeneous Nonlinear Attention Heads
# Per-head kernel functions on Q/K before the dot product
#
# Paper: "Heterogeneous Nonlinear Attention Heads for Physics-Informed PDE Solvers"
# Authors: Utkarsh Mishra, Parth Shah (ECEN 744, Texas A&M)

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class KernelFunction(nn.Module):
    """Per-head nonlinear kernel applied to Q or K before dot product.

    Modes:
        identity: σ(z) = z  (recovers standard bilinear attention)
        relu:     σ(z) = ReLU(z)  (positive-only features)
        square:   σ(z) = z²  (polynomial kernel approximation)
        learnable: σ(z) = α·z + β·ReLU(z) + γ·z²  (learnable mix, init as identity)
    """
    def __init__(self, mode, head_dim, init_alpha=1.0, init_beta=0.0, init_gamma=0.0):
        super().__init__()
        self.mode = mode
        if mode == "learnable":
            self.alpha = nn.Parameter(torch.tensor(init_alpha))
            self.beta = nn.Parameter(torch.tensor(init_beta))
            self.gamma = nn.Parameter(torch.tensor(init_gamma))

    def forward(self, z):
        if self.mode == "identity":
            return z
        elif self.mode == "relu":
            return F.relu(z)
        elif self.mode == "square":
            return z * z
        elif self.mode == "tanh":
            return torch.tanh(z)
        elif self.mode == "learnable":
            return self.alpha * z + self.beta * F.relu(z) + self.gamma * z * z
        else:
            raise ValueError(f"Unknown kernel mode: {self.mode}")

    def extra_repr(self):
        if self.mode == "learnable":
            return f"mode={self.mode}, alpha={self.alpha.item():.3f}, beta={self.beta.item():.3f}, gamma={self.gamma.item():.3f}"
        return f"mode={self.mode}"


class HeterogeneousMultiheadAttention(nn.Module):
    """Multi-head attention with per-head nonlinear kernel functions on Q and K.

    Unlike nn.MultiheadAttention which packs all heads into one projection,
    this uses separate per-head W_Q, W_K, W_V so we can apply different
    kernel functions per head between projection and dot product.

    Args:
        d_model: Total model dimension
        num_heads: Number of attention heads
        kernel_config: List of (sigma_Q_mode, sigma_K_mode) per head
                       e.g. [("identity","identity"), ("relu","relu"), ...]
                       If None, defaults to all-identity (standard attention)
    """
    def __init__(self, d_model, num_heads, kernel_config=None, kernel_inits=None, temp_inits=None):
        super().__init__()
        assert d_model % num_heads == 0, f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5

        if kernel_config is None:
            kernel_config = [("identity", "identity")] * num_heads
        assert len(kernel_config) == num_heads

        # kernel_inits: list of (q_init_dict, k_init_dict) per head for learnable kernels
        # e.g. [({"init_alpha":0.9,"init_beta":0.1,"init_gamma":0.0}, ...), ...]
        if kernel_inits is None:
            kernel_inits = [({}, {})] * num_heads

        # Separate per-head projections.
        # Insight #27 fix: PyTorch's nn.MultiheadAttention defaults in_proj_bias
        # to zero, while nn.Linear defaults to uniform-small and gets re-init'd
        # to 0.01 by our paper-matching init_weights(). The mismatch silently
        # breaks convection. We zero Q/K/V biases here as a safe default so
        # downstream init_weights() that sets bias=0.01 on nn.Linear still
        # leaves this module matched to nn.MultiheadAttention. Callers can
        # override after construction if needed.
        self.q_projs = nn.ModuleList([nn.Linear(d_model, self.head_dim) for _ in range(num_heads)])
        self.k_projs = nn.ModuleList([nn.Linear(d_model, self.head_dim) for _ in range(num_heads)])
        self.v_projs = nn.ModuleList([nn.Linear(d_model, self.head_dim) for _ in range(num_heads)])

        # Per-head kernel functions (with optional init kwargs for learnable)
        self.q_kernels = nn.ModuleList([KernelFunction(kc[0], self.head_dim, **kernel_inits[h][0]) for h, kc in enumerate(kernel_config)])
        self.k_kernels = nn.ModuleList([KernelFunction(kc[1], self.head_dim, **kernel_inits[h][1]) for h, kc in enumerate(kernel_config)])

        # Output projection
        self.out_proj = nn.Linear(d_model, d_model)

        # Per-head learnable temperature (for stability with square kernel)
        if temp_inits is None:
            # Default: sqrt(head_dim) for identity/relu/learnable, 0.15 for square
            temp_inits = []
            for kc in kernel_config:
                if kc[0] == "square" or kc[1] == "square":
                    temp_inits.append(0.15)
                else:
                    temp_inits.append(math.sqrt(float(self.head_dim)))
        self.temperatures = nn.ParameterList([
            nn.Parameter(torch.tensor(float(t)))
            for t in temp_inits
        ])

        self.kernel_config = kernel_config

    def zero_qkv_biases(self):
        """Zero Q/K/V projection biases to match nn.MultiheadAttention's default
        `in_proj_bias=0` behavior. See Insight #27 in results/insights.md: a
        paper-matching `init_weights` (bias=0.01 on every nn.Linear) silently
        broke convection because nn.MHA's in_proj is not an nn.Linear and so
        defaults to zero bias. Call this method AFTER `model.apply(init_weights)`
        in any training script that uses this module."""
        for proj_list in (self.q_projs, self.k_projs, self.v_projs):
            for lin in proj_list:
                if lin.bias is not None:
                    lin.bias.data.zero_()

    def forward(self, query, key, value):
        """
        Args:
            query: (batch, seq_len_q, d_model)
            key:   (batch, seq_len_k, d_model)
            value: (batch, seq_len_k, d_model)

        Returns:
            output: (batch, seq_len_q, d_model)
            attn_weights: list of (batch, seq_len_q, seq_len_k) per head
        """
        heads_out = []
        attn_weights_all = []

        for h in range(self.num_heads):
            # Project
            Q_h = self.q_projs[h](query)   # (B, L_q, head_dim)
            K_h = self.k_projs[h](key)     # (B, L_k, head_dim)
            V_h = self.v_projs[h](value)   # (B, L_k, head_dim)

            # Apply per-head kernel functions
            Q_h = self.q_kernels[h](Q_h)
            K_h = self.k_kernels[h](K_h)

            # Scaled dot-product attention with per-head temperature
            scores = torch.bmm(Q_h, K_h.transpose(-2, -1)) / self.temperatures[h]
            attn_w = F.softmax(scores, dim=-1)
            head_out = torch.bmm(attn_w, V_h)

            heads_out.append(head_out)
            attn_weights_all.append(attn_w)

        # Concatenate and project
        concat = torch.cat(heads_out, dim=-1)  # (B, L_q, d_model)
        output = self.out_proj(concat)

        return output, attn_weights_all

    def get_kernel_params(self):
        """Return learnable kernel parameters for logging."""
        params = {}
        for h in range(self.num_heads):
            q_mode = self.kernel_config[h][0]
            k_mode = self.kernel_config[h][1]
            params[f"head_{h}"] = {
                "q_kernel": q_mode,
                "k_kernel": k_mode,
                "temperature": self.temperatures[h].item(),
            }
            if q_mode == "learnable":
                params[f"head_{h}"]["q_alpha"] = self.q_kernels[h].alpha.item()
                params[f"head_{h}"]["q_beta"] = self.q_kernels[h].beta.item()
                params[f"head_{h}"]["q_gamma"] = self.q_kernels[h].gamma.item()
            if k_mode == "learnable":
                params[f"head_{h}"]["k_alpha"] = self.k_kernels[h].alpha.item()
                params[f"head_{h}"]["k_beta"] = self.k_kernels[h].beta.item()
                params[f"head_{h}"]["k_gamma"] = self.k_kernels[h].gamma.item()
        return params
