# Optimized Heterogeneous Nonlinear Attention Heads
# Packed projections + batched ops (no Python loop over heads)
#
# Key optimizations vs heterogeneous_attention.py:
# 1. Single packed Q/K/V projection (one matmul, not H separate ones)
# 2. Kernel applied per-head via reshape+vectorized ops (no Python loop)
# 3. Batched scaled_dot_product_attention across all heads simultaneously
# 4. Compatible with torch.compile

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class HeterogeneousMultiheadAttentionFast(nn.Module):
    """Fast heterogeneous multi-head attention with packed projections.

    Uses a single packed in_proj for Q/K/V (like nn.MultiheadAttention),
    then applies per-head kernel functions on the reshaped head tensors.
    All head computations are batched — no Python for-loop.

    Args:
        d_model: Total model dimension
        num_heads: Number of attention heads
        kernel_config: List of (sigma_Q_mode, sigma_K_mode) per head
        kernel_inits: List of (q_init_dict, k_init_dict) for learnable kernels
        temp_inits: List of initial temperature values per head
    """
    def __init__(self, d_model, num_heads, kernel_config=None, kernel_inits=None,
                 temp_inits=None, two_layer_qk=False):
        super().__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.two_layer_qk = two_layer_qk

        if kernel_config is None:
            kernel_config = [("identity", "identity")] * num_heads
        assert len(kernel_config) == num_heads
        self.kernel_config = kernel_config

        if kernel_inits is None:
            kernel_inits = [({}, {})] * num_heads

        # Packed projections — single matmul for all heads (like nn.MHA)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # Optional second per-head linear after kernel application
        # Shape (H, D, D) — applied via einsum on (B, H, L, D)
        if two_layer_qk:
            self.q_proj2_weight = nn.Parameter(torch.empty(num_heads, self.head_dim, self.head_dim))
            self.q_proj2_bias = nn.Parameter(torch.zeros(num_heads, 1, self.head_dim))
            self.k_proj2_weight = nn.Parameter(torch.empty(num_heads, self.head_dim, self.head_dim))
            self.k_proj2_bias = nn.Parameter(torch.zeros(num_heads, 1, self.head_dim))
            nn.init.xavier_uniform_(self.q_proj2_weight)
            nn.init.xavier_uniform_(self.k_proj2_weight)

        # Per-head temperatures as a single parameter tensor
        if temp_inits is None:
            temp_inits = []
            for kc in kernel_config:
                if kc[0] == "square" or kc[1] == "square":
                    temp_inits.append(0.15)
                else:
                    temp_inits.append(math.sqrt(float(self.head_dim)))
        # Shape: (num_heads, 1, 1) for broadcasting with (B*H, L, L) scores
        self.temperatures = nn.Parameter(
            torch.tensor(temp_inits, dtype=torch.float32).view(num_heads, 1, 1)
        )

        # Precompute kernel type masks for vectorized application
        # Group heads by kernel type for batch processing
        self._q_modes = [kc[0] for kc in kernel_config]
        self._k_modes = [kc[1] for kc in kernel_config]

        # Learnable kernel params — stored as tensors for vectorized ops
        # For heads that aren't learnable, these won't be used
        q_alphas, q_betas, q_gammas = [], [], []
        k_alphas, k_betas, k_gammas = [], [], []
        for h, kc in enumerate(kernel_config):
            qi = kernel_inits[h][0] if h < len(kernel_inits) else {}
            ki = kernel_inits[h][1] if h < len(kernel_inits) else {}
            q_alphas.append(qi.get("init_alpha", 1.0))
            q_betas.append(qi.get("init_beta", 0.0))
            q_gammas.append(qi.get("init_gamma", 0.0))
            k_alphas.append(ki.get("init_alpha", 1.0))
            k_betas.append(ki.get("init_beta", 0.0))
            k_gammas.append(ki.get("init_gamma", 0.0))

        # Only create learnable params if any head uses learnable kernel
        has_learnable_q = any(m == "learnable" for m in self._q_modes)
        has_learnable_k = any(m == "learnable" for m in self._k_modes)

        if has_learnable_q:
            self.q_alpha = nn.Parameter(torch.tensor(q_alphas).view(1, num_heads, 1, 1))
            self.q_beta = nn.Parameter(torch.tensor(q_betas).view(1, num_heads, 1, 1))
            self.q_gamma = nn.Parameter(torch.tensor(q_gammas).view(1, num_heads, 1, 1))
        if has_learnable_k:
            self.k_alpha = nn.Parameter(torch.tensor(k_alphas).view(1, num_heads, 1, 1))
            self.k_beta = nn.Parameter(torch.tensor(k_betas).view(1, num_heads, 1, 1))
            self.k_gamma = nn.Parameter(torch.tensor(k_gammas).view(1, num_heads, 1, 1))

        # Pre-build per-head kernel application function
        self._q_kernel_fn = self._build_kernel_fn(self._q_modes, "q")
        self._k_kernel_fn = self._build_kernel_fn(self._k_modes, "k")

    def _build_kernel_fn(self, modes, qk):
        """Build a vectorized kernel function for all heads."""
        # If all heads use the same kernel, we can apply it in one shot
        unique_modes = set(modes)

        if unique_modes == {"identity"}:
            return lambda x: x
        elif unique_modes == {"relu"}:
            return lambda x: F.relu(x)
        elif unique_modes == {"square"}:
            return lambda x: x * x
        elif unique_modes == {"tanh"}:
            return lambda x: torch.tanh(x)
        elif unique_modes == {"learnable"}:
            if qk == "q":
                return lambda x: self.q_alpha * x + self.q_beta * F.relu(x) + self.q_gamma * x * x
            else:
                return lambda x: self.k_alpha * x + self.k_beta * F.relu(x) + self.k_gamma * x * x
        else:
            # Heterogeneous — apply per-head via masking
            # This is slower than homogeneous but still avoids Python loop
            return self._make_hetero_kernel(modes, qk)

    def _make_hetero_kernel(self, modes, qk):
        """Create a heterogeneous kernel that applies different functions per head."""
        # Register index tensors for each kernel type
        identity_heads = [h for h, m in enumerate(modes) if m == "identity"]
        relu_heads = [h for h, m in enumerate(modes) if m == "relu"]
        square_heads = [h for h, m in enumerate(modes) if m == "square"]
        tanh_heads = [h for h, m in enumerate(modes) if m == "tanh"]
        learnable_heads = [h for h, m in enumerate(modes) if m == "learnable"]

        def hetero_kernel(x):
            # x shape: (B, H, L, D)
            out = torch.zeros_like(x)
            if identity_heads:
                out[:, identity_heads] = x[:, identity_heads]
            if relu_heads:
                out[:, relu_heads] = F.relu(x[:, relu_heads])
            if square_heads:
                sq = x[:, square_heads]
                out[:, square_heads] = sq * sq
            if tanh_heads:
                out[:, tanh_heads] = torch.tanh(x[:, tanh_heads])
            if learnable_heads:
                lx = x[:, learnable_heads]
                if qk == "q":
                    alpha = self.q_alpha[:, learnable_heads]
                    beta = self.q_beta[:, learnable_heads]
                    gamma = self.q_gamma[:, learnable_heads]
                else:
                    alpha = self.k_alpha[:, learnable_heads]
                    beta = self.k_beta[:, learnable_heads]
                    gamma = self.k_gamma[:, learnable_heads]
                out[:, learnable_heads] = alpha * lx + beta * F.relu(lx) + gamma * lx * lx
            return out
        return hetero_kernel

    def forward(self, query, key, value):
        """
        Args:
            query: (B, L_q, d_model)
            key:   (B, L_k, d_model)
            value: (B, L_k, d_model)
        Returns:
            output: (B, L_q, d_model)
            attn_weights: (B, H, L_q, L_k) — all heads stacked
        """
        B, L_q, _ = query.shape
        _, L_k, _ = key.shape
        H, D = self.num_heads, self.head_dim

        # Packed projection + reshape to (B, H, L, D)
        Q = self.q_proj(query).view(B, L_q, H, D).transpose(1, 2)  # (B, H, L_q, D)
        K = self.k_proj(key).view(B, L_k, H, D).transpose(1, 2)    # (B, H, L_k, D)
        V = self.v_proj(value).view(B, L_k, H, D).transpose(1, 2)  # (B, H, L_k, D)

        # Apply per-head kernels (vectorized, no Python loop)
        Q = self._q_kernel_fn(Q)
        K = self._k_kernel_fn(K)

        # Optional second per-head linear after kernel (two-layer Q/K)
        if self.two_layer_qk:
            Q = torch.einsum('bhld,hde->bhle', Q, self.q_proj2_weight) + self.q_proj2_bias
            K = torch.einsum('bhld,hde->bhle', K, self.k_proj2_weight) + self.k_proj2_bias

        # Scaled dot-product attention with per-head temperature
        # temperatures: (H, 1, 1), broadcasts with (B, H, L_q, L_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.temperatures  # (B, H, L_q, L_k)
        attn_w = F.softmax(scores, dim=-1)
        out = torch.matmul(attn_w, V)  # (B, H, L_q, D)

        # Reshape and project
        out = out.transpose(1, 2).contiguous().view(B, L_q, self.d_model)  # (B, L_q, d_model)
        output = self.out_proj(out)

        return output, attn_w

    def get_kernel_params(self):
        """Return learnable kernel parameters for logging."""
        params = {}
        for h in range(self.num_heads):
            q_mode = self.kernel_config[h][0]
            k_mode = self.kernel_config[h][1]
            info = {"q_kernel": q_mode, "k_kernel": k_mode,
                    "temperature": self.temperatures[h, 0, 0].item()}
            if q_mode == "learnable" and hasattr(self, "q_alpha"):
                info["q_alpha"] = self.q_alpha[0, h, 0, 0].item()
                info["q_beta"] = self.q_beta[0, h, 0, 0].item()
                info["q_gamma"] = self.q_gamma[0, h, 0, 0].item()
            if k_mode == "learnable" and hasattr(self, "k_alpha"):
                info["k_alpha"] = self.k_alpha[0, h, 0, 0].item()
                info["k_beta"] = self.k_beta[0, h, 0, 0].item()
                info["k_gamma"] = self.k_gamma[0, h, 0, 0].item()
            params[f"head_{h}"] = info
        return params
