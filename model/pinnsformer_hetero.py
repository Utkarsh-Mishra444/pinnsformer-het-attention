# PINNsformer with Heterogeneous Nonlinear Attention Heads
# Replaces nn.MultiheadAttention with HeterogeneousMultiheadAttention
# while keeping all other components (WaveAct, FeedForward, etc.) identical.

import torch
import torch.nn as nn

from util import get_clones
from model.heterogeneous_attention import HeterogeneousMultiheadAttention


class WaveAct(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = nn.Parameter(torch.ones(1), requires_grad=True)
        self.w2 = nn.Parameter(torch.ones(1), requires_grad=True)

    def forward(self, x):
        return self.w1 * torch.sin(x) + self.w2 * torch.cos(x)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=256):
        super().__init__()
        self.linear = nn.Sequential(
            nn.Linear(d_model, d_ff),
            WaveAct(),
            nn.Linear(d_ff, d_ff),
            WaveAct(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.linear(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, heads, kernel_config, kernel_inits=None, temp_inits=None):
        super().__init__()
        self.attn = HeterogeneousMultiheadAttention(d_model, heads, kernel_config, kernel_inits, temp_inits)
        self.ff = FeedForward(d_model)
        self.act1 = WaveAct()
        self.act2 = WaveAct()

    def forward(self, x):
        x2 = self.act1(x)
        x = x + self.attn(x2, x2, x2)[0]
        x2 = self.act2(x)
        x = x + self.ff(x2)
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, heads, kernel_config, kernel_inits=None, temp_inits=None):
        super().__init__()
        self.attn = HeterogeneousMultiheadAttention(d_model, heads, kernel_config, kernel_inits, temp_inits)
        self.ff = FeedForward(d_model)
        self.act1 = WaveAct()
        self.act2 = WaveAct()

    def forward(self, x, e_outputs):
        x2 = self.act1(x)
        x = x + self.attn(x2, e_outputs, e_outputs)[0]
        x2 = self.act2(x)
        x = x + self.ff(x2)
        return x


class Encoder(nn.Module):
    def __init__(self, d_model, N, heads, kernel_config, kernel_inits=None, temp_inits=None):
        super().__init__()
        self.N = N
        self.layers = get_clones(EncoderLayer(d_model, heads, kernel_config, kernel_inits, temp_inits), N)
        self.act = WaveAct()

    def forward(self, x):
        for i in range(self.N):
            x = self.layers[i](x)
        return self.act(x)


class Decoder(nn.Module):
    def __init__(self, d_model, N, heads, kernel_config, kernel_inits=None, temp_inits=None):
        super().__init__()
        self.N = N
        self.layers = get_clones(DecoderLayer(d_model, heads, kernel_config, kernel_inits, temp_inits), N)
        self.act = WaveAct()

    def forward(self, x, e_outputs):
        for i in range(self.N):
            x = self.layers[i](x, e_outputs)
        return self.act(x)


class PINNsformerHetero(nn.Module):
    """PINNsFormer with heterogeneous nonlinear attention heads.

    Args:
        d_out: Output dimension (1 for scalar PDEs)
        d_model: Model dimension (default 32)
        d_hidden: Hidden dimension for output MLP (default 512)
        N: Number of encoder/decoder layers (default 1)
        heads: Number of attention heads (default 4)
        kernel_config: List of (sigma_Q, sigma_K) per head.
                       If None, defaults to all-identity (equivalent to original PINNsFormer).
    """
    def __init__(self, d_out, d_model, d_hidden, N, heads, kernel_config=None, kernel_inits=None, temp_inits=None):
        super().__init__()

        if kernel_config is None:
            kernel_config = [("identity", "identity")] * heads

        self.kernel_config = kernel_config
        self.kernel_inits = kernel_inits
        self.temp_inits = temp_inits
        self.linear_emb = nn.Linear(2, d_model)
        self.encoder = Encoder(d_model, N, heads, kernel_config, kernel_inits, temp_inits)
        self.decoder = Decoder(d_model, N, heads, kernel_config, kernel_inits, temp_inits)
        self.linear_out = nn.Sequential(
            nn.Linear(d_model, d_hidden),
            WaveAct(),
            nn.Linear(d_hidden, d_hidden),
            WaveAct(),
            nn.Linear(d_hidden, d_out),
        )

    def forward(self, x, t):
        src = torch.cat((x, t), dim=-1)
        src = self.linear_emb(src)
        e_outputs = self.encoder(src)
        d_output = self.decoder(src, e_outputs)
        output = self.linear_out(d_output)
        return output

    def get_attention_weights(self, x, t):
        """Forward pass that also returns per-head attention weights."""
        src = torch.cat((x, t), dim=-1)
        src = self.linear_emb(src)

        # Manually step through to capture attention weights
        enc_attn_weights = []
        dec_attn_weights = []

        # Encoder
        ex = src
        for layer in self.encoder.layers:
            x2 = layer.act1(ex)
            attn_out, attn_w = layer.attn(x2, x2, x2)
            ex = ex + attn_out
            x2 = layer.act2(ex)
            ex = ex + layer.ff(x2)
            enc_attn_weights.append(attn_w)
        ex = self.encoder.act(ex)

        # Decoder
        dx = src
        for layer in self.decoder.layers:
            x2 = layer.act1(dx)
            attn_out, attn_w = layer.attn(x2, ex, ex)
            dx = dx + attn_out
            x2 = layer.act2(dx)
            dx = dx + layer.ff(x2)
            dec_attn_weights.append(attn_w)
        dx = self.decoder.act(dx)

        output = self.linear_out(dx)
        return output, enc_attn_weights, dec_attn_weights

    def get_kernel_params(self):
        """Collect kernel parameters from all attention layers."""
        params = {"encoder": [], "decoder": []}
        for layer in self.encoder.layers:
            params["encoder"].append(layer.attn.get_kernel_params())
        for layer in self.decoder.layers:
            params["decoder"].append(layer.attn.get_kernel_params())
        return params

    def zero_attn_biases(self):
        """Zero all Q/K/V biases across every attention layer. Call AFTER
        `model.apply(init_weights)`. Fixes the bias-init mismatch with
        `nn.MultiheadAttention`'s default `in_proj_bias=0` (Insight #27).
        Without this call, silently broken convection."""
        for layer in self.encoder.layers:
            layer.attn.zero_qkv_biases()
        for layer in self.decoder.layers:
            layer.attn.zero_qkv_biases()
