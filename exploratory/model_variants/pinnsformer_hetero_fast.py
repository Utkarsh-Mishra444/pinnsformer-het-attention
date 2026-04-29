# Fast PINNsformer with packed heterogeneous attention
# Drop-in replacement for pinnsformer_hetero.py with batched ops

import torch
import torch.nn as nn
from util import get_clones
from model.heterogeneous_attention_fast import HeterogeneousMultiheadAttentionFast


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
            nn.Linear(d_model, d_ff), WaveAct(),
            nn.Linear(d_ff, d_ff), WaveAct(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.linear(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, heads, kernel_config, kernel_inits=None, temp_inits=None, two_layer_qk=False):
        super().__init__()
        self.attn = HeterogeneousMultiheadAttentionFast(d_model, heads, kernel_config, kernel_inits, temp_inits, two_layer_qk=two_layer_qk)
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
    def __init__(self, d_model, heads, kernel_config, kernel_inits=None, temp_inits=None, two_layer_qk=False):
        super().__init__()
        self.attn = HeterogeneousMultiheadAttentionFast(d_model, heads, kernel_config, kernel_inits, temp_inits, two_layer_qk=two_layer_qk)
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
    def __init__(self, d_model, N, heads, kernel_config, kernel_inits=None, temp_inits=None, two_layer_qk=False):
        super().__init__()
        self.N = N
        self.layers = get_clones(EncoderLayer(d_model, heads, kernel_config, kernel_inits, temp_inits, two_layer_qk=two_layer_qk), N)
        self.act = WaveAct()

    def forward(self, x):
        for i in range(self.N):
            x = self.layers[i](x)
        return self.act(x)


class Decoder(nn.Module):
    def __init__(self, d_model, N, heads, kernel_config, kernel_inits=None, temp_inits=None, two_layer_qk=False):
        super().__init__()
        self.N = N
        self.layers = get_clones(DecoderLayer(d_model, heads, kernel_config, kernel_inits, temp_inits, two_layer_qk=two_layer_qk), N)
        self.act = WaveAct()

    def forward(self, x, e_outputs):
        for i in range(self.N):
            x = self.layers[i](x, e_outputs)
        return self.act(x)


class PINNsformerHeteroFast(nn.Module):
    """Fast PINNsFormer with packed heterogeneous attention.

    Drop-in replacement for PINNsformerHetero — same API, batched internals.
    """
    def __init__(self, d_out, d_model, d_hidden, N, heads, kernel_config=None, kernel_inits=None, temp_inits=None, two_layer_qk=False):
        super().__init__()
        if kernel_config is None:
            kernel_config = [("identity", "identity")] * heads
        self.kernel_config = kernel_config
        self.linear_emb = nn.Linear(2, d_model)
        self.encoder = Encoder(d_model, N, heads, kernel_config, kernel_inits, temp_inits, two_layer_qk=two_layer_qk)
        self.decoder = Decoder(d_model, N, heads, kernel_config, kernel_inits, temp_inits, two_layer_qk=two_layer_qk)
        self.linear_out = nn.Sequential(
            nn.Linear(d_model, d_hidden), WaveAct(),
            nn.Linear(d_hidden, d_hidden), WaveAct(),
            nn.Linear(d_hidden, d_out),
        )

    def forward(self, x, t):
        src = torch.cat((x, t), dim=-1)
        src = self.linear_emb(src)
        e_outputs = self.encoder(src)
        d_output = self.decoder(src, e_outputs)
        return self.linear_out(d_output)

    def get_kernel_params(self):
        params = {"encoder": [], "decoder": []}
        for layer in self.encoder.layers:
            params["encoder"].append(layer.attn.get_kernel_params())
        for layer in self.decoder.layers:
            params["decoder"].append(layer.attn.get_kernel_params())
        return params
