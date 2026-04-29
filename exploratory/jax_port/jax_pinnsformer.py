#!/usr/bin/env python3
"""
JAX/Flax reimplementation of PINNsFormer with Heterogeneous Nonlinear Attention.

A single self-contained file that runs on Google Colab (GPU or CPU).
Implements convection, Burgers, and Allen-Cahn PDEs with L-BFGS-B optimization
via scipy.optimize.minimize wrapping a fully jitted loss+grad function.

Architecture mirrors the PyTorch original:
  Input (x,t) -> linear embedding -> d_model=32
  Pseudo-sequence: expand single point to k=5 time steps
  Encoder: 1 layer self-attention + FeedForward (WaveAct activation)
  Decoder: 1 layer cross-attention + FeedForward (WaveAct activation)
  Output head: d_model -> d_hidden(512) -> d_hidden -> 1

Heterogeneous attention contribution:
  Per-head kernel functions sigma_h^Q, sigma_h^K applied to Q, K before dot product.
  Modes: identity, relu, square (z^2), learnable (alpha*z + beta*relu(z) + gamma*z^2)
  Per-head learnable temperature tau_h.

Key JAX advantages over PyTorch for PINNs:
  - jax.grad/jax.grad(jax.grad(...)) compiles PDE derivative chains into XLA
  - jax.vmap vectorizes per-point derivative computation with zero Python overhead
  - scipy L-BFGS-B wrapping jitted loss+grad is much faster than PyTorch LBFGS
  - Entire computation graph (forward + PDE residual + backward) compiled once

Colab setup (run in a cell before this script):
  !pip install jax[cuda12] flax scipy

Authors: Utkarsh Mishra, Parth Shah (ECEN 744, Texas A&M)
"""

# ============================================================
# Imports
# ============================================================
import os
import time
import json
import math
import functools
from typing import Any, List, Optional, Tuple, Sequence

import numpy as np

import jax
import jax.numpy as jnp
from jax import random, grad, jit, value_and_grad, vmap
from jax.flatten_util import ravel_pytree

import flax.linen as nn
from flax.core import freeze, unfreeze

from scipy.optimize import minimize
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator

import optax

# Enable float64 globally for PDE accuracy
jax.config.update("jax_enable_x64", True)

Array = jnp.ndarray

# ============================================================
# Configuration
# ============================================================
DEFAULT_CFG = dict(
    d_out=1,
    d_model=32,
    d_hidden=512,
    n_layers=1,
    num_heads=4,
    d_ff=256,
    num_step=5,       # pseudo-sequence length k
    step_dt=1e-4,     # time step Delta-t
)

# ============================================================
# WaveAct activation: learnable w1*sin(x) + w2*cos(x)
# ============================================================
class WaveAct(nn.Module):
    """Learnable sinusoidal activation: w1*sin(x) + w2*cos(x)."""

    @nn.compact
    def __call__(self, x: Array) -> Array:
        w1 = self.param('w1', nn.initializers.ones, (1,))
        w2 = self.param('w2', nn.initializers.ones, (1,))
        return w1 * jnp.sin(x) + w2 * jnp.cos(x)


# ============================================================
# Kernel functions for heterogeneous attention
# ============================================================
class KernelFunction(nn.Module):
    """Per-head nonlinear kernel applied to Q or K before dot product.

    Modes:
        identity:  sigma(z) = z                              (standard bilinear attention)
        relu:      sigma(z) = relu(z)                        (positive-only features)
        square:    sigma(z) = z^2                             (polynomial kernel approx)
        learnable: sigma(z) = alpha*z + beta*relu(z) + gamma*z^2  (learnable mix)
    """
    mode: str
    head_dim: int
    init_alpha: float = 1.0
    init_beta: float = 0.0
    init_gamma: float = 0.0

    @nn.compact
    def __call__(self, z: Array) -> Array:
        if self.mode == "identity":
            return z
        elif self.mode == "relu":
            return nn.relu(z)
        elif self.mode == "square":
            return z * z
        elif self.mode == "learnable":
            alpha = self.param('alpha', lambda rng: jnp.array(self.init_alpha))
            beta = self.param('beta', lambda rng: jnp.array(self.init_beta))
            gamma = self.param('gamma', lambda rng: jnp.array(self.init_gamma))
            return alpha * z + beta * nn.relu(z) + gamma * z * z
        else:
            raise ValueError(f"Unknown kernel mode: {self.mode}")


# ============================================================
# Heterogeneous Multi-Head Attention
# ============================================================
class HeterogeneousMultiheadAttention(nn.Module):
    """Multi-head attention with per-head nonlinear kernels on Q and K.

    Uses separate per-head projections (W_Q^h, W_K^h, W_V^h) so different
    kernel functions can be applied per head between projection and dot product.

    Attention score: e_ij^(h) = sigma_h^Q(Q_h)^T sigma_h^K(K_h) / tau_h

    Args:
        d_model: total model dimension
        num_heads: number of attention heads
        kernel_config: list of (sigma_Q_mode, sigma_K_mode) per head
        kernel_inits: list of (q_init_dict, k_init_dict) per head for learnable
        temp_inits: list of initial temperature values per head
    """
    d_model: int
    num_heads: int
    kernel_config: Sequence[Tuple[str, str]]
    kernel_inits: Optional[Sequence[Tuple[dict, dict]]] = None
    temp_inits: Optional[Sequence[float]] = None

    @nn.compact
    def __call__(self, query: Array, key: Array, value: Array) -> Array:
        """
        Args:
            query: (batch, seq_len_q, d_model)
            key:   (batch, seq_len_k, d_model)
            value: (batch, seq_len_k, d_model)
        Returns:
            output: (batch, seq_len_q, d_model)
        """
        assert self.d_model % self.num_heads == 0, \
            f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})"
        head_dim = self.d_model // self.num_heads

        kernel_inits = self.kernel_inits or [({}, {})] * self.num_heads

        # Compute default temperature inits
        if self.temp_inits is not None:
            _temp_inits = list(self.temp_inits)
        else:
            _temp_inits = []
            for kc in self.kernel_config:
                if kc[0] == "square" or kc[1] == "square":
                    _temp_inits.append(0.15)
                else:
                    _temp_inits.append(math.sqrt(float(head_dim)))

        heads_out = []

        for h in range(self.num_heads):
            # Per-head learnable temperature parameter
            tau_h = self.param(f'temperature_{h}',
                               lambda rng, idx=h: jnp.array(_temp_inits[idx]))

            # Per-head projections
            Q_h = nn.Dense(head_dim, name=f'q_proj_{h}')(query)   # (B, L_q, head_dim)
            K_h = nn.Dense(head_dim, name=f'k_proj_{h}')(key)     # (B, L_k, head_dim)
            V_h = nn.Dense(head_dim, name=f'v_proj_{h}')(value)   # (B, L_k, head_dim)

            # Per-head kernel function init kwargs
            q_kw = kernel_inits[h][0] if kernel_inits[h][0] else {}
            k_kw = kernel_inits[h][1] if kernel_inits[h][1] else {}
            kc = self.kernel_config[h]

            # Apply per-head kernel functions
            Q_h = KernelFunction(
                mode=kc[0], head_dim=head_dim,
                init_alpha=q_kw.get('init_alpha', 1.0),
                init_beta=q_kw.get('init_beta', 0.0),
                init_gamma=q_kw.get('init_gamma', 0.0),
                name=f'q_kernel_{h}'
            )(Q_h)
            K_h = KernelFunction(
                mode=kc[1], head_dim=head_dim,
                init_alpha=k_kw.get('init_alpha', 1.0),
                init_beta=k_kw.get('init_beta', 0.0),
                init_gamma=k_kw.get('init_gamma', 0.0),
                name=f'k_kernel_{h}'
            )(K_h)

            # Scaled dot-product attention with per-head temperature
            # scores: (B, L_q, L_k)
            scores = jnp.matmul(Q_h, jnp.swapaxes(K_h, -2, -1)) / tau_h
            attn_w = jax.nn.softmax(scores, axis=-1)
            head_out = jnp.matmul(attn_w, V_h)  # (B, L_q, head_dim)

            heads_out.append(head_out)

        # Concatenate heads and project
        concat = jnp.concatenate(heads_out, axis=-1)  # (B, L_q, d_model)
        output = nn.Dense(self.d_model, name='out_proj')(concat)
        return output


# ============================================================
# FeedForward with WaveAct
# ============================================================
class FeedForward(nn.Module):
    """Two-hidden-layer feedforward with WaveAct activations."""
    d_model: int
    d_ff: int = 256

    @nn.compact
    def __call__(self, x: Array) -> Array:
        x = nn.Dense(self.d_ff, name='fc1')(x)
        x = WaveAct(name='act1')(x)
        x = nn.Dense(self.d_ff, name='fc2')(x)
        x = WaveAct(name='act2')(x)
        x = nn.Dense(self.d_model, name='fc3')(x)
        return x


# ============================================================
# Encoder / Decoder layers
# ============================================================
class EncoderLayer(nn.Module):
    """Pre-WaveAct residual encoder layer: self-attention + feedforward."""
    d_model: int
    num_heads: int
    d_ff: int
    kernel_config: Sequence[Tuple[str, str]]
    kernel_inits: Optional[Sequence[Tuple[dict, dict]]] = None
    temp_inits: Optional[Sequence[float]] = None

    @nn.compact
    def __call__(self, x: Array) -> Array:
        x2 = WaveAct(name='pre_attn_act')(x)
        attn_out = HeterogeneousMultiheadAttention(
            d_model=self.d_model, num_heads=self.num_heads,
            kernel_config=self.kernel_config,
            kernel_inits=self.kernel_inits,
            temp_inits=self.temp_inits,
            name='self_attn'
        )(x2, x2, x2)
        x = x + attn_out
        x2 = WaveAct(name='pre_ff_act')(x)
        x = x + FeedForward(d_model=self.d_model, d_ff=self.d_ff, name='ff')(x2)
        return x


class DecoderLayer(nn.Module):
    """Pre-WaveAct residual decoder layer: cross-attention + feedforward."""
    d_model: int
    num_heads: int
    d_ff: int
    kernel_config: Sequence[Tuple[str, str]]
    kernel_inits: Optional[Sequence[Tuple[dict, dict]]] = None
    temp_inits: Optional[Sequence[float]] = None

    @nn.compact
    def __call__(self, x: Array, e_outputs: Array) -> Array:
        x2 = WaveAct(name='pre_attn_act')(x)
        attn_out = HeterogeneousMultiheadAttention(
            d_model=self.d_model, num_heads=self.num_heads,
            kernel_config=self.kernel_config,
            kernel_inits=self.kernel_inits,
            temp_inits=self.temp_inits,
            name='cross_attn'
        )(x2, e_outputs, e_outputs)
        x = x + attn_out
        x2 = WaveAct(name='pre_ff_act')(x)
        x = x + FeedForward(d_model=self.d_model, d_ff=self.d_ff, name='ff')(x2)
        return x


# ============================================================
# Full Model: PINNsFormerHeteroJAX
# ============================================================
class PINNsFormerHeteroJAX(nn.Module):
    """PINNsFormer with heterogeneous nonlinear attention heads (JAX/Flax).

    Args:
        d_out: output dimension (1 for scalar PDEs)
        d_model: model embedding dimension (default 32)
        d_hidden: hidden dimension for output MLP (default 512)
        d_ff: feedforward hidden dimension inside transformer (default 256)
        n_layers: number of encoder/decoder layers (default 1)
        num_heads: number of attention heads
        kernel_config: list of (sigma_Q_mode, sigma_K_mode) per head
        kernel_inits: list of (q_init_dict, k_init_dict) per head
        temp_inits: list of initial temperature values per head
    """
    d_out: int = 1
    d_model: int = 32
    d_hidden: int = 512
    d_ff: int = 256
    n_layers: int = 1
    num_heads: int = 4
    kernel_config: Sequence[Tuple[str, str]] = (("identity", "identity"),) * 4
    kernel_inits: Optional[Sequence[Tuple[dict, dict]]] = None
    temp_inits: Optional[Sequence[float]] = None

    @nn.compact
    def __call__(self, x: Array, t: Array) -> Array:
        """
        Args:
            x: spatial coordinate, shape (batch, seq_len, 1)
            t: temporal coordinate, shape (batch, seq_len, 1)
        Returns:
            u: predicted solution, shape (batch, seq_len, d_out)
        """
        # Concatenate input and embed
        src = jnp.concatenate([x, t], axis=-1)  # (B, L, 2)
        src = nn.Dense(self.d_model, name='linear_emb')(src)  # (B, L, d_model)

        # Encoder: N layers of self-attention + FF
        enc = src
        for i in range(self.n_layers):
            enc = EncoderLayer(
                d_model=self.d_model, num_heads=self.num_heads,
                d_ff=self.d_ff, kernel_config=self.kernel_config,
                kernel_inits=self.kernel_inits, temp_inits=self.temp_inits,
                name=f'encoder_{i}'
            )(enc)
        enc = WaveAct(name='encoder_final_act')(enc)

        # Decoder: N layers of cross-attention + FF
        dec = src
        for i in range(self.n_layers):
            dec = DecoderLayer(
                d_model=self.d_model, num_heads=self.num_heads,
                d_ff=self.d_ff, kernel_config=self.kernel_config,
                kernel_inits=self.kernel_inits, temp_inits=self.temp_inits,
                name=f'decoder_{i}'
            )(dec, enc)
        dec = WaveAct(name='decoder_final_act')(dec)

        # Output MLP: d_model -> d_hidden -> d_hidden -> d_out
        out = nn.Dense(self.d_hidden, name='out_fc1')(dec)
        out = WaveAct(name='out_act1')(out)
        out = nn.Dense(self.d_hidden, name='out_fc2')(out)
        out = WaveAct(name='out_act2')(out)
        out = nn.Dense(self.d_out, name='out_fc3')(out)
        return out


# ============================================================
# Data generation utilities
# ============================================================
def get_data(x_range, t_range, x_num, t_num):
    """Generate 2D grid data and boundary points.

    Returns:
        res: interior points (x_num*t_num, 2) — columns are [x, t]
        b_left: IC boundary t=t_min, shape (x_num, 2)
        b_right: terminal boundary t=t_max, shape (x_num, 2)
        b_upper: upper BC x=x_max, shape (t_num, 2)
        b_lower: lower BC x=x_min, shape (t_num, 2)
    """
    x = np.linspace(x_range[0], x_range[1], x_num)
    t = np.linspace(t_range[0], t_range[1], t_num)
    x_mesh, t_mesh = np.meshgrid(x, t)
    data = np.stack([x_mesh, t_mesh], axis=-1)  # (t_num, x_num, 2)

    b_left = data[0, :, :]     # t=0 (IC): shape (x_num, 2)
    b_right = data[-1, :, :]   # t=1: shape (x_num, 2)
    b_upper = data[:, -1, :]   # x=x_max: shape (t_num, 2)
    b_lower = data[:, 0, :]    # x=x_min: shape (t_num, 2)
    res = data.reshape(-1, 2)  # all points

    return res, b_left, b_right, b_upper, b_lower


def make_time_sequence(src, num_step=5, step=1e-4):
    """Expand each (x,t) point into a pseudo-sequence of k time steps.

    Input: (N, 2) where columns are [x, t]
    Output: (N, num_step, 2) with t incremented by step*i for each position i.
    """
    src = np.repeat(np.expand_dims(src, axis=1), num_step, axis=1)  # (N, k, 2)
    for i in range(num_step):
        src[:, i, 1] += step * i  # increment t coordinate
    return src


# ============================================================
# Model creation helper
# ============================================================
def create_model(kernel_config, num_heads, kernel_inits=None, temp_inits=None,
                 d_model=32, d_hidden=512, d_ff=256, n_layers=1, d_out=1):
    """Create model and initialize parameters with Xavier uniform."""
    model = PINNsFormerHeteroJAX(
        d_out=d_out, d_model=d_model, d_hidden=d_hidden, d_ff=d_ff,
        n_layers=n_layers, num_heads=num_heads,
        kernel_config=tuple(kernel_config),
        kernel_inits=kernel_inits, temp_inits=temp_inits,
    )
    # Initialize with a dummy input
    rng = random.PRNGKey(42)
    dummy_x = jnp.ones((2, 5, 1))
    dummy_t = jnp.ones((2, 5, 1))
    params = model.init(rng, dummy_x, dummy_t)
    return model, params


def count_params(params):
    """Count total number of trainable parameters."""
    flat, _ = ravel_pytree(params)
    return flat.shape[0]


# ============================================================
# Flattening utilities for scipy L-BFGS-B
# ============================================================
def make_flat_fns(params):
    """Create flatten/unflatten functions for parameter tree."""
    flat, unravel_fn = ravel_pytree(params)
    return flat, unravel_fn


# ============================================================
# PDE residual + loss functions
# ============================================================

# --- Convection: u_t + beta * u_x = 0, beta=50 ---

def make_convection_loss_fn(model, beta=50.0):
    """Build a jittable loss function for the convection equation.

    PDE: u_t + beta * u_x = 0
    Domain: x in [0, 2*pi], t in [0, 1]
    IC: u(x, 0) = sin(x)
    BC: periodic u(0, t) = u(2*pi, t)
    """

    # Pseudo-sequence constants
    NUM_STEP = 5
    STEP_DT = 1e-4

    def loss_fn(params, x_res, t_res, x_ic, t_ic, x_upper, t_upper, x_lower, t_lower):
        # --- PDE residual ---
        # We need u_x and u_t. Use jax.grad on a scalar-output function.
        # For batched computation, we use vmap over the batch dim.

        def u_single(x_val, t_val):
            """Evaluate model at a single (x, t) point (scalars -> scalar).

            Builds a pseudo-sequence of NUM_STEP timesteps and returns
            only the first timestep's prediction.
            """
            offsets = jnp.arange(NUM_STEP, dtype=jnp.float64) * STEP_DT
            x_in = jnp.broadcast_to(x_val, (NUM_STEP,)).reshape(1, NUM_STEP, 1)
            t_in = (t_val + offsets).reshape(1, NUM_STEP, 1)
            return model.apply(params, x_in, t_in)[0, 0, 0]

        # Vectorized derivatives using jax.grad
        du_dx_fn = jax.grad(u_single, argnums=0)
        du_dt_fn = jax.grad(u_single, argnums=1)

        # Use only the original (first) timestep for PDE residual
        # x_res, t_res: (N, NUM_STEP, 1)
        x_flat = x_res[:, 0, 0]  # (N,)
        t_flat = t_res[:, 0, 0]  # (N,)

        u_x_flat = jax.vmap(du_dx_fn)(x_flat, t_flat)
        u_t_flat = jax.vmap(du_dt_fn)(x_flat, t_flat)

        residual = u_t_flat + beta * u_x_flat
        loss_res = jnp.mean(residual ** 2)

        # --- IC loss: u(x, 0) = sin(x) ---
        pred_ic = model.apply(params, x_ic, t_ic)  # (N_ic, L, 1)
        # Evaluate at first time step of pseudo-sequence
        ic_target = jnp.sin(x_ic[:, 0, :])  # (N_ic, 1)
        loss_ic = jnp.mean((pred_ic[:, 0, :] - ic_target) ** 2)

        # --- BC loss: periodic u(x_min, t) = u(x_max, t) ---
        pred_upper = model.apply(params, x_upper, t_upper)  # (N_bc, L, 1)
        pred_lower = model.apply(params, x_lower, t_lower)  # (N_bc, L, 1)
        loss_bc = jnp.mean((pred_upper - pred_lower) ** 2)

        loss = loss_res + loss_ic + loss_bc
        return loss

    return loss_fn


def make_convection_loss_fn_fast(model, beta=50.0):
    """Fast convection loss using full-batch forward + jacfwd for derivatives.

    This is much faster than vmap(grad) because it processes the entire batch
    in one forward pass and uses forward-mode AD which is efficient for
    low-dimensional inputs.
    """

    # Pseudo-sequence constants
    NUM_STEP = 5
    STEP_DT = 1e-4

    def single_point_u_and_derivs(params, x_scalar, t_scalar):
        """Compute u, du/dx, du/dt at a single (x, t) point.

        Builds a pseudo-sequence of NUM_STEP timesteps and returns
        derivatives w.r.t. the original (x, t) via forward-mode AD.
        """
        def u_of_xt(xt):
            x_val = xt[0]
            t_val = xt[1]
            offsets = jnp.arange(NUM_STEP, dtype=jnp.float64) * STEP_DT
            x_in = jnp.broadcast_to(x_val, (NUM_STEP,)).reshape(1, NUM_STEP, 1)
            t_in = (t_val + offsets).reshape(1, NUM_STEP, 1)
            return model.apply(params, x_in, t_in)[0, 0, 0]

        xt = jnp.array([x_scalar, t_scalar])
        primals, tangents_x = jax.jvp(u_of_xt, (xt,), (jnp.array([1.0, 0.0]),))
        _, tangents_t = jax.jvp(u_of_xt, (xt,), (jnp.array([0.0, 1.0]),))
        return primals, tangents_x, tangents_t

    def loss_fn(params, x_res, t_res, x_ic, t_ic, x_upper, t_upper, x_lower, t_lower):
        # Use only the original (first) timestep for PDE residual
        x_flat = x_res[:, 0, 0]  # (N,)
        t_flat = t_res[:, 0, 0]  # (N,)

        # Vectorize over all residual points
        vmapped = jax.vmap(lambda x, t: single_point_u_and_derivs(params, x, t))
        _, u_x_flat, u_t_flat = vmapped(x_flat, t_flat)

        residual = u_t_flat + beta * u_x_flat
        loss_res = jnp.mean(residual ** 2)

        # IC and BC losses via full forward pass
        pred_ic = model.apply(params, x_ic, t_ic)
        ic_target = jnp.sin(x_ic[:, 0, :])
        loss_ic = jnp.mean((pred_ic[:, 0, :] - ic_target) ** 2)

        pred_upper = model.apply(params, x_upper, t_upper)
        pred_lower = model.apply(params, x_lower, t_lower)
        loss_bc = jnp.mean((pred_upper - pred_lower) ** 2)

        return loss_res + loss_ic + loss_bc

    return loss_fn


def make_efficient_loss_fn(model, pde_type='convection', beta=50.0, nu=0.01/np.pi, eps=0.01):
    """Efficient PDE loss using batch forward pass and per-element jvp.

    This approach:
    1. Uses jax.jvp (forward-mode AD) for du/dx, du/dt per point
    2. For Burgers/Allen-Cahn that need u_xx, chains two jvp calls
    3. Fully jittable — no Python loops at runtime

    Args:
        model: Flax model
        pde_type: one of 'convection', 'burgers', 'allen_cahn'
        beta: convection speed (only for convection)
        nu: viscosity (only for burgers)
        eps: diffusion coefficient (only for allen_cahn)
    """

    # Pseudo-sequence constants (must match PyTorch version)
    NUM_STEP = 5
    STEP_DT = 1e-4

    def u_point(params, x_scalar, t_scalar):
        """Model evaluation at a single (x, t) scalar pair.

        Builds a pseudo-sequence of NUM_STEP timesteps:
          {(x, t), (x, t+dt), (x, t+2*dt), ..., (x, t+(k-1)*dt)}
        feeds shape (1, NUM_STEP, 1) for x and t through the model,
        and returns only the FIRST timestep's prediction.

        The pseudo-sequence construction is inside the differentiable path
        so jax.grad w.r.t. x_scalar and t_scalar traces through correctly.
        """
        # Build pseudo-sequence: x is the same for all steps, t is incremented
        # offsets: [0, dt, 2*dt, ..., (k-1)*dt]
        offsets = jnp.arange(NUM_STEP, dtype=jnp.float64) * STEP_DT
        x_seq = jnp.broadcast_to(x_scalar, (NUM_STEP,)).reshape(1, NUM_STEP, 1)
        t_seq = (t_scalar + offsets).reshape(1, NUM_STEP, 1)
        return model.apply(params, x_seq, t_seq)[0, 0, 0]

    def derivs_convection(params, x_s, t_s):
        """Compute u, du/dx, du/dt for convection."""
        u_val = u_point(params, x_s, t_s)
        u_x = jax.grad(u_point, argnums=1)(params, x_s, t_s)  # du/dx
        u_t = jax.grad(u_point, argnums=2)(params, x_s, t_s)  # du/dt
        return u_val, u_x, u_t

    def derivs_burgers(params, x_s, t_s):
        """Compute u, du/dx, du/dt, d2u/dx2 for Burgers."""
        u_val = u_point(params, x_s, t_s)
        u_x = jax.grad(u_point, argnums=1)(params, x_s, t_s)
        u_t = jax.grad(u_point, argnums=2)(params, x_s, t_s)
        # Second derivative: d/dx(du/dx)
        u_xx_fn = jax.grad(jax.grad(u_point, argnums=1), argnums=1)
        u_xx = u_xx_fn(params, x_s, t_s)
        return u_val, u_x, u_t, u_xx

    def derivs_allen_cahn(params, x_s, t_s):
        """Compute u, du/dt, d2u/dx2 for Allen-Cahn."""
        u_val = u_point(params, x_s, t_s)
        u_t = jax.grad(u_point, argnums=2)(params, x_s, t_s)
        u_xx_fn = jax.grad(jax.grad(u_point, argnums=1), argnums=1)
        u_xx = u_xx_fn(params, x_s, t_s)
        return u_val, u_t, u_xx

    if pde_type == 'convection':

        def loss_fn(params, x_res, t_res, x_ic, t_ic,
                    x_bc1, t_bc1, x_bc2, t_bc2):
            # x_res, t_res have shape (N, NUM_STEP, 1) — use only the
            # original (first) timestep for PDE residual computation.
            # u_point() internally builds the full pseudo-sequence.
            x_flat = x_res[:, 0, 0]  # (N,) — original x values
            t_flat = t_res[:, 0, 0]  # (N,) — original t values

            # Vectorized derivatives over all residual points
            vd = jax.vmap(lambda x, t: derivs_convection(params, x, t))
            _, u_x, u_t = vd(x_flat, t_flat)

            # PDE residual: u_t + beta * u_x = 0
            loss_res = jnp.mean((u_t + beta * u_x) ** 2)

            # IC: u(x, 0) = sin(x)
            pred_ic = model.apply(params, x_ic, t_ic)
            loss_ic = jnp.mean((pred_ic[:, 0, :] - jnp.sin(x_ic[:, 0, :])) ** 2)

            # BC: periodic
            pred_upper = model.apply(params, x_bc1, t_bc1)
            pred_lower = model.apply(params, x_bc2, t_bc2)
            loss_bc = jnp.mean((pred_upper - pred_lower) ** 2)

            return loss_res + loss_ic + loss_bc

    elif pde_type == 'burgers':

        def loss_fn(params, x_res, t_res, x_ic, t_ic,
                    x_bc1, t_bc1, x_bc2, t_bc2):
            # Use only the original (first) timestep for PDE residual
            x_flat = x_res[:, 0, 0]  # (N,)
            t_flat = t_res[:, 0, 0]  # (N,)

            vd = jax.vmap(lambda x, t: derivs_burgers(params, x, t))
            u_vals, u_x, u_t, u_xx = vd(x_flat, t_flat)

            # PDE: u_t + u * u_x - nu * u_xx = 0
            loss_res = jnp.mean((u_t + u_vals * u_x - nu * u_xx) ** 2)

            # IC: u(x, 0) = -sin(pi * x)
            pred_ic = model.apply(params, x_ic, t_ic)
            loss_ic = jnp.mean((pred_ic[:, 0, :] - (-jnp.sin(jnp.pi * x_ic[:, 0, :]))) ** 2)

            # BC: Dirichlet u(-1, t) = 0, u(1, t) = 0
            pred_bc1 = model.apply(params, x_bc1, t_bc1)  # x = x_max (upper)
            pred_bc2 = model.apply(params, x_bc2, t_bc2)  # x = x_min (lower)
            loss_bc = jnp.mean(pred_bc1 ** 2) + jnp.mean(pred_bc2 ** 2)

            return loss_res + loss_ic + loss_bc

    elif pde_type == 'allen_cahn':

        def loss_fn(params, x_res, t_res, x_ic, t_ic,
                    x_bc1, t_bc1, x_bc2, t_bc2):
            # Use only the original (first) timestep for PDE residual
            x_flat = x_res[:, 0, 0]  # (N,)
            t_flat = t_res[:, 0, 0]  # (N,)

            vd = jax.vmap(lambda x, t: derivs_allen_cahn(params, x, t))
            u_vals, u_t, u_xx = vd(x_flat, t_flat)

            # PDE: u_t - eps * u_xx - 5u + 5u^3 = 0
            loss_res = jnp.mean((u_t - eps * u_xx - 5.0 * u_vals + 5.0 * u_vals ** 3) ** 2)

            # IC: u(x, 0) = x^2 * cos(pi * x)
            pred_ic = model.apply(params, x_ic, t_ic)
            ic_target = x_ic[:, 0, :] ** 2 * jnp.cos(jnp.pi * x_ic[:, 0, :])
            loss_ic = jnp.mean((pred_ic[:, 0, :] - ic_target) ** 2)

            # BC: Dirichlet u(-1, t) = -1, u(1, t) = -1
            pred_bc1 = model.apply(params, x_bc1, t_bc1)
            pred_bc2 = model.apply(params, x_bc2, t_bc2)
            loss_bc = jnp.mean((pred_bc1 - (-1.0)) ** 2) + jnp.mean((pred_bc2 - (-1.0)) ** 2)

            return loss_res + loss_ic + loss_bc

    else:
        raise ValueError(f"Unknown PDE type: {pde_type}")

    return loss_fn


# ============================================================
# Training with scipy L-BFGS-B
# ============================================================

def train_lbfgs(model, params, loss_fn, data_dict, max_iter=500, verbose=True):
    """Train using scipy L-BFGS-B wrapping a fully jitted loss+grad function.

    This is the standard high-performance approach for JAX PINNs:
    - The entire loss+gradient computation is compiled to XLA via jit
    - scipy handles the L-BFGS-B line search in compiled C/Fortran
    - No Python overhead per step

    Args:
        model: Flax model (used only for apply inside loss_fn)
        params: initial parameter pytree
        loss_fn: jittable loss function(params, *data_args) -> scalar
        data_dict: dict of arrays to unpack as loss_fn arguments
        max_iter: maximum L-BFGS-B iterations
        verbose: print progress

    Returns:
        optimized params, loss history, elapsed time
    """
    # Flatten params for scipy
    flat_params, unravel_fn = ravel_pytree(params)

    # Prepare data tuple
    data_args = (
        data_dict['x_res'], data_dict['t_res'],
        data_dict['x_ic'], data_dict['t_ic'],
        data_dict['x_bc1'], data_dict['t_bc1'],
        data_dict['x_bc2'], data_dict['t_bc2'],
    )

    # Jit compile loss and gradient
    @jit
    def loss_and_grad(flat_p):
        p = unravel_fn(flat_p)
        l, g = value_and_grad(loss_fn)(p, *data_args)
        g_flat, _ = ravel_pytree(g)
        return l, g_flat

    loss_history = []
    iter_count = [0]
    t_start = time.time()

    def callback(flat_p):
        """Called after each L-BFGS-B iteration."""
        iter_count[0] += 1
        if verbose and iter_count[0] % 50 == 0:
            # Recompute loss for logging (cached by scipy, cheap)
            l, _ = loss_and_grad(flat_p)
            elapsed = time.time() - t_start
            print(f"  iter {iter_count[0]:4d}: loss = {float(l):.8e}  ({elapsed:.1f}s)")
        # We record loss inside the objective for accuracy
        pass

    def objective(flat_p):
        """Objective function for scipy: returns (loss, grad) as float64 numpy arrays."""
        l, g = loss_and_grad(jnp.array(flat_p))
        loss_val = float(l)
        loss_history.append(loss_val)
        return np.array(loss_val, dtype=np.float64), np.array(g, dtype=np.float64)

    if verbose:
        print(f"  Starting L-BFGS-B optimization (max_iter={max_iter}, "
              f"params={flat_params.shape[0]})...")
        # Warm-up JIT compilation
        print("  Compiling loss+grad (first call)...", end=' ', flush=True)
        t_compile = time.time()
        _ = loss_and_grad(flat_params)
        print(f"done ({time.time() - t_compile:.1f}s)")

    result = minimize(
        objective,
        np.array(flat_params, dtype=np.float64),
        method='L-BFGS-B',
        jac=True,  # objective returns (loss, grad)
        callback=callback,
        options={
            'maxiter': max_iter,
            'maxfun': max_iter * 20,  # generous function evaluation budget
            'ftol': 1e-15,     # very tight — let it run to max_iter
            'gtol': 1e-12,
            'maxcor': 50,      # L-BFGS memory (more = better for PINNs)
            'disp': False,
        }
    )

    elapsed = time.time() - t_start
    opt_params = unravel_fn(jnp.array(result.x))

    if verbose:
        print(f"  L-BFGS-B finished: {result.message}")
        print(f"  Final loss: {result.fun:.8e}, iterations: {result.nit}, "
              f"func evals: {result.nfev}, time: {elapsed:.1f}s")

    return opt_params, loss_history, elapsed


def train_adam(model, params, loss_fn, data_dict,
               n_steps=5000, lr=1e-3, verbose=True):
    """Pre-train with Adam optimiser.

    For PDEs with large coefficients (e.g. convection with beta=50),
    the PDE residual is O(beta^2) larger than the IC/BC losses.  Scipy
    L-BFGS-B struggles with this imbalance because its Hessian
    approximation is global.  Adam's per-parameter learning rates
    handle the scale difference naturally.

    This function is intended as a warm-up before L-BFGS-B.

    Returns:
        optimized params, loss history, elapsed time
    """
    optimizer = optax.adam(lr)
    opt_state = optimizer.init(params)

    data_args = (
        data_dict['x_res'], data_dict['t_res'],
        data_dict['x_ic'], data_dict['t_ic'],
        data_dict['x_bc1'], data_dict['t_bc1'],
        data_dict['x_bc2'], data_dict['t_bc2'],
    )

    @jit
    def step(params, opt_state):
        loss, grads = value_and_grad(loss_fn)(params, *data_args)
        updates, opt_state_new = optimizer.update(grads, opt_state, params)
        params_new = optax.apply_updates(params, updates)
        return params_new, opt_state_new, loss

    loss_history = []
    t_start = time.time()

    if verbose:
        print(f"  Adam pre-training ({n_steps} steps, lr={lr})...")
        print("  Compiling Adam step...", end=' ', flush=True)
        t_compile = time.time()
        # Warm-up JIT
        _ = step(params, opt_state)
        print(f"done ({time.time() - t_compile:.1f}s)")

    for i in range(n_steps):
        params, opt_state, loss = step(params, opt_state)
        loss_val = float(loss)
        loss_history.append(loss_val)
        if verbose and (i + 1) % max(1, n_steps // 5) == 0:
            elapsed = time.time() - t_start
            print(f"  Adam step {i+1:5d}: loss = {loss_val:.8e}  ({elapsed:.1f}s)")

    elapsed = time.time() - t_start
    if verbose:
        print(f"  Adam finished: final loss = {loss_history[-1]:.8e}, "
              f"time = {elapsed:.1f}s")

    return params, loss_history, elapsed


# ============================================================
# Reference solution generation
# ============================================================

def generate_convection_reference(nx=101, nt=101, beta=50.0):
    """Analytic solution for convection: u(x, t) = sin(x - beta*t)."""
    x = np.linspace(0, 2 * np.pi, nx)
    t = np.linspace(0, 1, nt)
    xx, tt = np.meshgrid(x, t)
    u = np.sin(xx - beta * tt)
    return {'u': u, 'x': x, 't': t}


def generate_burgers_reference(nx=512, nt=201, nu_val=0.01/np.pi):
    """Burgers reference solution via Method of Lines + BDF."""
    x = np.linspace(-1, 1, nx)
    t_span = (0.0, 1.0)
    t_eval = np.linspace(0, 1, nt)
    dx = x[1] - x[0]

    u0 = -np.sin(np.pi * x)

    def rhs(t, u):
        u_xx = (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx ** 2
        u_x = (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)
        dudt = nu_val * u_xx - u * u_x
        dudt[0] = 0.0
        dudt[-1] = 0.0
        return dudt

    sol = solve_ivp(rhs, t_span, u0, method='BDF', t_eval=t_eval,
                    rtol=1e-8, atol=1e-8, max_step=1e-3)
    if not sol.success:
        raise RuntimeError(f"Burgers solver failed: {sol.message}")

    u = sol.y  # (nx, nt)
    # Interpolate to 101x101
    x_eval = np.linspace(-1, 1, 101)
    t_eval_out = np.linspace(0, 1, 101)
    interp = RegularGridInterpolator((x, t_eval), u, method='cubic')
    xx, tt = np.meshgrid(x_eval, t_eval_out)
    u_interp = interp(np.stack([xx.ravel(), tt.ravel()], axis=-1)).reshape(101, 101)
    return {'u': u_interp, 'x': x_eval, 't': t_eval_out}


def generate_allen_cahn_reference(nx=512, nt=201, eps_val=0.01):
    """Allen-Cahn reference solution via Method of Lines + BDF."""
    x = np.linspace(-1, 1, nx)
    t_span = (0.0, 1.0)
    t_eval = np.linspace(0, 1, nt)
    dx = x[1] - x[0]

    u0 = x ** 2 * np.cos(np.pi * x)
    u0[0] = -1.0
    u0[-1] = -1.0

    def rhs(t, u):
        u_xx = (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx ** 2
        dudt = eps_val * u_xx + 5 * u - 5 * u ** 3
        dudt[0] = 0.0
        dudt[-1] = 0.0
        u[0] = -1.0
        u[-1] = -1.0
        return dudt

    sol = solve_ivp(rhs, t_span, u0, method='BDF', t_eval=t_eval,
                    rtol=1e-10, atol=1e-10, max_step=5e-4)
    if not sol.success:
        raise RuntimeError(f"Allen-Cahn solver failed: {sol.message}")

    u = sol.y
    x_eval = np.linspace(-1, 1, 101)
    t_eval_out = np.linspace(0, 1, 101)
    interp = RegularGridInterpolator((x, t_eval), u, method='cubic')
    xx, tt = np.meshgrid(x_eval, t_eval_out)
    u_interp = interp(np.stack([xx.ravel(), tt.ravel()], axis=-1)).reshape(101, 101)
    return {'u': u_interp, 'x': x_eval, 't': t_eval_out}


# ============================================================
# Evaluation
# ============================================================

def evaluate_model(model, params, ref_data, x_range, t_range,
                   grid_test=101, num_step=5, step_dt=1e-4):
    """Evaluate model against reference solution.

    Returns relative L1 and L2 errors.
    """
    # Generate test grid
    res_test, _, _, _, _ = get_data(x_range, t_range, grid_test, grid_test)
    res_test = make_time_sequence(res_test, num_step=num_step, step=step_dt)
    res_test = jnp.array(res_test, dtype=jnp.float64)

    x_test = res_test[:, :, 0:1]
    t_test = res_test[:, :, 1:2]

    # Predict (take first time step output)
    pred = model.apply(params, x_test, t_test)[:, 0, 0]  # (N,)
    pred = np.array(pred).reshape(grid_test, grid_test)

    # Get reference on matching grid
    u_ref = ref_data['u']  # shape (nt_ref, nx_ref)
    x_ref = ref_data['x']
    t_ref = ref_data['t']

    x_eval = np.linspace(x_range[0], x_range[1], grid_test)
    t_eval = np.linspace(t_range[0], t_range[1], grid_test)

    interp = RegularGridInterpolator((t_ref, x_ref), u_ref)
    tt, xx = np.meshgrid(t_eval, x_eval, indexing='ij')
    u_eval = interp(np.stack([tt.ravel(), xx.ravel()], axis=-1)).reshape(grid_test, grid_test)

    # Relative L1 and L2 errors
    diff = u_eval - pred
    rel_l1 = np.sum(np.abs(diff)) / np.sum(np.abs(u_eval))
    rel_l2 = np.sqrt(np.sum(diff ** 2) / np.sum(u_eval ** 2))

    return rel_l1, rel_l2, pred, u_eval


# ============================================================
# Experiment runner
# ============================================================

def run_experiment(config_name, pde_type, kernel_config, num_heads,
                   kernel_inits=None, temp_inits=None,
                   grid_train=21, grid_test=101, max_iter=500,
                   adam_pretrain=0, adam_lr=1e-3,
                   d_model=32, d_hidden=512, d_ff=256, n_layers=1,
                   num_step=5, step_dt=1e-4, seed=42, verbose=True):
    """Run a single PINNsFormer experiment.

    Args:
        config_name: descriptive name for logging
        pde_type: 'convection', 'burgers', or 'allen_cahn'
        kernel_config: list of (sigma_Q, sigma_K) per head
        num_heads: number of attention heads
        ... other hyperparameters ...

    Returns:
        dict of results
    """
    if verbose:
        print(f"\n{'=' * 70}")
        print(f"  Experiment: {config_name}")
        print(f"  PDE: {pde_type}, Grid: {grid_train}x{grid_train}, "
              f"Heads: {num_heads}, Kernels: {kernel_config}")
        print(f"{'=' * 70}")

    np.random.seed(seed)

    # PDE-specific configuration
    pde_configs = {
        'convection': {'x_range': [0, 2 * np.pi], 't_range': [0, 1],
                       'beta': 50.0},
        'burgers':    {'x_range': [-1, 1], 't_range': [0, 1],
                       'nu': 0.01 / np.pi},
        'allen_cahn': {'x_range': [-1, 1], 't_range': [0, 1],
                       'eps': 0.01},
    }
    pde_cfg = pde_configs[pde_type]

    # Create model
    model, params = create_model(
        kernel_config=kernel_config, num_heads=num_heads,
        kernel_inits=kernel_inits, temp_inits=temp_inits,
        d_model=d_model, d_hidden=d_hidden, d_ff=d_ff, n_layers=n_layers,
    )
    n_params = count_params(params)
    if verbose:
        print(f"  Parameters: {n_params}")

    # Generate training data
    res, b_left, b_right, b_upper, b_lower = get_data(
        pde_cfg['x_range'], pde_cfg['t_range'], grid_train, grid_train
    )
    res = make_time_sequence(res, num_step=num_step, step=step_dt)
    b_left = make_time_sequence(b_left, num_step=num_step, step=step_dt)
    b_upper = make_time_sequence(b_upper, num_step=num_step, step=step_dt)
    b_lower = make_time_sequence(b_lower, num_step=num_step, step=step_dt)

    # Convert to JAX arrays
    res = jnp.array(res, dtype=jnp.float64)
    b_left = jnp.array(b_left, dtype=jnp.float64)
    b_upper = jnp.array(b_upper, dtype=jnp.float64)
    b_lower = jnp.array(b_lower, dtype=jnp.float64)

    x_res, t_res = res[:, :, 0:1], res[:, :, 1:2]
    x_ic, t_ic = b_left[:, :, 0:1], b_left[:, :, 1:2]
    x_bc1, t_bc1 = b_upper[:, :, 0:1], b_upper[:, :, 1:2]
    x_bc2, t_bc2 = b_lower[:, :, 0:1], b_lower[:, :, 1:2]

    # Build loss function
    loss_fn_kwargs = {}
    if pde_type == 'convection':
        loss_fn_kwargs['beta'] = pde_cfg['beta']
    elif pde_type == 'burgers':
        loss_fn_kwargs['nu'] = pde_cfg['nu']
    elif pde_type == 'allen_cahn':
        loss_fn_kwargs['eps'] = pde_cfg['eps']

    loss_fn = make_efficient_loss_fn(model, pde_type=pde_type, **loss_fn_kwargs)

    data_dict = {
        'x_res': x_res, 't_res': t_res,
        'x_ic': x_ic, 't_ic': t_ic,
        'x_bc1': x_bc1, 't_bc1': t_bc1,
        'x_bc2': x_bc2, 't_bc2': t_bc2,
    }

    # Optional Adam pre-training (helps convection with large beta)
    if adam_pretrain > 0:
        params, adam_hist, adam_time = train_adam(
            model, params, loss_fn, data_dict,
            n_steps=adam_pretrain, lr=adam_lr, verbose=verbose,
        )

    # Train with L-BFGS-B
    opt_params, loss_history, elapsed = train_lbfgs(
        model, params, loss_fn, data_dict,
        max_iter=max_iter, verbose=verbose,
    )

    # Evaluate
    if verbose:
        print("  Generating reference solution...", end=' ', flush=True)

    if pde_type == 'convection':
        ref = generate_convection_reference()
    elif pde_type == 'burgers':
        ref = generate_burgers_reference()
    elif pde_type == 'allen_cahn':
        ref = generate_allen_cahn_reference()

    if verbose:
        print("done")

    rel_l1, rel_l2, pred, u_eval = evaluate_model(
        model, opt_params, ref,
        pde_cfg['x_range'], pde_cfg['t_range'],
        grid_test=grid_test, num_step=num_step, step_dt=step_dt,
    )

    if verbose:
        print(f"  Relative L1 error: {rel_l1:.6f}")
        print(f"  Relative L2 error: {rel_l2:.6f}")
        print(f"  Total time: {elapsed:.1f}s")

    return {
        'config_name': config_name,
        'pde_type': pde_type,
        'kernel_config': [list(kc) for kc in kernel_config],
        'num_heads': num_heads,
        'n_params': n_params,
        'final_loss': float(loss_history[-1]) if loss_history else float('nan'),
        'rel_l1': float(rel_l1),
        'rel_l2': float(rel_l2),
        'time_s': elapsed,
        'n_iters': len(loss_history),
        'loss_history': [float(l) for l in loss_history[::max(1, len(loss_history) // 100)]],
    }


# ============================================================
# Main: run convection with baseline and het_A
# ============================================================

def main():
    print("=" * 70)
    print("  JAX/Flax PINNsFormer with Heterogeneous Nonlinear Attention")
    print("=" * 70)
    print(f"  JAX version: {jax.__version__}")
    print(f"  Devices: {jax.devices()}")
    print("  Float64 enabled: True")
    print()

    # -----------------------------------------------------------
    # Configuration
    # -----------------------------------------------------------
    GRID_TRAIN = 21    # Use 51 for full-scale runs on Colab GPU
    GRID_TEST = 41     # Use 101 for full-scale
    MAX_ITER = 200     # Use 500+ for full-scale
    D_MODEL = 32
    D_HIDDEN = 512
    D_FF = 256
    N_LAYERS = 1
    NUM_STEP = 5
    STEP_DT = 1e-4

    results = []

    # -----------------------------------------------------------
    # 1. Convection: Baseline (2-head identity)
    # -----------------------------------------------------------
    # Convection with beta=50 needs Adam pre-training because the
    # PDE residual is O(beta^2) larger than IC/BC losses, causing
    # scipy L-BFGS-B to ignore boundary conditions.  Adam's
    # per-parameter learning rates handle the scale difference.
    ADAM_PRETRAIN = 5000   # Adam warm-up steps for convection
    r1 = run_experiment(
        config_name="baseline_2head_identity",
        pde_type="convection",
        kernel_config=[("identity", "identity")] * 2,
        num_heads=2,
        grid_train=GRID_TRAIN, grid_test=GRID_TEST,
        max_iter=MAX_ITER,
        adam_pretrain=ADAM_PRETRAIN, adam_lr=1e-3,
        d_model=D_MODEL, d_hidden=D_HIDDEN, d_ff=D_FF, n_layers=N_LAYERS,
        num_step=NUM_STEP, step_dt=STEP_DT,
    )
    results.append(r1)

    # -----------------------------------------------------------
    # 2. Convection: Het-A (4-head diverse)
    # -----------------------------------------------------------
    r2 = run_experiment(
        config_name="het_A_4head_diverse",
        pde_type="convection",
        kernel_config=[
            ("identity", "identity"),
            ("relu", "relu"),
            ("square", "square"),
            ("learnable", "learnable"),
        ],
        num_heads=4,
        grid_train=GRID_TRAIN, grid_test=GRID_TEST,
        max_iter=MAX_ITER,
        adam_pretrain=ADAM_PRETRAIN, adam_lr=1e-3,
        d_model=D_MODEL, d_hidden=D_HIDDEN, d_ff=D_FF, n_layers=N_LAYERS,
        num_step=NUM_STEP, step_dt=STEP_DT,
    )
    results.append(r2)

    # -----------------------------------------------------------
    # 3. Burgers: Het-A
    # -----------------------------------------------------------
    r3 = run_experiment(
        config_name="het_A_burgers",
        pde_type="burgers",
        kernel_config=[
            ("identity", "identity"),
            ("relu", "relu"),
            ("square", "square"),
            ("learnable", "learnable"),
        ],
        num_heads=4,
        grid_train=GRID_TRAIN, grid_test=GRID_TEST,
        max_iter=MAX_ITER,
        d_model=D_MODEL, d_hidden=D_HIDDEN, d_ff=D_FF, n_layers=N_LAYERS,
        num_step=NUM_STEP, step_dt=STEP_DT,
    )
    results.append(r3)

    # -----------------------------------------------------------
    # 4. Allen-Cahn: Het-A
    # -----------------------------------------------------------
    r4 = run_experiment(
        config_name="het_A_allen_cahn",
        pde_type="allen_cahn",
        kernel_config=[
            ("identity", "identity"),
            ("relu", "relu"),
            ("square", "square"),
            ("learnable", "learnable"),
        ],
        num_heads=4,
        grid_train=GRID_TRAIN, grid_test=GRID_TEST,
        max_iter=MAX_ITER,
        d_model=D_MODEL, d_hidden=D_HIDDEN, d_ff=D_FF, n_layers=N_LAYERS,
        num_step=NUM_STEP, step_dt=STEP_DT,
    )
    results.append(r4)

    # -----------------------------------------------------------
    # Summary
    # -----------------------------------------------------------
    print("\n" + "=" * 70)
    print("  RESULTS SUMMARY")
    print("=" * 70)
    print(f"  {'Config':<30s} {'PDE':<15s} {'Rel-L1':<12s} {'Rel-L2':<12s} {'Loss':<14s} {'Time(s)':<10s} {'Params':<8s}")
    print("-" * 70)
    for r in results:
        print(f"  {r['config_name']:<30s} {r['pde_type']:<15s} "
              f"{r['rel_l1']:<12.6f} {r['rel_l2']:<12.6f} "
              f"{r['final_loss']:<14.8e} {r['time_s']:<10.1f} {r['n_params']:<8d}")

    # Timing comparison for convection
    if len(results) >= 2:
        t_baseline = results[0]['time_s']
        t_het = results[1]['time_s']
        print(f"\n  Convection timing: baseline={t_baseline:.1f}s, het_A={t_het:.1f}s, "
              f"ratio={t_het/t_baseline:.2f}x")
        if results[0]['rel_l2'] > 0:
            improvement = (results[0]['rel_l2'] - results[1]['rel_l2']) / results[0]['rel_l2'] * 100
            print(f"  Convection L2 improvement: {improvement:+.1f}% "
                  f"(baseline={results[0]['rel_l2']:.6f}, het_A={results[1]['rel_l2']:.6f})")

    # -----------------------------------------------------------
    # Save results to JSON
    # -----------------------------------------------------------
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(os.path.dirname(script_dir), "results")
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, "jax_pinnsformer_results.json")

    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to {results_path}")


if __name__ == "__main__":
    main()
