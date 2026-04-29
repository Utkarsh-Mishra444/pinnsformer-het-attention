#!/usr/bin/env python3
"""JAX/Flax paper-faithful PINNsformer baseline.

Mirrors AdityaLab/pinnsformer (model/pinnsformer.py + demo/<pde>/*.ipynb) for
the identity 2-head baseline. No heterogeneous attention, no Adam pretrain.

Targets to reproduce (from demo notebooks / FINAL_TABLES.md on Colab T4):
    Convection  rL2 ~ 0.024
    Burgers     rL2 ~ 0.032
    Allen-Cahn  rL2 ~ 0.484

Usage:
    python jax_pinnsformer_baseline.py --pde convection --iters 500
    python jax_pinnsformer_baseline.py --pde burgers --iters 500
    python jax_pinnsformer_baseline.py --pde allen_cahn --iters 500
    python jax_pinnsformer_baseline.py --all
"""

import argparse
import json
import os
import time
from typing import Tuple

import numpy as np
import scipy.io
from scipy.optimize import minimize

import jax
import jax.numpy as jnp
from jax import random, jit, value_and_grad, grad
from jax.flatten_util import ravel_pytree
import flax.linen as nn


# fp32 to match the paper (PyTorch torch.float32 everywhere).
# jax_enable_x64 left at default (False).
# Force full-precision matmul — JAX defaults to reduced-precision on GPU,
# which compounds over long LBFGS trajectories and can hurt convergence.
jax.config.update('jax_default_matmul_precision', 'highest')

# Paper constants
D_MODEL   = 32
D_HIDDEN  = 512
D_FF      = 256
N_LAYER   = 1
N_HEAD    = 2
NUM_STEP  = 5
STEP_DT   = 1e-4

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ============================================================
# Data utilities (mirror util.py)
# ============================================================
def get_data(x_range, t_range, x_num, t_num):
    """Mirror util.get_data exactly: np.meshgrid(x,t) default 'xy'."""
    x = np.linspace(x_range[0], x_range[1], x_num)
    t = np.linspace(t_range[0], t_range[1], t_num)
    x_mesh, t_mesh = np.meshgrid(x, t)  # shape (t_num, x_num)
    data = np.concatenate(
        (np.expand_dims(x_mesh, -1), np.expand_dims(t_mesh, -1)), axis=-1
    )  # (t_num, x_num, 2)
    b_left  = data[0, :, :]    # t = t_min  -> IC
    b_right = data[-1, :, :]   # t = t_max
    b_upper = data[:, -1, :]   # x = x_max  -> BC
    b_lower = data[:, 0, :]    # x = x_min  -> BC
    res     = data.reshape(-1, 2)
    return res, b_left, b_right, b_upper, b_lower


def make_time_sequence(src, num_step=NUM_STEP, step=STEP_DT):
    """Mirror util.make_time_sequence."""
    src = np.repeat(np.expand_dims(src, axis=1), num_step, axis=1)
    for i in range(num_step):
        src[:, i, -1] += step * i
    return src


# ============================================================
# Model (mirrors model/pinnsformer.py)
# ============================================================
xavier = nn.initializers.xavier_uniform()
bias001 = nn.initializers.constant(0.01)
zeros_init = nn.initializers.zeros


class WaveAct(nn.Module):
    """w1 * sin(x) + w2 * cos(x), both learnable scalars initialised to 1."""
    @nn.compact
    def __call__(self, x):
        w1 = self.param('w1', nn.initializers.ones, (1,))
        w2 = self.param('w2', nn.initializers.ones, (1,))
        return w1 * jnp.sin(x) + w2 * jnp.cos(x)


class FeedForward(nn.Module):
    d_model: int
    d_ff: int = D_FF
    @nn.compact
    def __call__(self, x):
        x = nn.Dense(self.d_ff,     kernel_init=xavier, bias_init=bias001)(x)
        x = WaveAct()(x)
        x = nn.Dense(self.d_ff,     kernel_init=xavier, bias_init=bias001)(x)
        x = WaveAct()(x)
        x = nn.Dense(self.d_model,  kernel_init=xavier, bias_init=bias001)(x)
        return x


class MHA(nn.Module):
    """Scaled-dot-product MHA matching torch.nn.MultiheadAttention exactly.

    Uses PACKED Q/K/V projection — a single Dense(3*d_model) — so the
    xavier_uniform init sees fan_in=d_model, fan_out=3*d_model (matching
    PyTorch's `in_proj_weight` of shape (3*d_model, d_model)). Bias on the
    packed projection is zero. Output projection has bias=0.01 (paper's
    init_weights overrides nn.Linear bias).

    NB: when q_in == k_in == v_in (self-attention, as used in encoder and in
    the decoder's first attention in this paper's spec we'd need cross; but
    paper decoder also calls attn(x2, e, e) so keys/values share one in_proj
    path while queries come from a separate one). torch.nn.MultiheadAttention
    handles this by using a packed projection only when all three inputs are
    the same tensor; otherwise it falls back to three separate projections
    with the packed weight split into three chunks applied to q/k/v
    respectively. We replicate that logic here.
    """
    d_model: int
    n_head: int
    @nn.compact
    def __call__(self, q_in, k_in, v_in):
        head_dim = self.d_model // self.n_head
        # Single packed in_proj of shape (d_model, 3*d_model) so xavier sees
        # the correct fan_in/fan_out. We split the weight and apply per input.
        in_proj = nn.Dense(3 * self.d_model, kernel_init=xavier,
                           bias_init=zeros_init, name='in_proj')
        # Apply to q, k, v separately (matches PyTorch when q_in != k_in).
        q = in_proj(q_in)[..., :self.d_model]
        # For k, v use same Dense but offset slices — requires calling again
        # with same params. We do this by manually splitting the kernel.
        # Easier: compute in_proj(k_in) and take middle third for K, last for V.
        k_full = in_proj(k_in)
        v_full = in_proj(v_in)
        k = k_full[..., self.d_model:2 * self.d_model]
        v = v_full[..., 2 * self.d_model:]

        B, L = q.shape[0], q.shape[1]
        q = q.reshape(B, L, self.n_head, head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, L, self.n_head, head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, L, self.n_head, head_dim).transpose(0, 2, 1, 3)
        scores = jnp.einsum('bhqd,bhkd->bhqk', q, k) / jnp.sqrt(
            jnp.asarray(head_dim, q.dtype))
        attn = jax.nn.softmax(scores, axis=-1)
        out = jnp.einsum('bhqk,bhkd->bhqd', attn, v).transpose(0, 2, 1, 3).reshape(
            B, L, self.d_model)
        out = nn.Dense(self.d_model, kernel_init=xavier, bias_init=bias001, name='out_proj')(out)
        return out


class EncoderLayer(nn.Module):
    d_model: int
    n_head: int
    @nn.compact
    def __call__(self, x):
        x2 = WaveAct(name='act1')(x)
        x = x + MHA(self.d_model, self.n_head, name='attn')(x2, x2, x2)
        x2 = WaveAct(name='act2')(x)
        x = x + FeedForward(self.d_model, name='ff')(x2)
        return x


class DecoderLayer(nn.Module):
    d_model: int
    n_head: int
    @nn.compact
    def __call__(self, x, e):
        x2 = WaveAct(name='act1')(x)
        x = x + MHA(self.d_model, self.n_head, name='attn')(x2, e, e)
        x2 = WaveAct(name='act2')(x)
        x = x + FeedForward(self.d_model, name='ff')(x2)
        return x


class PINNsformer(nn.Module):
    d_out: int = 1
    d_model: int = D_MODEL
    d_hidden: int = D_HIDDEN
    n_layer: int = N_LAYER
    n_head: int = N_HEAD

    @nn.compact
    def __call__(self, x, t):
        # x, t: (B, L, 1)
        src = jnp.concatenate([x, t], axis=-1)                                    # (B, L, 2)
        src = nn.Dense(self.d_model, kernel_init=xavier, bias_init=bias001,
                       name='linear_emb')(src)
        e = src
        for i in range(self.n_layer):
            e = EncoderLayer(self.d_model, self.n_head, name=f'enc{i}')(e)
        e = WaveAct(name='enc_out_act')(e)
        d = src
        for i in range(self.n_layer):
            d = DecoderLayer(self.d_model, self.n_head, name=f'dec{i}')(d, e)
        d = WaveAct(name='dec_out_act')(d)
        out = nn.Dense(self.d_hidden, kernel_init=xavier, bias_init=bias001)(d)
        out = WaveAct()(out)
        out = nn.Dense(self.d_hidden, kernel_init=xavier, bias_init=bias001)(out)
        out = WaveAct()(out)
        out = nn.Dense(self.d_out,    kernel_init=xavier, bias_init=bias001)(out)
        return out


# ============================================================
# PDE specs
# ============================================================
PDE_SPECS = {
    'convection': {
        'x_range': (0.0, 2.0 * np.pi),
        't_range': (0.0, 1.0),
        'beta':    50.0,
        'ref_mat': os.path.join(REPO_ROOT, 'demo', 'convection', 'convection.mat'),
    },
    'burgers': {
        'x_range': (-1.0, 1.0),
        't_range': (0.0, 1.0),
        'nu':      0.01 / np.pi,
        'ref_mat': os.path.join(REPO_ROOT, 'demo', 'burgers', 'burgers.mat'),
    },
    'allen_cahn': {
        'x_range': (-1.0, 1.0),
        't_range': (0.0, 1.0),
        'eps':     0.01,
        'ref_mat': os.path.join(REPO_ROOT, 'demo', 'allen_cahn', 'allen_cahn.mat'),
    },
}


# ============================================================
# Loss construction (per PDE)
# ============================================================

def split_xt(seq):
    """seq: (N, L, 2) -> (x, t), each (N, L, 1)."""
    return seq[..., 0:1], seq[..., 1:2]


def make_loss_fn(model, pde_type, spec):
    """Return loss(params, batch) closure that mirrors the paper's closure() exactly.

    batch = dict with x_res, t_res, x_left, t_left, x_upper, t_upper, x_lower, t_lower.
    """

    def apply(params, x, t):
        return model.apply(params, x, t)

    if pde_type == 'convection':
        beta = spec['beta']

        def loss(params, batch):
            x_res, t_res = batch['x_res'], batch['t_res']
            x_left, t_left = batch['x_left'], batch['t_left']
            x_upper, t_upper = batch['x_upper'], batch['t_upper']
            x_lower, t_lower = batch['x_lower'], batch['t_lower']

            def pred_sum(xr, tr):
                return apply(params, xr, tr).sum()

            pred_res = apply(params, x_res, t_res)
            u_x = grad(pred_sum, argnums=0)(x_res, t_res)
            u_t = grad(pred_sum, argnums=1)(x_res, t_res)
            loss_res = jnp.mean((u_t + beta * u_x) ** 2)

            pred_upper = apply(params, x_upper, t_upper)
            pred_lower = apply(params, x_lower, t_lower)
            loss_bc = jnp.mean((pred_upper - pred_lower) ** 2)

            pred_left = apply(params, x_left, t_left)
            loss_ic = jnp.mean((pred_left[:, 0] - jnp.sin(x_left[:, 0])) ** 2)

            return loss_res + loss_bc + loss_ic

        return loss

    if pde_type == 'burgers':
        nu = spec['nu']

        def loss(params, batch):
            x_res, t_res = batch['x_res'], batch['t_res']
            x_left, t_left = batch['x_left'], batch['t_left']
            x_upper, t_upper = batch['x_upper'], batch['t_upper']
            x_lower, t_lower = batch['x_lower'], batch['t_lower']

            def pred_sum(xr, tr):
                return apply(params, xr, tr).sum()

            pred_res = apply(params, x_res, t_res)
            u_x = grad(pred_sum, argnums=0)(x_res, t_res)
            u_t = grad(pred_sum, argnums=1)(x_res, t_res)

            def u_x_sum(xr, tr):
                return grad(pred_sum, argnums=0)(xr, tr).sum()

            u_xx = grad(u_x_sum, argnums=0)(x_res, t_res)

            loss_res = jnp.mean((u_t + pred_res * u_x - nu * u_xx) ** 2)

            pred_upper = apply(params, x_upper, t_upper)
            pred_lower = apply(params, x_lower, t_lower)
            loss_bc = jnp.mean(pred_upper ** 2) + jnp.mean(pred_lower ** 2)

            pred_left = apply(params, x_left, t_left)
            loss_ic = jnp.mean(
                (pred_left[:, 0] - (-jnp.sin(jnp.pi * x_left[:, 0]))) ** 2
            )
            return loss_res + loss_bc + loss_ic

        return loss

    if pde_type == 'allen_cahn':
        eps = spec['eps']

        def loss(params, batch):
            x_res, t_res = batch['x_res'], batch['t_res']
            x_left, t_left = batch['x_left'], batch['t_left']
            x_upper, t_upper = batch['x_upper'], batch['t_upper']
            x_lower, t_lower = batch['x_lower'], batch['t_lower']

            def pred_sum(xr, tr):
                return apply(params, xr, tr).sum()

            pred_res = apply(params, x_res, t_res)
            u_t = grad(pred_sum, argnums=1)(x_res, t_res)

            def u_x_sum(xr, tr):
                return grad(pred_sum, argnums=0)(xr, tr).sum()

            u_xx = grad(u_x_sum, argnums=0)(x_res, t_res)

            loss_res = jnp.mean(
                (u_t - eps * u_xx - 5.0 * pred_res + 5.0 * pred_res ** 3) ** 2
            )

            pred_upper = apply(params, x_upper, t_upper)
            pred_lower = apply(params, x_lower, t_lower)
            loss_bc = jnp.mean((pred_upper - (-1.0)) ** 2) + jnp.mean(
                (pred_lower - (-1.0)) ** 2
            )

            pred_left = apply(params, x_left, t_left)
            ic_target = x_left[:, 0] ** 2 * jnp.cos(jnp.pi * x_left[:, 0])
            loss_ic = jnp.mean((pred_left[:, 0] - ic_target) ** 2)
            return loss_res + loss_bc + loss_ic

        return loss

    raise ValueError(f"unknown pde_type {pde_type}")


# ============================================================
# Data preparation
# ============================================================
def prepare_batch(pde_type, grid=51, dtype=jnp.float32):
    spec = PDE_SPECS[pde_type]
    res, b_left, b_right, b_upper, b_lower = get_data(
        spec['x_range'], spec['t_range'], grid, grid
    )
    res     = make_time_sequence(res)
    b_left  = make_time_sequence(b_left)
    b_upper = make_time_sequence(b_upper)
    b_lower = make_time_sequence(b_lower)

    def to_xt(arr):
        arr = jnp.asarray(arr, dtype=dtype)
        return arr[..., 0:1], arr[..., 1:2]

    x_res,   t_res   = to_xt(res)
    x_left,  t_left  = to_xt(b_left)
    x_upper, t_upper = to_xt(b_upper)
    x_lower, t_lower = to_xt(b_lower)

    return dict(
        x_res=x_res, t_res=t_res,
        x_left=x_left, t_left=t_left,
        x_upper=x_upper, t_upper=t_upper,
        x_lower=x_lower, t_lower=t_lower,
    )


# ============================================================
# LBFGS training — jaxopt (GPU-native, strong-Wolfe line search)
# ============================================================
import jaxopt


def train_adam(params, loss_fn, batch, n_iters=2000, lr=1e-3, verbose=True):
    """Quick Adam warmup so LBFGS starts out of the u=0 trivial basin."""
    import optax
    opt = optax.adam(lr)
    opt_state = opt.init(params)

    @jax.jit
    def step(params, opt_state):
        v, g = value_and_grad(loss_fn)(params, batch)
        updates, opt_state = opt.update(g, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, v

    t0 = time.time()
    for i in range(n_iters):
        params, opt_state, v = step(params, opt_state)
        if verbose and (i == 0 or (i + 1) % max(1, n_iters // 10) == 0):
            print(f"  adam {i+1:5d}/{n_iters}  loss={float(v):.6e}  "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)
    return params, float(v), time.time() - t0


def train_lbfgs_scan(model, params, loss_fn, batch, maxiter=500, verbose=True):
    """Speed-fused training: inner 20 LBFGS iters run as ONE jax.lax.scan,
    eliminating Python dispatch per inner step. Outer loop stays in Python
    for logging + wall-time cap.

    This is the "JAX as it's meant to be used" path — the entire 20-iter
    LBFGS block is a single compiled XLA program that runs end-to-end on
    GPU. Expected speedup over Python-loop train_lbfgs: 2-5x on small
    models where dispatch overhead is a meaningful share of per-iter time.

    Trade-off: no tolerance_change early-exit inside the scan (scan must
    execute fixed length). Always runs all 20 inner iters per outer.
    Outer-level plateau detection still active.
    """
    import optax

    max_inner = 20
    opt = optax.lbfgs(memory_size=100)
    opt_state = opt.init(params)

    def loss_apply(p):
        return loss_fn(p, batch)

    def inner_body(carry, _):
        params, opt_state = carry
        value, grad = jax.value_and_grad(loss_apply)(params)
        updates, opt_state = opt.update(
            grad, opt_state, params,
            value=value, grad=grad, value_fn=loss_apply,
        )
        params = optax.apply_updates(params, updates)
        return (params, opt_state), value

    @jax.jit
    def scan_inner(params, opt_state):
        (params, opt_state), values = jax.lax.scan(
            inner_body, (params, opt_state), None, length=max_inner
        )
        return params, opt_state, values

    t0 = time.time()
    # Warm-up compile — do one scan to pay the compile cost outside timing.
    params, opt_state, _ = scan_inner(params, opt_state)
    compile_time = time.time() - t0
    if verbose:
        print(f"  scan compiled in {compile_time:.1f}s (incl. 1 warmup outer)",
              flush=True)

    t0 = time.time()
    last_loss = float('nan')
    total_inner = max_inner  # warmup counted as first outer
    outer_stall = 0
    prev_outer_loss = float('inf')
    # Compensate: we already did 1 outer in warmup
    remaining = max(0, maxiter - 1)
    for outer in range(remaining):
        params, opt_state, values = scan_inner(params, opt_state)
        total_inner += max_inner
        last_loss = float(values[-1])

        if verbose and (outer == 0 or (outer + 2) % 25 == 0 or outer == remaining - 1):
            elapsed = time.time() - t0
            print(f"  outer {outer+2:4d}/{maxiter}  loss={last_loss:.6e}  "
                  f"total_inner={total_inner}  elapsed={elapsed:.1f}s",
                  flush=True)

        outer_rel = abs(prev_outer_loss - last_loss) / max(abs(prev_outer_loss), 1e-30)
        if outer_rel < 1e-7:
            outer_stall += 1
            if outer_stall >= 20:
                if verbose:
                    print(f"  converged at outer {outer+2} (20 flat)",
                          flush=True)
                break
        else:
            outer_stall = 0
        prev_outer_loss = last_loss

        if time.time() - t0 > 1800:
            if verbose:
                print(f"  wall-time cap at outer {outer+2}", flush=True)
            break

    train_time = time.time() - t0
    return params, last_loss, train_time, total_inner, compile_time


def train_lbfgs(model, params, loss_fn, batch, maxiter=500, verbose=True):
    """Run jaxopt.LBFGS with zoom (strong-Wolfe) line search, entirely on GPU.

    Matches PyTorch LBFGS(line_search_fn='strong_wolfe') semantics much more
    closely than scipy's L-BFGS-B (which uses simple Wolfe and often gives up
    on the PINN loss landscape after ~100 iters).
    """
    loss_closed = lambda p: loss_fn(p, batch)

    t0 = time.time()
    # Warm-up compile so training wall-clock excludes compilation.
    _ = jax.jit(value_and_grad(loss_closed))(params)
    compile_time = time.time() - t0
    if verbose:
        print(f"  compiled in {compile_time:.1f}s", flush=True)

    # PyTorch-style: outer loop of up to `maxiter` calls, each doing up to
    # `max_inner` LBFGS inner iters with `tolerance_change` early-exit.
    # Matches paper's `for i in range(500): optim.step(closure)` semantics.
    # Uses optax.lbfgs (gradient transformation) so the inner mechanics are
    # jaxopt/optax's well-tested LBFGS while WE own the outer control flow.
    import optax

    max_inner = 20         # PyTorch LBFGS default max_iter per optim.step()
    tol_change = 1e-9      # PyTorch LBFGS default tolerance_change

    opt = optax.lbfgs(memory_size=100)
    opt_state = opt.init(params)

    def loss_apply(p):
        return loss_fn(p, batch)

    @jax.jit
    def inner_step(params, opt_state):
        value, grad = jax.value_and_grad(loss_apply)(params)
        updates, opt_state = opt.update(
            grad, opt_state, params,
            value=value, grad=grad, value_fn=loss_apply,
        )
        params = optax.apply_updates(params, updates)
        return params, opt_state, value

    t0 = time.time()
    last_loss = float('nan')
    total_inner = 0
    outer_stall = 0
    prev_outer_loss = float('inf')
    for outer in range(maxiter):
        prev_inner_loss = float('inf')
        inner_done = 0
        for _ in range(max_inner):
            params, opt_state, value = inner_step(params, opt_state)
            total_inner += 1
            inner_done += 1
            v = float(value)
            # tolerance_change: if relative step improvement < 1e-9, early exit.
            rel = abs(prev_inner_loss - v) / max(abs(prev_inner_loss), 1e-30)
            if rel < tol_change:
                break
            prev_inner_loss = v
        last_loss = v

        if verbose and (outer == 0 or (outer + 1) % 25 == 0 or outer == maxiter - 1):
            elapsed = time.time() - t0
            print(f"  outer {outer+1:4d}/{maxiter}  loss={last_loss:.6e}  "
                  f"inner={inner_done}  total_inner={total_inner}  "
                  f"elapsed={elapsed:.1f}s", flush=True)

        # Outer-level plateau detection: if 20 consecutive outers all came in
        # with rel < 1e-7, we're spinning — declare converged.
        outer_rel = abs(prev_outer_loss - last_loss) / max(abs(prev_outer_loss), 1e-30)
        if outer_rel < 1e-7:
            outer_stall += 1
            if outer_stall >= 20:
                if verbose:
                    print(f"  converged at outer {outer+1} (20 flat outers)",
                          flush=True)
                break
        else:
            outer_stall = 0
        prev_outer_loss = last_loss

        if time.time() - t0 > 1800:  # 30-min cap — optax escapes conv plateau
            if verbose:                # around outer 225; needs more room to
                print(f"  wall-time cap at outer {outer+1} "  # let rL2 catch up
                      f"(total_inner={total_inner})", flush=True)
            break

    train_time = time.time() - t0
    return params, last_loss, train_time, total_inner, compile_time


# ============================================================
# Evaluation
# ============================================================
def evaluate(model, params, pde_type, grid_test=101):
    spec = PDE_SPECS[pde_type]
    res, *_ = get_data(spec['x_range'], spec['t_range'], grid_test, grid_test)
    res = make_time_sequence(res)
    res = jnp.asarray(res, dtype=jnp.float32)
    x_test, t_test = res[..., 0:1], res[..., 1:2]

    @jit
    def fwd(p, x, t):
        return model.apply(p, x, t)

    pred = fwd(params, x_test, t_test)  # (N, L, 1)
    pred = np.asarray(pred[:, 0, 0]).reshape(grid_test, grid_test)

    # Load .mat reference - different keys per file
    mat = scipy.io.loadmat(spec['ref_mat'])
    for key in ('u', 'uu', 'usol'):
        if key in mat:
            u = mat[key]
            break
    else:
        raise RuntimeError(f"no u-like key in {spec['ref_mat']}: {list(mat.keys())}")

    u = np.asarray(u)
    # Reshape to (101,101) — paper notebooks do `.reshape(101,101)`.
    if u.shape != (grid_test, grid_test):
        u = u.reshape(grid_test, grid_test)

    rl1 = float(np.sum(np.abs(u - pred)) / np.sum(np.abs(u)))
    rl2 = float(np.sqrt(np.sum((u - pred) ** 2) / np.sum(u ** 2)))
    return {'rl1': rl1, 'rl2': rl2}


# ============================================================
# Run one PDE
# ============================================================
def run_pde(pde_type, seed=0, iters=500, adam_iters=0, use_scan=False, verbose=True):
    print(f"\n{'='*60}\n{pde_type.upper()} baseline (identity, 2-head)\n{'='*60}", flush=True)
    model = PINNsformer()
    key = random.PRNGKey(seed)

    batch = prepare_batch(pde_type)
    dummy_x, dummy_t = batch['x_res'][:1], batch['t_res'][:1]
    params = model.init(key, dummy_x, dummy_t)

    n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    print(f"  n_params = {n_params}", flush=True)

    loss_fn = make_loss_fn(model, pde_type, PDE_SPECS[pde_type])

    adam_time = 0.0
    if adam_iters > 0:
        params, _, adam_time = train_adam(params, loss_fn, batch, n_iters=adam_iters)

    train_fn = train_lbfgs_scan if use_scan else train_lbfgs
    params, final_loss, train_time, nit, compile_time = train_fn(
        model, params, loss_fn, batch, maxiter=iters, verbose=verbose
    )
    metrics = evaluate(model, params, pde_type)
    metrics.update(dict(
        final_loss=float(final_loss),
        train_time_s=float(train_time),
        compile_time_s=float(compile_time),
        adam_iters=int(adam_iters),
        adam_time_s=float(adam_time),
        nit=int(nit),
        n_params=int(n_params),
    ))
    print(f"\n  final_loss={metrics['final_loss']:.6e}  "
          f"rL1={metrics['rl1']:.4f}  rL2={metrics['rl2']:.4f}  "
          f"train={metrics['train_time_s']:.1f}s  compile={metrics['compile_time_s']:.1f}s",
          flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pde', choices=list(PDE_SPECS), default=None)
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--iters', type=int, default=500)
    parser.add_argument('--adam-iters', type=int, default=0,
                        help='Adam pretrain iters before LBFGS (0 = LBFGS only)')
    parser.add_argument('--scan', action='store_true',
                        help='Use lax.scan-fused training (faster, no tolerance_change early exit)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=str,
                        default=os.path.join(REPO_ROOT, 'results', 'jax_baseline_results.json'))
    args = parser.parse_args()

    pdes = list(PDE_SPECS) if args.all else [args.pde]
    if pdes == [None]:
        parser.error('specify --pde or --all')

    print(f"JAX devices: {jax.devices()}", flush=True)

    results = {}
    if os.path.exists(args.out):
        try:
            with open(args.out) as f:
                results = json.load(f)
        except Exception:
            results = {}

    for pde in pdes:
        metrics = run_pde(pde, seed=args.seed, iters=args.iters,
                          adam_iters=args.adam_iters, use_scan=args.scan)
        results[pde] = metrics
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"  [saved {args.out}]", flush=True)

    print(f"\nDone. Results: {args.out}", flush=True)


if __name__ == '__main__':
    main()
