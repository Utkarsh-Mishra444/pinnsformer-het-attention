#!/usr/bin/env python3
"""torch.func-based PINN training: PDE derivatives WITHOUT create_graph=True.

PROBLEM:
  Standard PINNs use autograd.grad(pred, x, create_graph=True) to compute
  PDE derivatives. The create_graph=True is needed so backward() can
  differentiate through the derivative computation. But this:
    - Blocks torch.compile (double backward not supported by Dynamo)
    - Blocks CUDA graphs (dynamic graph structure)
    - Blocks Triton (can't trace through autograd engine)

SOLUTION:
  torch.func (functorch) provides functional transforms that compute
  derivatives without building a second graph:
    - torch.func.grad: like jax.grad, returns a function computing gradients
    - torch.func.vmap: vectorizes over a batch dimension
    - torch.func.functional_call: stateless forward pass with explicit params

  The approach:
    1. Define u_single(params, buffers, x_scalar, t_scalar) that computes
       model output for a SINGLE (x,t) point
    2. Use torch.func.grad to get du/dx, du/dt (returns functions)
    3. Use torch.func.vmap to vectorize over all collocation points
    4. The result: vectorized derivatives, no create_graph=True
    5. This CAN be compiled with torch.compile

  For parameter gradients needed by the optimizer, we wrap the entire
  loss computation (which uses torch.func for PDE derivatives internally)
  inside a standard loss.backward(). Since the PDE derivatives are computed
  functionally (no graph), backward() only needs single-level differentiation.

Usage:
    python scripts/func_train.py                # run all benchmarks (50 iters)
    python scripts/func_train.py --iters 20     # quick test
    python scripts/func_train.py --device cpu    # force CPU
    python scripts/func_train.py --func-only     # only run torch.func approach

Expected: torch.func approach enables torch.compile on the FULL closure,
giving 2-5x speedup over create_graph=True on GPU.
"""

import sys
import os
import time
import json
import argparse
import warnings
import copy
from contextlib import nullcontext

# Avoid OpenMP duplicate library crash on macOS
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# Repo root on sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
from torch.optim import LBFGS

from util import get_data, make_time_sequence, get_n_params
from model.pinnsformer import PINNsformer

# torch.func imports
from torch.func import grad as func_grad
from torch.func import vmap, functional_call

# ---------------------------------------------------------------------------
# Hyper-parameters (match previous experiments for comparability)
# ---------------------------------------------------------------------------
GRID_TRAIN  = 51
GRID_TEST   = 101
NUM_STEP    = 5
STEP_DT     = 1e-4
D_MODEL     = 32
D_HIDDEN    = 512
N_LAYERS    = 1
N_HEADS     = 2
SEED        = 42
LBFGS_MAX_ITER = 20  # LBFGS inner iterations per step
BETA        = 50.0   # convection speed

PDE_CONFIG = {
    "convection": {
        "x_range": [0, 2 * np.pi],
        "t_range": [0, 1],
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0.01)


# ---------------------------------------------------------------------------
# Model factory — use the ORIGINAL PINNsformer (simpler, uses nn.MHA)
# This is cleaner for torch.func since nn.MHA is well-supported.
# ---------------------------------------------------------------------------

def make_model(device: str) -> PINNsformer:
    """Create standard PINNsformer model."""
    model = PINNsformer(
        d_out=1, d_model=D_MODEL, d_hidden=D_HIDDEN,
        N=N_LAYERS, heads=N_HEADS,
    )
    model.apply(init_weights)
    return model.to(device)


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def build_train_data(device: str):
    """Build all training tensors on device. Returns dict."""
    cfg = PDE_CONFIG["convection"]
    res, b_left, b_right, b_upper, b_lower = get_data(
        cfg["x_range"], cfg["t_range"], GRID_TRAIN, GRID_TRAIN
    )

    # Expand to pseudo-sequences
    res     = make_time_sequence(res,     num_step=NUM_STEP, step=STEP_DT)
    b_left  = make_time_sequence(b_left,  num_step=NUM_STEP, step=STEP_DT)
    b_upper = make_time_sequence(b_upper, num_step=NUM_STEP, step=STEP_DT)
    b_lower = make_time_sequence(b_lower, num_step=NUM_STEP, step=STEP_DT)

    def to_dev(arr, requires_grad=True):
        return torch.tensor(arr, dtype=torch.float32, device=device,
                            requires_grad=requires_grad)

    res_t     = to_dev(res)
    b_left_t  = to_dev(b_left)
    b_upper_t = to_dev(b_upper)
    b_lower_t = to_dev(b_lower)

    data = {
        "x_res":   res_t[:, :, 0:1],     "t_res":   res_t[:, :, 1:2],
        "x_left":  b_left_t[:, :, 0:1],  "t_left":  b_left_t[:, :, 1:2],
        "x_upper": b_upper_t[:, :, 0:1], "t_upper": b_upper_t[:, :, 1:2],
        "x_lower": b_lower_t[:, :, 0:1], "t_lower": b_lower_t[:, :, 1:2],
        "n_res":   res_t.shape[0],
        "n_upper": b_upper_t.shape[0],
        "n_lower": b_lower_t.shape[0],
        "n_left":  b_left_t.shape[0],
    }

    # Pre-allocate grad_outputs for standard approach
    data["ones_res"] = torch.ones(
        data["n_res"], NUM_STEP, 1, device=device, dtype=torch.float32
    )

    # IC target: sin(x) at t=0
    data["ic_target"] = torch.sin(data["x_left"][:, 0]).detach()

    # Flat residual coordinates for torch.func approach: (N,) scalars
    # We use only the FIRST timestep of the pseudo-sequence for PDE residual
    data["x_res_flat"] = res_t[:, 0, 0].detach().clone()   # (N_res,)
    data["t_res_flat"] = res_t[:, 0, 1].detach().clone()   # (N_res,)

    return data


# ---------------------------------------------------------------------------
# APPROACH 1: Standard autograd.grad with create_graph=True (baseline)
# ---------------------------------------------------------------------------

def make_closure_standard(model, optim, data, beta=BETA):
    """Standard PINN closure: autograd.grad with create_graph=True."""
    x_res, t_res     = data["x_res"], data["t_res"]
    x_upper, t_upper = data["x_upper"], data["t_upper"]
    x_lower, t_lower = data["x_lower"], data["t_lower"]
    x_left, t_left   = data["x_left"], data["t_left"]
    ones_res          = data["ones_res"]
    ic_target         = data["ic_target"]

    def closure():
        optim.zero_grad()

        pred_res   = model(x_res,   t_res)
        pred_upper = model(x_upper, t_upper)
        pred_lower = model(x_lower, t_lower)
        pred_left  = model(x_left,  t_left)

        # PDE derivatives via autograd.grad with create_graph=True
        u_x = torch.autograd.grad(
            pred_res, x_res, grad_outputs=ones_res,
            retain_graph=True, create_graph=True
        )[0]
        u_t = torch.autograd.grad(
            pred_res, t_res, grad_outputs=ones_res,
            retain_graph=True, create_graph=True
        )[0]

        loss_res = torch.mean((u_t + beta * u_x) ** 2)
        loss_bc  = torch.mean((pred_upper - pred_lower) ** 2)
        loss_ic  = torch.mean((pred_left[:, 0] - ic_target) ** 2)

        loss = loss_res + loss_bc + loss_ic
        loss.backward()
        return loss

    return closure


# ---------------------------------------------------------------------------
# APPROACH 2: torch.func — functional PDE derivatives, no create_graph
# ---------------------------------------------------------------------------

def make_closure_func(model, optim, data, beta=BETA):
    """torch.func closure: PDE derivatives via functional transforms.

    Key idea (mirrors the JAX approach):
      1. Extract model params/buffers as dicts
      2. Define u_single(x_scalar, t_scalar) -> scalar prediction
         using functional_call with the current params
      3. Use torch.func.grad to differentiate u_single w.r.t. x and t
      4. Use torch.func.vmap to vectorize over all residual points
      5. No create_graph=True anywhere

    The loss is computed using these functional derivatives, then
    loss.backward() computes parameter gradients via standard (single-level)
    backprop through the loss expression.
    """
    x_upper, t_upper = data["x_upper"], data["t_upper"]
    x_lower, t_lower = data["x_lower"], data["t_lower"]
    x_left, t_left   = data["x_left"], data["t_left"]
    ic_target         = data["ic_target"]

    x_res_flat = data["x_res_flat"]  # (N_res,) — detached
    t_res_flat = data["t_res_flat"]  # (N_res,) — detached

    # Time offsets for pseudo-sequence construction
    offsets = torch.arange(NUM_STEP, dtype=torch.float32,
                           device=x_res_flat.device) * STEP_DT

    def u_single(params, buffers, x_scalar, t_scalar):
        """Evaluate model at a single (x, t) point.

        Builds pseudo-sequence: {(x,t), (x,t+dt), ..., (x,t+4dt)}
        Feeds shape (1, NUM_STEP, 2) through model.
        Returns first timestep prediction as a scalar.
        """
        # x_scalar, t_scalar are 0-dim tensors
        x_seq = x_scalar.expand(NUM_STEP).reshape(1, NUM_STEP, 1)
        t_seq = (t_scalar + offsets).reshape(1, NUM_STEP, 1)
        # functional_call: stateless forward with explicit params and buffers
        pred = functional_call(model, (params, buffers), (x_seq, t_seq))
        return pred[0, 0, 0]  # scalar: first timestep, first (only) output dim

    # Derivative functions w.r.t. x (argnums=2) and t (argnums=3)
    du_dx_fn = func_grad(u_single, argnums=2)
    du_dt_fn = func_grad(u_single, argnums=3)

    # Combined: compute both derivatives in one call to avoid redundant work
    def u_and_derivs(params, buffers, x_scalar, t_scalar):
        """Compute du/dx and du/dt at a single point."""
        ux = du_dx_fn(params, buffers, x_scalar, t_scalar)
        ut = du_dt_fn(params, buffers, x_scalar, t_scalar)
        return ux, ut

    # Vectorize over batch dimension (maps over argnums 2,3 = x,t)
    u_and_derivs_batched = vmap(u_and_derivs, in_dims=(None, None, 0, 0))

    def closure():
        optim.zero_grad()

        # Get current params and buffers (these are live tensors with grad)
        params = dict(model.named_parameters())
        buffers = dict(model.named_buffers())

        # --- PDE residual via torch.func ---
        # u_and_derivs_batched maps over x_res_flat and t_res_flat
        # Returns (u_x, u_t) each of shape (N_res,)
        u_x, u_t = u_and_derivs_batched(params, buffers,
                                         x_res_flat, t_res_flat)

        loss_res = torch.mean((u_t + beta * u_x) ** 2)

        # --- BC and IC losses via standard forward (no derivatives needed) ---
        pred_upper = model(x_upper, t_upper)
        pred_lower = model(x_lower, t_lower)
        pred_left  = model(x_left,  t_left)

        loss_bc = torch.mean((pred_upper - pred_lower) ** 2)
        loss_ic = torch.mean((pred_left[:, 0] - ic_target) ** 2)

        loss = loss_res + loss_bc + loss_ic

        # Standard backward — single-level, no create_graph=True needed!
        # This differentiates the loss expression w.r.t. params.
        # The torch.func derivatives are computed values (not graph nodes),
        # but they were computed FROM params, so backward traces through
        # the vmap'd computation correctly.
        loss.backward()
        return loss

    return closure


# ---------------------------------------------------------------------------
# APPROACH 3: torch.func + torch.compile
# ---------------------------------------------------------------------------

def make_closure_func_compiled(model, optim, data, beta=BETA):
    """torch.func + torch.compile: compile the functional derivative computation.

    This is the holy grail: compiled PDE derivatives without create_graph.
    torch.compile CAN trace through torch.func transforms because they
    produce standard ops (no autograd engine calls).
    """
    x_upper, t_upper = data["x_upper"], data["t_upper"]
    x_lower, t_lower = data["x_lower"], data["t_lower"]
    x_left, t_left   = data["x_left"], data["t_left"]
    ic_target         = data["ic_target"]

    x_res_flat = data["x_res_flat"]
    t_res_flat = data["t_res_flat"]

    offsets = torch.arange(NUM_STEP, dtype=torch.float32,
                           device=x_res_flat.device) * STEP_DT

    def u_single(params, buffers, x_scalar, t_scalar):
        x_seq = x_scalar.expand(NUM_STEP).reshape(1, NUM_STEP, 1)
        t_seq = (t_scalar + offsets).reshape(1, NUM_STEP, 1)
        pred = functional_call(model, (params, buffers), (x_seq, t_seq))
        return pred[0, 0, 0]

    du_dx_fn = func_grad(u_single, argnums=2)
    du_dt_fn = func_grad(u_single, argnums=3)

    def u_and_derivs(params, buffers, x_scalar, t_scalar):
        ux = du_dx_fn(params, buffers, x_scalar, t_scalar)
        ut = du_dt_fn(params, buffers, x_scalar, t_scalar)
        return ux, ut

    u_and_derivs_batched = vmap(u_and_derivs, in_dims=(None, None, 0, 0))

    # Try to compile the batched derivative computation.
    # Use mode="default" for broadest compatibility; "reduce-overhead" uses
    # CUDA graphs which may conflict with vmap's dynamic dispatch on some
    # PyTorch versions.
    compile_ok = False
    try:
        u_and_derivs_compiled = torch.compile(
            u_and_derivs_batched,
            mode="default",
            fullgraph=False,  # allow graph breaks if needed
        )
        compile_ok = True
        print("  [torch.compile] Successfully compiled u_and_derivs_batched")
        print("  [torch.compile] NOTE: First closure call will be slow (compilation).")
        print("  [torch.compile] Subsequent calls will be fast.")
    except Exception as e:
        warnings.warn(f"  [torch.compile] Failed to compile derivative fn: {e}")
        u_and_derivs_compiled = u_and_derivs_batched

    def closure():
        optim.zero_grad()

        params = dict(model.named_parameters())
        buffers = dict(model.named_buffers())

        # Compiled functional derivatives
        u_x, u_t = u_and_derivs_compiled(params, buffers,
                                          x_res_flat, t_res_flat)

        loss_res = torch.mean((u_t + beta * u_x) ** 2)

        pred_upper = model(x_upper, t_upper)
        pred_lower = model(x_lower, t_lower)
        pred_left  = model(x_left,  t_left)

        loss_bc = torch.mean((pred_upper - pred_lower) ** 2)
        loss_ic = torch.mean((pred_left[:, 0] - ic_target) ** 2)

        loss = loss_res + loss_bc + loss_ic
        loss.backward()
        return loss

    return closure, compile_ok


# ---------------------------------------------------------------------------
# Reference solution & evaluation (simplified — no .mat file needed)
# ---------------------------------------------------------------------------

def compute_rl2_simple(model, device: str) -> float:
    """Compute relative L2 error using analytical solution for convection.

    For u_t + 50*u_x = 0 with IC u(x,0)=sin(x) and periodic BC on [0, 2pi],
    the exact solution is u(x,t) = sin(x - 50*t).
    """
    cfg = PDE_CONFIG["convection"]
    x_range, t_range = cfg["x_range"], cfg["t_range"]

    nx, nt = GRID_TEST, GRID_TEST
    x = np.linspace(x_range[0], x_range[1], nx)
    t = np.linspace(t_range[0], t_range[1], nt)
    x_mesh, t_mesh = np.meshgrid(x, t)

    # Exact solution
    u_exact = np.sin(x_mesh - BETA * t_mesh)

    # Model prediction
    res = np.stack([x_mesh, t_mesh], axis=-1).reshape(-1, 2)
    res_seq = make_time_sequence(res, num_step=NUM_STEP, step=STEP_DT)
    res_t = torch.tensor(res_seq, dtype=torch.float32, device=device)
    x_test = res_t[:, :, 0:1]
    t_test = res_t[:, :, 1:2]

    model.eval()
    with torch.no_grad():
        pred = model(x_test, t_test)[:, 0, 0].cpu().numpy()
    model.train()

    pred = pred.reshape(nt, nx)

    rl2 = float(np.sqrt(np.sum((u_exact - pred) ** 2) /
                         (np.sum(u_exact ** 2) + 1e-10)))
    return rl2


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_experiment(name: str, closure_factory, model, optim, data, device: str,
                   num_iters: int, warmup_iters: int = 2) -> dict:
    """Run training loop and collect timing."""
    is_cuda = device not in ("cpu", "mps")

    print(f"\n{'='*70}")
    print(f"  Experiment : {name}")
    print(f"  Device     : {device}")
    print(f"  Iters      : {num_iters}")
    print(f"  Params     : {get_n_params(model):,}")
    print(f"{'='*70}")

    losses = []
    iter_times = []

    if is_cuda:
        torch.cuda.synchronize(device)

    total_t0 = time.perf_counter()

    for i in range(num_iters):
        if is_cuda:
            torch.cuda.synchronize(device)
        iter_t0 = time.perf_counter()

        loss = optim.step(closure_factory)

        if is_cuda:
            torch.cuda.synchronize(device)
        iter_t1 = time.perf_counter()

        loss_val = float(loss.item()) if loss is not None else float('nan')
        losses.append(loss_val)
        iter_times.append(iter_t1 - iter_t0)

        if (i + 1) % max(1, num_iters // 10) == 0 or i == 0:
            elapsed = time.perf_counter() - total_t0
            eta_s = (elapsed / (i + 1)) * (num_iters - i - 1)
            print(f"  iter {i+1:4d}/{num_iters}  loss={loss_val:.6e}  "
                  f"iter={iter_times[-1]:.3f}s  elapsed={elapsed:.1f}s  "
                  f"ETA={eta_s/60:.1f}min")

    total_wall = time.perf_counter() - total_t0

    # Stable timing (skip warmup)
    warmup = min(warmup_iters, num_iters - 1)
    stable_times = iter_times[warmup:]
    mean_iter = float(np.mean(stable_times)) if stable_times else float(np.mean(iter_times))
    std_iter  = float(np.std(stable_times))  if stable_times else 0.0

    # Evaluate
    rl2 = compute_rl2_simple(model, device)

    print(f"\n  --- Results ---")
    print(f"  Total wall        : {total_wall:.1f}s ({total_wall/60:.1f}min)")
    print(f"  Mean iter (stable): {mean_iter:.3f}s (+/-{std_iter:.3f}s)")
    print(f"  Final loss        : {losses[-1]:.6e}")
    print(f"  Relative L2 error : {rl2:.6f}")

    result = {
        "name":          name,
        "device":        device,
        "n_params":      get_n_params(model),
        "num_iters":     num_iters,
        "total_wall_s":  total_wall,
        "mean_iter_s":   mean_iter,
        "std_iter_s":    std_iter,
        "final_loss":    losses[-1],
        "rl2":           rl2,
        "losses":        losses,
        "iter_times_s":  iter_times,
        "torch_version": torch.__version__,
    }
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="torch.func PINN training benchmark")
    parser.add_argument("--iters", type=int, default=50, help="LBFGS outer iterations")
    parser.add_argument("--device", type=str, default=None, help="Device (auto-detect if omitted)")
    parser.add_argument("--func-only", action="store_true", help="Only run torch.func approach")
    parser.add_argument("--standard-only", action="store_true", help="Only run standard approach")
    parser.add_argument("--no-compile", action="store_true", help="Skip compiled func approach")
    args = parser.parse_args()

    # Device selection
    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print(f"torch.func PINN Training Benchmark")
    print(f"===================================")
    print(f"PyTorch version : {torch.__version__}")
    print(f"Device          : {device}")
    print(f"Grid            : {GRID_TRAIN}x{GRID_TRAIN} ({GRID_TRAIN**2} residual points)")
    print(f"PDE             : convection (beta={BETA})")
    print(f"Model           : PINNsformer (d_model={D_MODEL}, d_hidden={D_HIDDEN})")
    print(f"Iterations      : {args.iters}")
    print(f"LBFGS max_iter  : {LBFGS_MAX_ITER}")

    results = {}

    # -----------------------------------------------------------------------
    # Experiment 1: Standard autograd.grad with create_graph=True
    # -----------------------------------------------------------------------
    if not args.func_only:
        set_seed(SEED)
        model_std = make_model(device)
        data = build_train_data(device)
        optim_std = LBFGS(model_std.parameters(), line_search_fn="strong_wolfe",
                          max_iter=LBFGS_MAX_ITER)
        closure_std = make_closure_standard(model_std, optim_std, data)

        results["standard"] = run_experiment(
            name="Standard (autograd.grad + create_graph=True)",
            closure_factory=closure_std,
            model=model_std, optim=optim_std, data=data,
            device=device, num_iters=args.iters,
        )

    # -----------------------------------------------------------------------
    # Experiment 2: torch.func (no compile)
    # -----------------------------------------------------------------------
    if not args.standard_only:
        set_seed(SEED)
        model_func = make_model(device)
        data = build_train_data(device)
        optim_func = LBFGS(model_func.parameters(), line_search_fn="strong_wolfe",
                           max_iter=LBFGS_MAX_ITER)
        closure_func = make_closure_func(model_func, optim_func, data)

        results["torch_func"] = run_experiment(
            name="torch.func (vmap + grad, no compile)",
            closure_factory=closure_func,
            model=model_func, optim=optim_func, data=data,
            device=device, num_iters=args.iters,
        )

    # -----------------------------------------------------------------------
    # Experiment 3: torch.func + torch.compile
    # -----------------------------------------------------------------------
    if not args.standard_only and not args.no_compile:
        set_seed(SEED)
        model_compiled = make_model(device)
        data = build_train_data(device)
        optim_compiled = LBFGS(model_compiled.parameters(),
                               line_search_fn="strong_wolfe",
                               max_iter=LBFGS_MAX_ITER)
        closure_compiled, compile_ok = make_closure_func_compiled(
            model_compiled, optim_compiled, data
        )

        results["torch_func_compiled"] = run_experiment(
            name="torch.func + torch.compile",
            closure_factory=closure_compiled,
            model=model_compiled, optim=optim_compiled, data=data,
            device=device, num_iters=args.iters,
        )
        results["torch_func_compiled"]["compile_ok"] = compile_ok

    # -----------------------------------------------------------------------
    # Summary comparison
    # -----------------------------------------------------------------------
    print(f"\n{'='*70}")
    print(f"  SUMMARY COMPARISON")
    print(f"{'='*70}")
    print(f"  {'Approach':<40s} {'s/iter':>8s} {'Loss':>12s} {'rL2':>10s}")
    print(f"  {'-'*40} {'-'*8} {'-'*12} {'-'*10}")

    baseline_time = None
    for key in ["standard", "torch_func", "torch_func_compiled"]:
        if key not in results:
            continue
        r = results[key]
        t = r["mean_iter_s"]
        if baseline_time is None:
            baseline_time = t
        speedup = baseline_time / t if t > 0 else float('inf')
        rl2_str = f"{r['rl2']:.6f}" if r['rl2'] is not None else "N/A"
        print(f"  {r['name']:<40s} {t:>7.3f}s {r['final_loss']:>12.4e} {rl2_str:>10s}"
              f"  ({speedup:.2f}x)")

    # -----------------------------------------------------------------------
    # Save results
    # -----------------------------------------------------------------------
    results_dir = os.path.join(REPO_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, "func_train_results.json")

    # Make JSON-serializable (convert numpy arrays)
    def to_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        return obj

    save_results = {}
    for key, r in results.items():
        save_results[key] = {k: to_serializable(v) for k, v in r.items()}

    with open(out_path, "w") as f:
        json.dump(save_results, f, indent=2, default=str)
    print(f"\n  Results saved to: {out_path}")

    return results


if __name__ == "__main__":
    main()
