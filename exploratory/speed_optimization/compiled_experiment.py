#!/usr/bin/env python3
"""torch.compile-optimized PINNsFormer training loop benchmark.

Strategy
--------
Compile the MODEL with torch.compile(model, mode="reduce-overhead") to speed up
the forward pass.  The closure itself (LBFGS + autograd.grad with create_graph=True)
is intentionally left uncompiled — torch.compile interacts poorly with the
repeated closure re-entry that LBFGS performs and with the higher-order autograd
graph that create_graph=True builds.

Forward-pass cost breakdown (per closure call):
  * model(x_res, t_res)     – residual points
  * model(x_upper, t_upper) – upper boundary
  * model(x_lower, t_lower) – lower boundary
  * model(x_left,  t_left)  – initial condition
  = 4 forward calls per closure × ~15 closure calls per LBFGS step
  → compiling the forward pass alone captures the dominant compute cost.

Usage
-----
    python scripts/compiled_experiment.py --pde convection
    python scripts/compiled_experiment.py --pde burgers
    python scripts/compiled_experiment.py --pde allen_cahn

The script runs four experiments in sequence for the chosen PDE:
    1. baseline_2head  – uncompiled (reference wall-clock)
    2. baseline_2head  – compiled   (torch.compile forward)
    3. het_A_4head     – uncompiled (reference wall-clock)
    4. het_A_4head     – compiled   (torch.compile forward)

It prints a speedup ratio and saves all metrics to results/compiled_results.json.

PyTorch version note
---------------------
Designed for PyTorch >= 2.0.  With mode="reduce-overhead" the first few LBFGS
iterations pay a compilation overhead; the benchmark accounts for this by
reporting both total wall-time and per-iteration time after warm-up.
On a T4 GPU (compute capability 7.5) this mode compiles to Triton kernels where
possible and falls back gracefully.
"""

import sys
import os
import time
import json
import argparse
import warnings

# Repo root on sys.path so model imports resolve correctly
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
from torch.optim import LBFGS

import scipy.io
from scipy.interpolate import RegularGridInterpolator

from util import get_data, make_time_sequence, get_n_params
from model.pinnsformer import PINNsformer
from model.pinnsformer_hetero import PINNsformerHetero

# ---------------------------------------------------------------------------
# Hyper-parameters
# ---------------------------------------------------------------------------
GRID_TRAIN  = 51
GRID_TEST   = 101
NUM_STEP    = 5
STEP_DT     = 1e-4
D_MODEL     = 32
D_HIDDEN    = 512
N_LAYERS    = 1
SEED        = 42
LBFGS_MAX_ITER = 20   # max inner iterations per LBFGS step; default is 20

# PDE domain & reference file config
PDE_CONFIG = {
    "convection": {
        "x_range": [0, 2 * np.pi],
        "t_range": [0, 1],
        "ref_mat": os.path.join(REPO_ROOT, "demo", "convection", "convection.mat"),
        "ref_key": "u",
        "ref_shape": (101, 101),          # (t, x) layout in mat file
        "ref_t_range": [0, 1],
        "ref_x_range": [0, 2 * np.pi],
    },
    "burgers": {
        "x_range": [-1, 1],
        "t_range": [0, 1],
        "ref_mat": os.path.join(REPO_ROOT, "demo", "burgers", "burgers.mat"),
        "ref_key": "usol",
        "ref_shape": (101, 256),           # (t, x) layout; will be interpolated
        "ref_t_range": [0, 1],
        "ref_x_range": [-1, 1],
    },
    "allen_cahn": {
        "x_range": [-1, 1],
        "t_range": [0, 1],
        "ref_mat": os.path.join(REPO_ROOT, "demo", "allen_cahn", "allen_cahn.mat"),
        "ref_key": "u",
        "ref_shape": (101, 101),
        "ref_t_range": [0, 1],
        "ref_x_range": [-1, 1],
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


def make_baseline(device: str) -> PINNsformer:
    model = PINNsformer(d_out=1, d_model=D_MODEL, d_hidden=D_HIDDEN,
                        N=N_LAYERS, heads=2)
    model.apply(init_weights)
    return model.to(device)


def make_het_a(device: str) -> PINNsformerHetero:
    kernel_config = [
        ("identity",  "identity"),
        ("relu",      "relu"),
        ("square",    "square"),
        ("learnable", "learnable"),
    ]
    model = PINNsformerHetero(d_out=1, d_model=D_MODEL, d_hidden=D_HIDDEN,
                               N=N_LAYERS, heads=4, kernel_config=kernel_config)
    model.apply(init_weights)
    return model.to(device)


def build_tensors(pde: str, device: str):
    """Return the input tensors (requires_grad=True) for training."""
    cfg = PDE_CONFIG[pde]
    res, b_left, b_right, b_upper, b_lower = get_data(
        cfg["x_range"], cfg["t_range"], GRID_TRAIN, GRID_TRAIN
    )
    res     = make_time_sequence(res,     num_step=NUM_STEP, step=STEP_DT)
    b_left  = make_time_sequence(b_left,  num_step=NUM_STEP, step=STEP_DT)
    b_upper = make_time_sequence(b_upper, num_step=NUM_STEP, step=STEP_DT)
    b_lower = make_time_sequence(b_lower, num_step=NUM_STEP, step=STEP_DT)

    def to_tensor(arr):
        return torch.tensor(arr, dtype=torch.float32, requires_grad=True).to(device)

    res     = to_tensor(res)
    b_left  = to_tensor(b_left)
    b_upper = to_tensor(b_upper)
    b_lower = to_tensor(b_lower)

    x_res,   t_res   = res[:, :, 0:1],    res[:, :, 1:2]
    x_left,  t_left  = b_left[:, :, 0:1], b_left[:, :, 1:2]
    x_upper, t_upper = b_upper[:, :, 0:1], b_upper[:, :, 1:2]
    x_lower, t_lower = b_lower[:, :, 0:1], b_lower[:, :, 1:2]

    return x_res, t_res, x_left, t_left, x_upper, t_upper, x_lower, t_lower


def build_test_tensors(pde: str, device: str):
    cfg = PDE_CONFIG[pde]
    res_test, _, _, _, _ = get_data(
        cfg["x_range"], cfg["t_range"], GRID_TEST, GRID_TEST
    )
    res_test = make_time_sequence(res_test, num_step=NUM_STEP, step=STEP_DT)
    return torch.tensor(res_test, dtype=torch.float32).to(device)


# ---------------------------------------------------------------------------
# PDE residual closures
# ---------------------------------------------------------------------------

def make_closure_convection(model, optim,
                             x_res, t_res,
                             x_upper, t_upper,
                             x_lower, t_lower,
                             x_left,  t_left,
                             beta: float = 50.0):
    """u_t + beta * u_x = 0, periodic BC, IC: u(x,0) = sin(x)."""
    def closure():
        optim.zero_grad()
        pred_res   = model(x_res,   t_res)
        pred_upper = model(x_upper, t_upper)
        pred_lower = model(x_lower, t_lower)
        pred_left  = model(x_left,  t_left)

        u_x = torch.autograd.grad(
            pred_res, x_res, grad_outputs=torch.ones_like(pred_res),
            retain_graph=True, create_graph=True
        )[0]
        u_t = torch.autograd.grad(
            pred_res, t_res, grad_outputs=torch.ones_like(pred_res),
            retain_graph=True, create_graph=True
        )[0]

        loss_res = torch.mean((u_t + beta * u_x) ** 2)
        loss_bc  = torch.mean((pred_upper - pred_lower) ** 2)
        loss_ic  = torch.mean((pred_left[:, 0] - torch.sin(x_left[:, 0])) ** 2)

        loss = loss_res + loss_bc + loss_ic
        loss.backward()
        return loss

    return closure


def make_closure_burgers(model, optim,
                          x_res, t_res,
                          x_upper, t_upper,
                          x_lower, t_lower,
                          x_left,  t_left,
                          nu: float = 0.01 / np.pi):
    """u_t + u * u_x - nu * u_xx = 0, Dirichlet BC = 0, IC: u(x,0) = -sin(pi*x)."""
    def closure():
        optim.zero_grad()
        pred_res   = model(x_res,   t_res)
        pred_upper = model(x_upper, t_upper)
        pred_lower = model(x_lower, t_lower)
        pred_left  = model(x_left,  t_left)

        u_x = torch.autograd.grad(
            pred_res, x_res, grad_outputs=torch.ones_like(pred_res),
            retain_graph=True, create_graph=True
        )[0]
        u_xx = torch.autograd.grad(
            u_x, x_res, grad_outputs=torch.ones_like(u_x),
            retain_graph=True, create_graph=True
        )[0]
        u_t = torch.autograd.grad(
            pred_res, t_res, grad_outputs=torch.ones_like(pred_res),
            retain_graph=True, create_graph=True
        )[0]

        loss_res = torch.mean((u_t + pred_res * u_x - nu * u_xx) ** 2)
        loss_bc  = torch.mean(pred_upper ** 2) + torch.mean(pred_lower ** 2)
        loss_ic  = torch.mean((pred_left[:, 0] - (-torch.sin(np.pi * x_left[:, 0]))) ** 2)

        loss = loss_res + loss_bc + loss_ic
        loss.backward()
        return loss

    return closure


def make_closure_allen_cahn(model, optim,
                              x_res, t_res,
                              x_upper, t_upper,
                              x_lower, t_lower,
                              x_left,  t_left,
                              eps: float = 0.01):
    """u_t - eps * u_xx - 5*u + 5*u^3 = 0, BC = -1, IC: u(x,0) = x^2 * cos(pi*x)."""
    def closure():
        optim.zero_grad()
        pred_res   = model(x_res,   t_res)
        pred_upper = model(x_upper, t_upper)
        pred_lower = model(x_lower, t_lower)
        pred_left  = model(x_left,  t_left)

        u_x = torch.autograd.grad(
            pred_res, x_res, grad_outputs=torch.ones_like(pred_res),
            retain_graph=True, create_graph=True
        )[0]
        u_xx = torch.autograd.grad(
            u_x, x_res, grad_outputs=torch.ones_like(u_x),
            retain_graph=True, create_graph=True
        )[0]
        u_t = torch.autograd.grad(
            pred_res, t_res, grad_outputs=torch.ones_like(pred_res),
            retain_graph=True, create_graph=True
        )[0]

        loss_res = torch.mean((u_t - eps * u_xx - 5 * pred_res + 5 * pred_res ** 3) ** 2)
        loss_bc  = torch.mean((pred_upper - (-1.0)) ** 2) + torch.mean((pred_lower - (-1.0)) ** 2)
        ic_target = x_left[:, 0] ** 2 * torch.cos(np.pi * x_left[:, 0])
        loss_ic  = torch.mean((pred_left[:, 0] - ic_target) ** 2)

        loss = loss_res + loss_bc + loss_ic
        loss.backward()
        return loss

    return closure


CLOSURE_FACTORY = {
    "convection": make_closure_convection,
    "burgers":    make_closure_burgers,
    "allen_cahn": make_closure_allen_cahn,
}


# ---------------------------------------------------------------------------
# Reference solution loading & L2 error
# ---------------------------------------------------------------------------

def load_reference(pde: str):
    """Load the .mat reference solution.  Returns (u_ref, x_ref, t_ref) or None."""
    cfg = PDE_CONFIG[pde]
    mat_path = cfg["ref_mat"]
    if not os.path.exists(mat_path):
        print(f"  [warn] reference file not found: {mat_path}")
        return None

    mat = scipy.io.loadmat(mat_path)
    key = cfg["ref_key"]

    if key not in mat:
        # Try common alternative keys
        for k in ["u", "usol", "uu", "sol"]:
            if k in mat:
                key = k
                break
        else:
            print(f"  [warn] key '{cfg['ref_key']}' not in mat file. Keys: {list(mat.keys())}")
            return None

    u_ref = mat[key]
    shape = cfg["ref_shape"]

    # Determine orientation: shape is (nt, nx) or (nx, nt) — try both
    if u_ref.shape == shape:
        u_ref = u_ref  # (nt, nx)
    elif u_ref.shape == (shape[1], shape[0]):
        u_ref = u_ref.T
    else:
        # Flatten and reshape to (nt, nx) best effort
        u_ref = u_ref.reshape(shape[0], -1)[:, :shape[1]]

    nt, nx = u_ref.shape
    t_ref = np.linspace(cfg["ref_t_range"][0], cfg["ref_t_range"][1], nt)
    x_ref = np.linspace(cfg["ref_x_range"][0], cfg["ref_x_range"][1], nx)
    return u_ref, x_ref, t_ref


def compute_rl2(model, pde: str, device: str) -> float | None:
    """Evaluate relative L2 error on 101x101 grid against reference solution."""
    ref = load_reference(pde)
    if ref is None:
        return None

    u_ref, x_ref, t_ref = ref
    cfg = PDE_CONFIG[pde]

    res_test = build_test_tensors(pde, device)
    x_test = res_test[:, :, 0:1]
    t_test = res_test[:, :, 1:2]

    model.eval()
    with torch.no_grad():
        pred = model(x_test, t_test)[:, 0:1].cpu().numpy()
    model.train()

    # pred shape: (N, 1) where N = GRID_TEST^2, flattened row-major from meshgrid
    pred = pred.reshape(GRID_TEST, GRID_TEST)  # (nt, nx) order from get_data

    # Interpolate reference to our test grid
    interp = RegularGridInterpolator(
        (t_ref, x_ref), u_ref, method="linear", bounds_error=False, fill_value=None
    )
    t_eval = np.linspace(cfg["t_range"][0], cfg["t_range"][1], GRID_TEST)
    x_eval = np.linspace(cfg["x_range"][0], cfg["x_range"][1], GRID_TEST)
    tt, xx = np.meshgrid(t_eval, x_eval, indexing="ij")
    pts = np.stack([tt.ravel(), xx.ravel()], axis=-1)
    u_eval = interp(pts).reshape(GRID_TEST, GRID_TEST)

    rl2 = float(np.sqrt(np.sum((u_eval - pred) ** 2) / (np.sum(u_eval ** 2) + 1e-10)))
    return rl2


# ---------------------------------------------------------------------------
# Core training routine
# ---------------------------------------------------------------------------

def run_experiment(
    name: str,
    pde: str,
    model: nn.Module,
    device: str,
    num_iters: int,
    use_compile: bool,
) -> dict:
    """Train with LBFGS + torch.compile (optional), return timing & error metrics."""
    set_seed(SEED)

    # Optionally compile the model's forward pass.
    # We do NOT compile the closure — autograd.grad(create_graph=True) + LBFGS
    # re-entry breaks torch.compile's graph capture.
    if use_compile:
        print(f"  Compiling model with torch.compile(mode='reduce-overhead') …")
        try:
            compiled_model = torch.compile(model, mode="reduce-overhead")
        except Exception as e:
            warnings.warn(f"torch.compile failed ({e}); falling back to eager.")
            compiled_model = model
    else:
        compiled_model = model

    # Build input tensors
    x_res, t_res, x_left, t_left, x_upper, t_upper, x_lower, t_lower = \
        build_tensors(pde, device)

    optim = LBFGS(
        compiled_model.parameters(),
        line_search_fn="strong_wolfe",
        max_iter=LBFGS_MAX_ITER,
    )

    closure_fn = CLOSURE_FACTORY[pde](
        compiled_model, optim,
        x_res, t_res,
        x_upper, t_upper,
        x_lower, t_lower,
        x_left,  t_left,
    )

    losses = []
    iter_times = []

    print(f"\n{'='*65}")
    print(f"  Experiment : {name}")
    print(f"  PDE        : {pde}")
    print(f"  Compiled   : {use_compile}")
    print(f"  Device     : {device}")
    print(f"  Iters      : {num_iters}")
    print(f"{'='*65}")

    # Warm-up sync so CUDA lazy init doesn't skew first iteration
    if device != "cpu":
        torch.cuda.synchronize(device)

    total_t0 = time.perf_counter()

    for i in range(num_iters):
        iter_t0 = time.perf_counter()
        loss = optim.step(closure_fn)
        if device != "cpu":
            torch.cuda.synchronize(device)
        iter_t1 = time.perf_counter()

        losses.append(loss.item())
        iter_times.append(iter_t1 - iter_t0)

        if (i + 1) % max(1, num_iters // 10) == 0 or i == 0:
            elapsed = time.perf_counter() - total_t0
            print(f"  iter {i+1:4d}/{num_iters}  loss={loss.item():.6e}  "
                  f"iter_time={iter_times[-1]:.3f}s  total={elapsed:.1f}s")

    total_wall = time.perf_counter() - total_t0

    # Per-iter stats (exclude first iter warmup for compiled mode)
    warmup_iters = 2 if use_compile else 0
    stable_times = iter_times[warmup_iters:]
    mean_iter_s  = float(np.mean(stable_times))  if stable_times else float(np.mean(iter_times))
    std_iter_s   = float(np.std(stable_times))   if stable_times else 0.0

    print(f"\n  Total wall-clock : {total_wall:.2f}s")
    print(f"  Mean iter time   : {mean_iter_s:.3f}s  (±{std_iter_s:.3f}s, "
          f"excl. first {warmup_iters} warm-up iters)")
    print(f"  Final loss       : {losses[-1]:.6e}")

    # Evaluate accuracy
    rl2 = compute_rl2(compiled_model, pde, device)
    if rl2 is not None:
        print(f"  Relative L2 err  : {rl2:.6f}")

    return {
        "name":           name,
        "pde":            pde,
        "compiled":       use_compile,
        "device":         device,
        "num_iters":      num_iters,
        "n_params":       get_n_params(model),
        "total_wall_s":   total_wall,
        "mean_iter_s":    mean_iter_s,
        "std_iter_s":     std_iter_s,
        "warmup_iters":   warmup_iters,
        "final_loss":     float(losses[-1]),
        "losses":         [float(l) for l in losses],
        "iter_times_s":   [float(t) for t in iter_times],
        "rl2":            rl2,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="torch.compile benchmark for PINNsFormer")
    parser.add_argument("--pde", choices=["convection", "burgers", "allen_cahn"],
                        default="convection",
                        help="PDE to solve (default: convection)")
    parser.add_argument("--iters", type=int, default=500,
                        help="Number of LBFGS outer iterations (default: 500)")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device (default: cuda; falls back to cpu if unavailable)")
    parser.add_argument("--no-compile", action="store_true",
                        help="Skip compiled runs (only run uncompiled baselines)")
    args = parser.parse_args()

    # Device selection with graceful fallback
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA not available — falling back to cpu.")
        device = "cpu"
    else:
        device = args.device

    pde       = args.pde
    num_iters = args.iters

    print(f"\nPINNsFormer torch.compile benchmark")
    print(f"  torch version : {torch.__version__}")
    print(f"  PDE           : {pde}")
    print(f"  Iterations    : {num_iters}")
    print(f"  Device        : {device}")
    if device != "cpu":
        print(f"  GPU           : {torch.cuda.get_device_name(device)}")
        cap = torch.cuda.get_device_capability(device)
        print(f"  Compute cap   : {cap[0]}.{cap[1]}")
    print()

    # Check torch.compile availability
    compile_available = hasattr(torch, "compile")
    if not compile_available:
        warnings.warn("torch.compile not available in this PyTorch version; "
                      "compiled runs will use eager mode.")

    all_results = []

    # ------------------------------------------------------------------ #
    # Experiment 1: baseline 2-head, uncompiled
    # ------------------------------------------------------------------ #
    set_seed(SEED)
    m_base_uncmp = make_baseline(device)
    r1 = run_experiment(
        name="baseline_2head_uncompiled",
        pde=pde,
        model=m_base_uncmp,
        device=device,
        num_iters=num_iters,
        use_compile=False,
    )
    all_results.append(r1)

    # ------------------------------------------------------------------ #
    # Experiment 2: baseline 2-head, compiled
    # ------------------------------------------------------------------ #
    if not args.no_compile and compile_available:
        set_seed(SEED)
        m_base_cmp = make_baseline(device)
        r2 = run_experiment(
            name="baseline_2head_compiled",
            pde=pde,
            model=m_base_cmp,
            device=device,
            num_iters=num_iters,
            use_compile=True,
        )
        all_results.append(r2)
    else:
        r2 = None

    # ------------------------------------------------------------------ #
    # Experiment 3: het_A 4-head, uncompiled
    # ------------------------------------------------------------------ #
    set_seed(SEED)
    m_het_uncmp = make_het_a(device)
    r3 = run_experiment(
        name="het_A_4head_uncompiled",
        pde=pde,
        model=m_het_uncmp,
        device=device,
        num_iters=num_iters,
        use_compile=False,
    )
    all_results.append(r3)

    # ------------------------------------------------------------------ #
    # Experiment 4: het_A 4-head, compiled
    # ------------------------------------------------------------------ #
    if not args.no_compile and compile_available:
        set_seed(SEED)
        m_het_cmp = make_het_a(device)
        r4 = run_experiment(
            name="het_A_4head_compiled",
            pde=pde,
            model=m_het_cmp,
            device=device,
            num_iters=num_iters,
            use_compile=True,
        )
        all_results.append(r4)
    else:
        r4 = None

    # ------------------------------------------------------------------ #
    # Summary table
    # ------------------------------------------------------------------ #
    print(f"\n{'='*65}")
    print("SUMMARY")
    print(f"{'='*65}")
    print(f"  {'Experiment':<35}  {'Wall(s)':>8}  {'Iter(s)':>8}  {'Loss':>12}  {'RL2':>8}")
    print(f"  {'-'*35}  {'-'*8}  {'-'*8}  {'-'*12}  {'-'*8}")
    for r in all_results:
        rl2_str = f"{r['rl2']:.4f}" if r["rl2"] is not None else "  N/A  "
        print(f"  {r['name']:<35}  {r['total_wall_s']:>8.1f}  "
              f"{r['mean_iter_s']:>8.3f}  {r['final_loss']:>12.4e}  {rl2_str:>8}")

    # Speedup ratios
    speedup_rows = []
    print(f"\n  Speedup ratios (uncompiled / compiled, stable iters):")
    for uncompiled, compiled in [(r1, r2), (r3, r4)]:
        if compiled is not None:
            wall_speedup = uncompiled["total_wall_s"] / compiled["total_wall_s"]
            iter_speedup = uncompiled["mean_iter_s"]  / compiled["mean_iter_s"]
            label = uncompiled["name"].replace("_uncompiled", "")
            print(f"    {label:<30}: wall={wall_speedup:.2f}x  iter={iter_speedup:.2f}x")
            speedup_rows.append({
                "model":         label,
                "wall_speedup":  wall_speedup,
                "iter_speedup":  iter_speedup,
            })

    # ------------------------------------------------------------------ #
    # Save results
    # ------------------------------------------------------------------ #
    results_dir = os.path.join(REPO_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, "compiled_results.json")

    output = {
        "meta": {
            "pde":            pde,
            "num_iters":      num_iters,
            "device":         device,
            "torch_version":  torch.__version__,
            "grid_train":     GRID_TRAIN,
            "grid_test":      GRID_TEST,
            "d_model":        D_MODEL,
            "d_hidden":       D_HIDDEN,
            "n_layers":       N_LAYERS,
            "lbfgs_max_iter": LBFGS_MAX_ITER,
        },
        "experiments": all_results,
        "speedups":    speedup_rows,
    }

    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"\nResults saved to {out_path}")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
