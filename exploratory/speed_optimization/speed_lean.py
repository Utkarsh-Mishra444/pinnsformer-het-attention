#!/usr/bin/env python3
"""Lean speed benchmark for PINNsFormer — only techniques that actually work.

Tested on L4 GPU:
  - torch.compile: DEAD for PINNs (crashes on double backward / create_graph=True)
  - Batched forward: confirmed 1.29x speedup

This script tests 5 configurations:
  1. LBFGS baseline (no opts)        — 100 iters
  2. LBFGS + batched forward         — 100 iters
  3. LBFGS + batched + AMP           — 100 iters
  4. Adam  + batched + AMP           — 500 iters
  5. Adam  + batched + AMP + grad accum — 500 iters

Uses the ORIGINAL PINNsformer (nn.MHA, 2 heads) for all experiments.
NO torch.compile anywhere.

Usage:
    python scripts/speed_lean.py
    python scripts/speed_lean.py --device cpu   # fallback
"""

import sys
import os
import time
import json
import argparse
import warnings
from contextlib import nullcontext

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
from torch.optim import LBFGS, Adam

import scipy.io
from scipy.interpolate import RegularGridInterpolator

from util import get_data, make_time_sequence, get_n_params
from model.pinnsformer import PINNsformer

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
GRID_TRAIN   = 51
GRID_TEST    = 101
NUM_STEP     = 5
STEP_DT      = 1e-4
D_MODEL      = 32
D_HIDDEN     = 512
N_LAYERS     = 1
N_HEADS      = 2
SEED         = 42
BETA         = 50.0
LBFGS_MAX_ITER = 20  # inner iters per LBFGS step

PDE_CONFIG = {
    "x_range": [0, 2 * np.pi],
    "t_range": [0, 1],
    "ref_mat": os.path.join(REPO_ROOT, "demo", "convection", "convection.mat"),
    "ref_key": "u",
    "ref_shape": (101, 101),
    "ref_t_range": [0, 1],
    "ref_x_range": [0, 2 * np.pi],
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


def make_model(device: str) -> PINNsformer:
    """Create the original PINNsformer (nn.MHA, 2 heads)."""
    model = PINNsformer(
        d_out=1, d_model=D_MODEL, d_hidden=D_HIDDEN,
        N=N_LAYERS, heads=N_HEADS,
    )
    model.apply(init_weights)
    return model.to(device)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def build_train_data(device: str):
    """Precompute all training tensors on GPU. Returns dict."""
    cfg = PDE_CONFIG
    res, b_left, b_right, b_upper, b_lower = get_data(
        cfg["x_range"], cfg["t_range"], GRID_TRAIN, GRID_TRAIN
    )

    res     = make_time_sequence(res,     num_step=NUM_STEP, step=STEP_DT)
    b_left  = make_time_sequence(b_left,  num_step=NUM_STEP, step=STEP_DT)
    b_upper = make_time_sequence(b_upper, num_step=NUM_STEP, step=STEP_DT)
    b_lower = make_time_sequence(b_lower, num_step=NUM_STEP, step=STEP_DT)

    def to_gpu(arr):
        return torch.tensor(arr, dtype=torch.float32, requires_grad=True, device=device)

    res_t     = to_gpu(res)
    b_left_t  = to_gpu(b_left)
    b_upper_t = to_gpu(b_upper)
    b_lower_t = to_gpu(b_lower)

    data = {
        "x_res":   res_t[:, :, 0:1],    "t_res":   res_t[:, :, 1:2],
        "x_left":  b_left_t[:, :, 0:1], "t_left":  b_left_t[:, :, 1:2],
        "x_upper": b_upper_t[:, :, 0:1],"t_upper": b_upper_t[:, :, 1:2],
        "x_lower": b_lower_t[:, :, 0:1],"t_lower": b_lower_t[:, :, 1:2],
    }

    n_r = res_t.shape[0]
    n_u = b_upper_t.shape[0]
    n_l = b_lower_t.shape[0]
    n_left = b_left_t.shape[0]
    data["split_sizes"] = [n_r, n_u, n_l, n_left]

    # Pre-allocate grad_outputs
    data["ones_res"] = torch.ones(n_r, NUM_STEP, 1, device=device, dtype=torch.float32)

    # IC target: sin(x) at t=0, detached
    data["ic_target"] = torch.sin(data["x_left"][:, 0]).detach()

    return data


def build_test_data(device: str):
    cfg = PDE_CONFIG
    res_test, _, _, _, _ = get_data(
        cfg["x_range"], cfg["t_range"], GRID_TEST, GRID_TEST
    )
    res_test = make_time_sequence(res_test, num_step=NUM_STEP, step=STEP_DT)
    return torch.tensor(res_test, dtype=torch.float32, device=device)


# ---------------------------------------------------------------------------
# Reference solution & evaluation
# ---------------------------------------------------------------------------

def load_reference():
    cfg = PDE_CONFIG
    mat_path = cfg["ref_mat"]
    if not os.path.exists(mat_path):
        return None
    mat = scipy.io.loadmat(mat_path)
    key = cfg["ref_key"]
    if key not in mat:
        for k in ["u", "usol", "uu", "sol"]:
            if k in mat:
                key = k
                break
        else:
            return None
    u_ref = mat[key]
    shape = cfg["ref_shape"]
    if u_ref.shape == shape:
        pass
    elif u_ref.shape == (shape[1], shape[0]):
        u_ref = u_ref.T
    else:
        u_ref = u_ref.reshape(shape[0], -1)[:, :shape[1]]
    nt, nx = u_ref.shape
    t_ref = np.linspace(cfg["ref_t_range"][0], cfg["ref_t_range"][1], nt)
    x_ref = np.linspace(cfg["ref_x_range"][0], cfg["ref_x_range"][1], nx)
    return u_ref, x_ref, t_ref


def compute_rl2(model, device: str) -> float:
    ref = load_reference()
    if ref is None:
        return None
    u_ref, x_ref, t_ref = ref

    res_test = build_test_data(device)
    x_test = res_test[:, :, 0:1]
    t_test = res_test[:, :, 1:2]

    model.eval()
    with torch.no_grad():
        pred = model(x_test, t_test)[:, 0:1].cpu().numpy()
    model.train()

    pred = pred.reshape(GRID_TEST, GRID_TEST)

    cfg = PDE_CONFIG
    interp = RegularGridInterpolator(
        (t_ref, x_ref), u_ref, method="linear",
        bounds_error=False, fill_value=None
    )
    t_eval = np.linspace(cfg["t_range"][0], cfg["t_range"][1], GRID_TEST)
    x_eval = np.linspace(cfg["x_range"][0], cfg["x_range"][1], GRID_TEST)
    tt, xx = np.meshgrid(t_eval, x_eval, indexing="ij")
    pts = np.stack([tt.ravel(), xx.ravel()], axis=-1)
    u_eval = interp(pts).reshape(GRID_TEST, GRID_TEST)

    rl2 = float(np.sqrt(np.sum((u_eval - pred) ** 2) / (np.sum(u_eval ** 2) + 1e-10)))
    return rl2


# ---------------------------------------------------------------------------
# Closure factories
# ---------------------------------------------------------------------------

def compute_pinn_loss(model, data, use_batch: bool, use_amp: bool, beta: float = BETA):
    """Shared loss computation for both LBFGS and Adam.

    Returns the scalar loss tensor with full computation graph attached.
    """
    x_res      = data["x_res"]
    t_res      = data["t_res"]
    x_upper    = data["x_upper"]
    t_upper    = data["t_upper"]
    x_lower    = data["x_lower"]
    t_lower    = data["t_lower"]
    x_left     = data["x_left"]
    t_left     = data["t_left"]
    split_sizes = data["split_sizes"]
    ones_res    = data["ones_res"]
    ic_target   = data["ic_target"]

    amp_ctx = torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()

    if use_batch:
        # Single batched forward pass (4 calls -> 1)
        x_all = torch.cat([x_res, x_upper, x_lower, x_left], dim=0)
        t_all = torch.cat([t_res, t_upper, t_lower, t_left], dim=0)
        with amp_ctx:
            pred_all = model(x_all, t_all)
        pred_res, pred_upper, pred_lower, pred_left = torch.split(
            pred_all, split_sizes, dim=0
        )
    else:
        # 4 separate forward passes (baseline)
        with amp_ctx:
            pred_res   = model(x_res,   t_res)
            pred_upper = model(x_upper, t_upper)
            pred_lower = model(x_lower, t_lower)
            pred_left  = model(x_left,  t_left)

    # Derivatives ALWAYS in float32 (PINNs need numerical stability here)
    pred_res_f32 = pred_res.float()
    u_x = torch.autograd.grad(
        pred_res_f32, x_res, grad_outputs=ones_res,
        retain_graph=True, create_graph=True
    )[0]
    u_t = torch.autograd.grad(
        pred_res_f32, t_res, grad_outputs=ones_res,
        retain_graph=True, create_graph=True
    )[0]

    loss_res = torch.mean((u_t + beta * u_x) ** 2)
    loss_bc  = torch.mean((pred_upper.float() - pred_lower.float()) ** 2)
    loss_ic  = torch.mean((pred_left.float()[:, 0] - ic_target) ** 2)

    loss = loss_res + loss_bc + loss_ic
    return loss


def make_lbfgs_closure(model, optim, data, use_batch: bool, use_amp: bool):
    """LBFGS closure — recomputes graph each call (required for line search)."""
    def closure():
        optim.zero_grad()
        loss = compute_pinn_loss(model, data, use_batch, use_amp)
        loss.backward()
        return loss
    return closure


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_experiment(config: dict, device: str) -> dict:
    """Run a single experiment and return timing + accuracy results."""
    name       = config["name"]
    optimizer  = config["optimizer"]       # "lbfgs" or "adam"
    num_iters  = config["num_iters"]
    use_batch  = config["use_batch"]
    use_amp    = config["use_amp"]
    grad_accum = config.get("grad_accum_steps", 1)  # for experiment 5

    set_seed(SEED)
    model = make_model(device)
    n_params = get_n_params(model)

    if device != "cpu":
        torch.backends.cudnn.benchmark = True

    data = build_train_data(device)

    # --- Optimizer ---
    if optimizer == "lbfgs":
        optim = LBFGS(
            model.parameters(),
            line_search_fn="strong_wolfe",
            max_iter=LBFGS_MAX_ITER,
        )
        closure_fn = make_lbfgs_closure(model, optim, data, use_batch, use_amp)
    elif optimizer == "adam":
        optim = Adam(model.parameters(), lr=1e-3)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer}")

    # --- Print header ---
    print(f"\n{'='*70}")
    print(f"  Experiment : {name}")
    print(f"  Optimizer  : {optimizer.upper()}" +
          (f" (grad_accum={grad_accum})" if grad_accum > 1 else ""))
    print(f"  Iters      : {num_iters}")
    print(f"  Batched fwd: {use_batch}")
    print(f"  AMP        : {use_amp}")
    print(f"  Params     : {n_params:,}")
    print(f"  Device     : {device}")
    print(f"{'='*70}")

    losses = []
    iter_times = []

    if device != "cpu":
        torch.cuda.synchronize(device)

    total_t0 = time.perf_counter()

    for i in range(num_iters):
        if device != "cpu":
            torch.cuda.synchronize(device)
        iter_t0 = time.perf_counter()

        if optimizer == "lbfgs":
            loss = optim.step(closure_fn)

        elif optimizer == "adam" and grad_accum == 1:
            # Standard Adam step
            optim.zero_grad()
            loss = compute_pinn_loss(model, data, use_batch, use_amp)
            loss.backward()
            optim.step()

        elif optimizer == "adam" and grad_accum > 1:
            # Gradient accumulation: split the batch into grad_accum chunks
            # and accumulate gradients. For PINNs this means we run the full
            # loss computation grad_accum times with 1/grad_accum scaling,
            # mimicking a larger effective batch while keeping memory low.
            # In practice this tests if Adam + more frequent updates helps.
            optim.zero_grad()
            for accum_step in range(grad_accum):
                loss = compute_pinn_loss(model, data, use_batch, use_amp)
                scaled_loss = loss / grad_accum
                scaled_loss.backward()
            optim.step()

        if device != "cpu":
            torch.cuda.synchronize(device)
        iter_t1 = time.perf_counter()

        losses.append(float(loss.item()))
        iter_times.append(iter_t1 - iter_t0)

        # Progress: print at 10 evenly spaced points + first iter
        report_every = max(1, num_iters // 10)
        if (i + 1) % report_every == 0 or i == 0:
            elapsed = time.perf_counter() - total_t0
            eta_s = (elapsed / (i + 1)) * (num_iters - i - 1)
            print(f"  iter {i+1:4d}/{num_iters}  loss={losses[-1]:.6e}  "
                  f"iter={iter_times[-1]:.4f}s  elapsed={elapsed:.1f}s  "
                  f"ETA={eta_s:.1f}s")

    total_wall = time.perf_counter() - total_t0

    # Exclude first 3 iters for stable timing (warmup)
    warmup = min(3, num_iters - 1)
    stable_times = iter_times[warmup:]
    mean_iter = float(np.mean(stable_times))
    std_iter  = float(np.std(stable_times))

    # Project to 500 LBFGS-equivalent iters
    if optimizer == "lbfgs":
        projected_500 = mean_iter * 500
    else:
        # Adam iters are much cheaper; project the actual wall time
        projected_500 = total_wall  # already ran the intended number of iters

    # Evaluate accuracy
    rl2 = compute_rl2(model, device)

    # --- Summary ---
    print(f"\n  --- Results: {name} ---")
    print(f"  Total wall time  : {total_wall:.1f}s ({total_wall/60:.2f} min)")
    print(f"  Mean iter (stable): {mean_iter:.4f}s (+/- {std_iter:.4f}s)")
    print(f"  Final loss       : {losses[-1]:.6e}")
    if optimizer == "lbfgs":
        print(f"  Projected 500 it : {projected_500:.1f}s ({projected_500/60:.1f} min)")
    if rl2 is not None:
        print(f"  Relative L2 error: {rl2:.6f}")

    result = {
        "name":            name,
        "optimizer":       optimizer,
        "num_iters":       num_iters,
        "use_batch":       use_batch,
        "use_amp":         use_amp,
        "grad_accum":      grad_accum,
        "total_wall_s":    round(total_wall, 3),
        "mean_iter_s":     round(mean_iter, 5),
        "std_iter_s":      round(std_iter, 5),
        "projected_500_s": round(projected_500, 1),
        "projected_500_min": round(projected_500 / 60, 2),
        "final_loss":      losses[-1],
        "rl2":             rl2,
        "n_params":        n_params,
        "losses":          losses,
        "iter_times_s":    [round(t, 5) for t in iter_times],
    }

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Lean PINNsFormer speed benchmark")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--lbfgs-iters", type=int, default=100,
                        help="LBFGS outer iterations (default: 100)")
    parser.add_argument("--adam-iters", type=int, default=500,
                        help="Adam iterations (default: 500)")
    parser.add_argument("--skip", type=str, default="",
                        help="Comma-separated experiment numbers to skip (e.g., '4,5')")
    args = parser.parse_args()

    # Device
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA not available, falling back to cpu.")
        device = "cpu"
    else:
        device = args.device

    skip = set(int(x) for x in args.skip.split(",") if x.strip())

    # --- Header ---
    print(f"\n{'='*70}")
    print(f"  PINNsFormer LEAN SPEED BENCHMARK")
    print(f"  torch   : {torch.__version__}")
    print(f"  device  : {device}")
    if device != "cpu":
        print(f"  GPU     : {torch.cuda.get_device_name(device)}")
        cap = torch.cuda.get_device_capability(device)
        print(f"  compute : {cap[0]}.{cap[1]}")
        mem = torch.cuda.get_device_properties(device).total_mem / 1e9
        print(f"  VRAM    : {mem:.1f} GB")
    print(f"  model   : PINNsformer (nn.MHA, {N_HEADS} heads)")
    print(f"  compile : DISABLED (crashes with double backward)")
    print(f"{'='*70}")

    # --- Define experiments ---
    experiments = [
        {
            "num": 1,
            "name": "1_lbfgs_baseline",
            "optimizer": "lbfgs",
            "num_iters": args.lbfgs_iters,
            "use_batch": False,
            "use_amp": False,
        },
        {
            "num": 2,
            "name": "2_lbfgs_batched",
            "optimizer": "lbfgs",
            "num_iters": args.lbfgs_iters,
            "use_batch": True,
            "use_amp": False,
        },
        {
            "num": 3,
            "name": "3_lbfgs_batched_amp",
            "optimizer": "lbfgs",
            "num_iters": args.lbfgs_iters,
            "use_batch": True,
            "use_amp": True,
        },
        {
            "num": 4,
            "name": "4_adam_batched_amp",
            "optimizer": "adam",
            "num_iters": args.adam_iters,
            "use_batch": True,
            "use_amp": True,
        },
        {
            "num": 5,
            "name": "5_adam_batched_amp_gradaccum4",
            "optimizer": "adam",
            "num_iters": args.adam_iters,
            "use_batch": True,
            "use_amp": True,
            "grad_accum_steps": 4,
        },
    ]

    # --- Run ---
    all_results = []
    for exp in experiments:
        if exp["num"] in skip:
            print(f"\n  [SKIP] Experiment {exp['num']}: {exp['name']}")
            continue
        result = run_experiment(exp, device)
        all_results.append(result)

        # Clear CUDA cache between experiments
        if device != "cpu":
            torch.cuda.empty_cache()

    # --- Summary table ---
    print(f"\n\n{'='*90}")
    print("  SUMMARY")
    print(f"{'='*90}")
    print(f"  {'#':<3} {'Name':<35} {'Optim':<6} {'Iters':>5} "
          f"{'Wall(s)':>8} {'s/iter':>8} {'Proj500':>10} {'Loss':>12} {'rL2':>8}")
    print(f"  {'-'*3} {'-'*35} {'-'*6} {'-'*5} "
          f"{'-'*8} {'-'*8} {'-'*10} {'-'*12} {'-'*8}")

    for r in all_results:
        rl2_str = f"{r['rl2']:.4f}" if r.get("rl2") is not None else "  N/A"
        proj_str = f"{r['projected_500_min']:.1f}min"
        print(f"  {r['name'][0]:<3} {r['name']:<35} {r['optimizer']:<6} "
              f"{r['num_iters']:>5} {r['total_wall_s']:>8.1f} "
              f"{r['mean_iter_s']:>8.4f} {proj_str:>10} "
              f"{r['final_loss']:>12.4e} {rl2_str:>8}")

    # --- Speedup ratios vs baseline ---
    if len(all_results) >= 2:
        base = all_results[0]
        base_iter = base["mean_iter_s"]
        base_proj = base["projected_500_s"]

        print(f"\n  Speedup vs baseline ({base['name']}):")
        for r in all_results[1:]:
            # For LBFGS experiments: compare s/iter
            # For Adam experiments: compare projected 500-equivalent wall time
            iter_ratio = base_iter / r["mean_iter_s"] if r["mean_iter_s"] > 0 else 0
            proj_ratio = base_proj / r["projected_500_s"] if r["projected_500_s"] > 0 else 0
            print(f"    {r['name']:<35}: "
                  f"s/iter={iter_ratio:.2f}x  "
                  f"proj500={proj_ratio:.2f}x  "
                  f"({r['projected_500_min']:.1f}min vs {base_proj/60:.1f}min)")

    # --- Known L4 baseline comparison ---
    if all_results:
        l4_baseline_min = 20.6  # known: 2.47s/iter * 500 = 20.6 min
        print(f"\n  Reference (known L4 baseline): {l4_baseline_min:.1f}min for 500 iters (2.47 s/iter)")
        for r in all_results:
            ratio = (l4_baseline_min * 60) / r["projected_500_s"] if r["projected_500_s"] > 0 else 0
            print(f"    {r['name']:<35}: {r['projected_500_min']:.1f}min  "
                  f"({ratio:.2f}x vs L4 baseline)")

    # --- Save results ---
    results_dir = os.path.join(REPO_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, "speed_lean.json")

    output = {
        "meta": {
            "script":         "speed_lean.py",
            "pde":            "convection",
            "beta":           BETA,
            "grid_train":     GRID_TRAIN,
            "grid_test":      GRID_TEST,
            "d_model":        D_MODEL,
            "d_hidden":       D_HIDDEN,
            "n_layers":       N_LAYERS,
            "n_heads":        N_HEADS,
            "model":          "PINNsformer (original, nn.MHA)",
            "lbfgs_max_iter": LBFGS_MAX_ITER,
            "seed":           SEED,
            "torch_version":  torch.__version__,
            "device":         device,
            "gpu":            torch.cuda.get_device_name(device) if device != "cpu" else "N/A",
            "note":           "torch.compile DISABLED — crashes with create_graph=True double backward",
        },
        "experiments": all_results,
    }

    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"\n  Results saved to: {out_path}")
    print(f"{'='*90}\n")


if __name__ == "__main__":
    main()
