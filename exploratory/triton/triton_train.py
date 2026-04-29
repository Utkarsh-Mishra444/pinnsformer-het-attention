#!/usr/bin/env python3
"""Triton-fused PINNsFormer training for convection PDE with speedup measurement.

This script benchmarks three model configurations on the convection PDE:
  1. BASELINE:     Original PINNsformer (nn.MHA, standard WaveAct, 4 separate fwd)
  2. BATCHED:      Original PINNsformer + batched forward (1 fwd instead of 4)
  3. FUSED:        PINNsformerFused (Triton WaveAct) + batched forward
  4. FUSED+COMPILE: PINNsformerFused + batched forward + torch.compile on model

The Triton fused kernels provide:
  - FusedWaveAct: sin+cos+fma in one kernel launch (~20 per forward pass)
  - Fused residual: (u_t + beta*u_x)^2 in one kernel (inference path)
  - torch.compile fusion: when used with compile, the compiler can further
    fuse WaveAct operations with surrounding ops

Key insight: For PINN training with create_graph=True, the autograd overhead
dominates (90% of closure time). The Triton kernels help the forward pass
and the non-grad residual assembly. The biggest real speedup comes from:
  (a) Batched forward: 4 fwd calls -> 1  (confirmed 1.29x on L4)
  (b) FusedWaveAct: eliminates 40+ kernel launches per forward
  (c) torch.compile: fuses remaining elementwise ops in the model

Usage (Colab L4 / any CUDA GPU):
    python scripts/triton_train.py                       # full benchmark
    python scripts/triton_train.py --iters 50            # quick test
    python scripts/triton_train.py --only fused          # run only fused config
    python scripts/triton_train.py --only baseline       # run only baseline
    python scripts/triton_train.py --device cpu           # CPU fallback (no Triton)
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
from torch.optim import LBFGS

import scipy.io
from scipy.interpolate import RegularGridInterpolator

from util import get_data, make_time_sequence, get_n_params
from model.pinnsformer import PINNsformer
from model.triton_kernels import (
    PINNsformerFused,
    FusedWaveAct,
    fused_convection_residual_mse,
    HAS_TRITON,
    benchmark_waveact,
    benchmark_residual,
)

# ---------------------------------------------------------------------------
# Constants (match existing experiments for apples-to-apples comparison)
# ---------------------------------------------------------------------------
GRID_TRAIN     = 51
GRID_TEST      = 101
NUM_STEP       = 5
STEP_DT        = 1e-4
D_MODEL        = 32
D_HIDDEN       = 512
N_LAYERS       = 1
N_HEADS        = 2
SEED           = 42
BETA           = 50.0
LBFGS_MAX_ITER = 20

PDE_CONFIG = {
    "x_range":     [0, 2 * np.pi],
    "t_range":     [0, 1],
    "ref_mat":     os.path.join(REPO_ROOT, "demo", "convection", "convection.mat"),
    "ref_key":     "u",
    "ref_shape":   (101, 101),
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


def make_baseline_model(device):
    """Original PINNsformer (standard WaveAct, nn.MHA, 2 heads)."""
    model = PINNsformer(d_out=1, d_model=D_MODEL, d_hidden=D_HIDDEN,
                        N=N_LAYERS, heads=N_HEADS)
    model.apply(init_weights)
    return model.to(device)


def make_fused_model(device):
    """PINNsformerFused (FusedWaveAct activations)."""
    model = PINNsformerFused(d_out=1, d_model=D_MODEL, d_hidden=D_HIDDEN,
                             N=N_LAYERS, heads=N_HEADS)
    model.apply(init_weights)
    return model.to(device)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def build_train_data(device):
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
        "x_res":   res_t[:, :, 0:1],     "t_res":   res_t[:, :, 1:2],
        "x_left":  b_left_t[:, :, 0:1],  "t_left":  b_left_t[:, :, 1:2],
        "x_upper": b_upper_t[:, :, 0:1], "t_upper": b_upper_t[:, :, 1:2],
        "x_lower": b_lower_t[:, :, 0:1], "t_lower": b_lower_t[:, :, 1:2],
    }

    n_r    = res_t.shape[0]
    n_u    = b_upper_t.shape[0]
    n_l    = b_lower_t.shape[0]
    n_left = b_left_t.shape[0]
    data["split_sizes"] = [n_r, n_u, n_l, n_left]
    data["ones_res"] = torch.ones(n_r, NUM_STEP, 1, device=device, dtype=torch.float32)
    data["ic_target"] = torch.sin(data["x_left"][:, 0]).detach()

    return data


def build_test_data(device):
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
        for k in ["u", "usol"]:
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


def compute_rl2(model, device):
    ref = load_reference()
    if ref is None:
        return None
    u_ref, x_ref, t_ref = ref
    cfg = PDE_CONFIG

    res_test = build_test_data(device)
    x_test = res_test[:, :, 0:1]
    t_test = res_test[:, :, 1:2]

    model.eval()
    with torch.no_grad():
        pred = model(x_test, t_test)[:, 0:1].cpu().numpy()
    model.train()
    pred = pred.reshape(GRID_TEST, GRID_TEST)

    interp = RegularGridInterpolator(
        (t_ref, x_ref), u_ref, method="linear",
        bounds_error=False, fill_value=None
    )
    t_eval = np.linspace(cfg["t_range"][0], cfg["t_range"][1], GRID_TEST)
    x_eval = np.linspace(cfg["x_range"][0], cfg["x_range"][1], GRID_TEST)
    tt, xx = np.meshgrid(t_eval, x_eval, indexing="ij")
    pts = np.stack([tt.ravel(), xx.ravel()], axis=-1)
    u_eval = interp(pts).reshape(GRID_TEST, GRID_TEST)

    return float(np.sqrt(np.sum((u_eval - pred) ** 2) / (np.sum(u_eval ** 2) + 1e-10)))


# ---------------------------------------------------------------------------
# Loss computation
# ---------------------------------------------------------------------------

def compute_pinn_loss(model, data, use_batch=True, beta=BETA):
    """Convection PDE loss: u_t + beta*u_x = 0."""
    x_res      = data["x_res"]
    t_res      = data["t_res"]
    x_upper    = data["x_upper"]
    t_upper    = data["t_upper"]
    x_lower    = data["x_lower"]
    t_lower    = data["t_lower"]
    x_left     = data["x_left"]
    t_left     = data["t_left"]
    ones_res   = data["ones_res"]
    ic_target  = data["ic_target"]

    if use_batch:
        x_all = torch.cat([x_res, x_upper, x_lower, x_left], dim=0)
        t_all = torch.cat([t_res, t_upper, t_lower, t_left], dim=0)
        pred_all = model(x_all, t_all)
        pred_res, pred_upper, pred_lower, pred_left = torch.split(
            pred_all, data["split_sizes"], dim=0
        )
    else:
        pred_res   = model(x_res,   t_res)
        pred_upper = model(x_upper, t_upper)
        pred_lower = model(x_lower, t_lower)
        pred_left  = model(x_left,  t_left)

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

    return loss_res + loss_bc + loss_ic


def make_closure(model, optim, data, use_batch=True):
    def closure():
        optim.zero_grad()
        loss = compute_pinn_loss(model, data, use_batch=use_batch)
        loss.backward()
        return loss
    return closure


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_experiment(config, device):
    name       = config["name"]
    model_type = config["model_type"]  # "baseline" or "fused"
    use_batch  = config["use_batch"]
    use_compile = config.get("use_compile", False)
    num_iters  = config["num_iters"]

    set_seed(SEED)

    # Build model
    if model_type == "baseline":
        model = make_baseline_model(device)
    elif model_type == "fused":
        model = make_fused_model(device)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    n_params = get_n_params(model)

    # Optionally compile
    if use_compile:
        try:
            model = torch.compile(model, mode="reduce-overhead")
            compiled_ok = True
        except Exception as e:
            warnings.warn(f"torch.compile failed: {e}")
            compiled_ok = False
    else:
        compiled_ok = False

    data = build_train_data(device)

    optim = LBFGS(
        model.parameters(),
        line_search_fn="strong_wolfe",
        max_iter=LBFGS_MAX_ITER,
    )

    closure_fn = make_closure(model, optim, data, use_batch=use_batch)

    # --- Header ---
    print(f"\n{'='*70}")
    print(f"  Experiment : {name}")
    print(f"  Model      : {model_type}")
    print(f"  Batched fwd: {use_batch}")
    print(f"  Compiled   : {use_compile} (ok={compiled_ok})")
    print(f"  Iters      : {num_iters}")
    print(f"  Params     : {n_params:,}")
    print(f"  Triton     : {HAS_TRITON}")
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

        loss = optim.step(closure_fn)

        if device != "cpu":
            torch.cuda.synchronize(device)
        iter_t1 = time.perf_counter()

        losses.append(float(loss.item()))
        iter_times.append(iter_t1 - iter_t0)

        report_every = max(1, num_iters // 10)
        if (i + 1) % report_every == 0 or i == 0:
            elapsed = time.perf_counter() - total_t0
            eta_s = (elapsed / (i + 1)) * (num_iters - i - 1)
            print(f"  iter {i+1:4d}/{num_iters}  loss={losses[-1]:.6e}  "
                  f"iter={iter_times[-1]:.4f}s  elapsed={elapsed:.1f}s  "
                  f"ETA={eta_s:.1f}s")

    total_wall = time.perf_counter() - total_t0

    # Stable timing (exclude first 3 warmup iters)
    warmup = min(3, num_iters - 1)
    stable = iter_times[warmup:]
    mean_iter = float(np.mean(stable))
    std_iter  = float(np.std(stable))
    projected_500 = mean_iter * 500

    # Evaluate
    rl2 = compute_rl2(model, device)

    print(f"\n  --- Results: {name} ---")
    print(f"  Total wall   : {total_wall:.1f}s ({total_wall/60:.2f} min)")
    print(f"  Mean iter    : {mean_iter:.4f}s (+/- {std_iter:.4f}s)")
    print(f"  Final loss   : {losses[-1]:.6e}")
    print(f"  Proj 500 iter: {projected_500:.1f}s ({projected_500/60:.1f} min)")
    if rl2 is not None:
        print(f"  Relative L2  : {rl2:.6f}")

    return {
        "name":              name,
        "model_type":        model_type,
        "use_batch":         use_batch,
        "use_compile":       use_compile,
        "compiled_ok":       compiled_ok if use_compile else None,
        "num_iters":         num_iters,
        "n_params":          n_params,
        "total_wall_s":      round(total_wall, 3),
        "mean_iter_s":       round(mean_iter, 5),
        "std_iter_s":        round(std_iter, 5),
        "projected_500_s":   round(projected_500, 1),
        "projected_500_min": round(projected_500 / 60, 2),
        "final_loss":        losses[-1],
        "rl2":               rl2,
        "losses":            losses,
        "iter_times_s":      [round(t, 5) for t in iter_times],
    }


# ---------------------------------------------------------------------------
# Microbenchmarks
# ---------------------------------------------------------------------------

def run_microbenchmarks(device):
    """Run WaveAct and residual microbenchmarks before the main experiments."""
    print(f"\n{'='*70}")
    print("  MICROBENCHMARKS")
    print(f"{'='*70}")

    print("\n  --- WaveAct (batch=2601, seq=5, d_model=32) ---")
    wb = benchmark_waveact(device=device)
    for k, v in wb.items():
        if isinstance(v, float):
            print(f"    {k:>20s}: {v:.4f}")
        elif v is not None:
            print(f"    {k:>20s}: {v}")

    print("\n  --- Convection residual (batch=2601, seq=5) ---")
    rb = benchmark_residual(device=device)
    for k, v in rb.items():
        if isinstance(v, float):
            print(f"    {k:>20s}: {v:.4f}")
        elif v is not None:
            print(f"    {k:>20s}: {v}")

    return {"waveact": wb, "residual": rb}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Triton-fused PINNsFormer training benchmark"
    )
    parser.add_argument("--iters", type=int, default=100,
                        help="LBFGS outer iterations per experiment (default: 100)")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device (default: cuda)")
    parser.add_argument("--only", type=str, default=None,
                        choices=["baseline", "batched", "fused", "compiled"],
                        help="Run only this configuration")
    parser.add_argument("--skip-microbench", action="store_true",
                        help="Skip microbenchmarks")
    parser.add_argument("--skip-compile", action="store_true",
                        help="Skip the torch.compile experiment (can crash with create_graph)")
    args = parser.parse_args()

    # Device
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA not available, falling back to cpu")
        device = "cpu"
    else:
        device = args.device

    # --- Header ---
    print(f"\n{'='*70}")
    print(f"  TRITON-FUSED PINNsFormer TRAINING BENCHMARK")
    print(f"{'='*70}")
    print(f"  torch         : {torch.__version__}")
    print(f"  triton        : {'available' if HAS_TRITON else 'NOT AVAILABLE (fallback to PyTorch)'}")
    print(f"  device        : {device}")
    if device != "cpu":
        print(f"  GPU           : {torch.cuda.get_device_name(device)}")
        cap = torch.cuda.get_device_capability(device)
        print(f"  compute cap   : {cap[0]}.{cap[1]}")
        mem = torch.cuda.get_device_properties(device).total_mem / 1e9
        print(f"  VRAM          : {mem:.1f} GB")
    print(f"  PDE           : convection (u_t + {BETA}*u_x = 0)")
    print(f"  grid          : {GRID_TRAIN}x{GRID_TRAIN} -> batch={GRID_TRAIN**2}")
    print(f"  seq_len       : {NUM_STEP}")
    print(f"  d_model       : {D_MODEL}")
    print(f"  LBFGS iters   : {args.iters}")
    print(f"{'='*70}")

    # --- Microbenchmarks ---
    micro = None
    if not args.skip_microbench and device != "cpu":
        micro = run_microbenchmarks(device)

    # --- Define experiments ---
    experiments = []

    if args.only is None or args.only == "baseline":
        experiments.append({
            "name":       "1_baseline_4fwd",
            "model_type": "baseline",
            "use_batch":  False,
            "num_iters":  args.iters,
        })

    if args.only is None or args.only == "batched":
        experiments.append({
            "name":       "2_baseline_batched",
            "model_type": "baseline",
            "use_batch":  True,
            "num_iters":  args.iters,
        })

    if args.only is None or args.only == "fused":
        experiments.append({
            "name":       "3_fused_batched",
            "model_type": "fused",
            "use_batch":  True,
            "num_iters":  args.iters,
        })

    if not args.skip_compile and (args.only is None or args.only == "compiled"):
        experiments.append({
            "name":        "4_fused_batched_compiled",
            "model_type":  "fused",
            "use_batch":   True,
            "use_compile": True,
            "num_iters":   args.iters,
        })

    # --- Run experiments ---
    all_results = []
    for exp in experiments:
        result = run_experiment(exp, device)
        all_results.append(result)

        if device != "cpu":
            torch.cuda.empty_cache()

    # --- Summary ---
    print(f"\n\n{'='*95}")
    print("  SUMMARY")
    print(f"{'='*95}")
    print(f"  {'#':<3} {'Name':<30} {'Model':<10} {'Batch':>5} "
          f"{'Wall(s)':>8} {'s/iter':>8} {'Proj500':>10} {'Loss':>12} {'rL2':>8}")
    print(f"  {'-'*3} {'-'*30} {'-'*10} {'-'*5} "
          f"{'-'*8} {'-'*8} {'-'*10} {'-'*12} {'-'*8}")

    for r in all_results:
        rl2_str = f"{r['rl2']:.4f}" if r.get("rl2") is not None else "  N/A"
        proj_str = f"{r['projected_500_min']:.1f}min"
        batch_str = "yes" if r["use_batch"] else "no"
        print(f"  {r['name'][0]:<3} {r['name']:<30} {r['model_type']:<10} "
              f"{batch_str:>5} {r['total_wall_s']:>8.1f} "
              f"{r['mean_iter_s']:>8.4f} {proj_str:>10} "
              f"{r['final_loss']:>12.4e} {rl2_str:>8}")

    # --- Speedup table ---
    if len(all_results) >= 2:
        base = all_results[0]
        base_iter = base["mean_iter_s"]
        base_proj = base["projected_500_s"]

        print(f"\n  Speedup vs {base['name']}:")
        for r in all_results[1:]:
            iter_speedup = base_iter / r["mean_iter_s"] if r["mean_iter_s"] > 0 else 0
            proj_speedup = base_proj / r["projected_500_s"] if r["projected_500_s"] > 0 else 0
            print(f"    {r['name']:<30}: "
                  f"s/iter={iter_speedup:.3f}x  "
                  f"proj500={proj_speedup:.3f}x  "
                  f"({r['projected_500_min']:.1f}min vs {base_proj/60:.1f}min)")

    # --- Known L4 baseline comparison ---
    if all_results:
        l4_ref_min = 20.6
        print(f"\n  Reference (known L4 baseline): {l4_ref_min:.1f}min for 500 iters (2.47 s/iter)")
        for r in all_results:
            ratio = (l4_ref_min * 60) / r["projected_500_s"] if r["projected_500_s"] > 0 else 0
            print(f"    {r['name']:<30}: {r['projected_500_min']:.1f}min  "
                  f"({ratio:.2f}x vs L4 baseline)")

    # --- Save results ---
    results_dir = os.path.join(REPO_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, "triton_train_results.json")

    output = {
        "meta": {
            "script":          "triton_train.py",
            "pde":             "convection",
            "beta":            BETA,
            "grid_train":      GRID_TRAIN,
            "grid_test":       GRID_TEST,
            "d_model":         D_MODEL,
            "d_hidden":        D_HIDDEN,
            "n_layers":        N_LAYERS,
            "n_heads":         N_HEADS,
            "lbfgs_max_iter":  LBFGS_MAX_ITER,
            "seed":            SEED,
            "torch_version":   torch.__version__,
            "triton_available": HAS_TRITON,
            "device":          device,
            "gpu":             torch.cuda.get_device_name(device) if device != "cpu" else "N/A",
        },
        "microbenchmarks": micro,
        "experiments":     all_results,
    }

    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"\n  Results saved to: {out_path}")
    print(f"{'='*95}\n")


if __name__ == "__main__":
    main()
