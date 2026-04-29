#!/usr/bin/env python3
"""Speed-optimized PINNsFormer training for fast experiment iteration.

Optimizations applied (in order of expected impact):
  1. BATCHED FORWARD PASS — stack all 4 point sets (res, upper, lower, left)
     into one tensor, run model once, split outputs. Eliminates 3 of 4 forward
     calls per closure invocation (~2-3x speedup on forward portion).
  2. torch.compile — compile the model forward pass with mode="reduce-overhead".
     NOT the closure (LBFGS re-entry + create_graph=True breaks compilation).
  3. MIXED PRECISION — torch.autocast(float16) for the attention and FFN layers.
     Derivatives still computed in float32 (PINNs need this for stability).
     T4 tensor cores give ~2x throughput on float16 matmuls.
  4. PRECOMPUTED DATA — make_time_sequence computed once, all tensors pinned to
     GPU with requires_grad set properly. No reallocation in the hot loop.
  5. CUDA optimizations — cudnn benchmark mode, reduced Python overhead in
     closure, pre-allocated grad_outputs tensors.
  6. PROFILING — per-iteration breakdown of forward, autograd, backward, and
     LBFGS overhead. Profiler output saved alongside results.

Usage (Colab / GPU):
    python scripts/fast_train.py                    # full 500 iters
    python scripts/fast_train.py --iters 50         # quick test
    python scripts/fast_train.py --no-compile       # skip torch.compile
    python scripts/fast_train.py --no-amp           # skip mixed precision
    python scripts/fast_train.py --no-batch         # disable batched forward
    python scripts/fast_train.py --profile          # run torch.profiler trace
    python scripts/fast_train.py --baseline-only    # only run unoptimized baseline

Expected speedup: 2-4x wall-clock vs unoptimized (~27min -> ~8-12min on T4).
"""

import sys
import os
import time
import json
import argparse
import warnings
from contextlib import nullcontext

# Repo root on sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
from torch.optim import LBFGS

import scipy.io
from scipy.interpolate import RegularGridInterpolator

from util import get_data, make_time_sequence, get_n_params
from model.pinnsformer_hetero_fast import PINNsformerHeteroFast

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
SEED        = 42
LBFGS_MAX_ITER = 20  # LBFGS inner iterations per step

PDE_CONFIG = {
    "convection": {
        "x_range": [0, 2 * np.pi],
        "t_range": [0, 1],
        "ref_mat": os.path.join(REPO_ROOT, "demo", "convection", "convection.mat"),
        "ref_key": "u",
        "ref_shape": (101, 101),
        "ref_t_range": [0, 1],
        "ref_x_range": [0, 2 * np.pi],
        "beta": 50.0,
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
# Model factory
# ---------------------------------------------------------------------------

def make_identity_baseline(device: str) -> PINNsformerHeteroFast:
    """Identity-kernel 2-head model (matches nn.MHA baseline behavior)."""
    model = PINNsformerHeteroFast(
        d_out=1, d_model=D_MODEL, d_hidden=D_HIDDEN,
        N=N_LAYERS, heads=2,
        kernel_config=[("identity", "identity")] * 2,
    )
    model.apply(init_weights)
    return model.to(device)


# ---------------------------------------------------------------------------
# Data preparation — precompute everything once on GPU
# ---------------------------------------------------------------------------

def build_train_data(pde: str, device: str):
    """Build all training tensors. Returns a dict with everything precomputed."""
    cfg = PDE_CONFIG[pde]
    res, b_left, b_right, b_upper, b_lower = get_data(
        cfg["x_range"], cfg["t_range"], GRID_TRAIN, GRID_TRAIN
    )

    # make_time_sequence — computed ONCE, then cached on GPU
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
        # Individual tensors (for non-batched baseline)
        "x_res":   res_t[:, :, 0:1],    "t_res":   res_t[:, :, 1:2],
        "x_left":  b_left_t[:, :, 0:1], "t_left":  b_left_t[:, :, 1:2],
        "x_upper": b_upper_t[:, :, 0:1],"t_upper": b_upper_t[:, :, 1:2],
        "x_lower": b_lower_t[:, :, 0:1],"t_lower": b_lower_t[:, :, 1:2],
    }

    # Precompute shapes for batched forward
    data["n_res"]   = res_t.shape[0]
    data["n_upper"] = b_upper_t.shape[0]
    data["n_lower"] = b_lower_t.shape[0]
    data["n_left"]  = b_left_t.shape[0]

    # Batched input: stack all point sets along batch dimension
    # Order: [res, upper, lower, left] — split after forward pass
    x_all = torch.cat([
        data["x_res"], data["x_upper"], data["x_lower"], data["x_left"]
    ], dim=0)
    t_all = torch.cat([
        data["t_res"], data["t_upper"], data["t_lower"], data["t_left"]
    ], dim=0)
    data["x_all"] = x_all
    data["t_all"] = t_all

    # Split indices for unbatching
    n_r = data["n_res"]
    n_u = data["n_upper"]
    n_l = data["n_lower"]
    n_left = data["n_left"]
    data["split_sizes"] = [n_r, n_u, n_l, n_left]

    # Pre-allocate grad_outputs (avoids torch.ones_like allocation in hot loop)
    # For the residual portion only (autograd.grad target)
    data["ones_res"] = torch.ones(n_r, NUM_STEP, 1, device=device, dtype=torch.float32)

    # Pre-compute IC target: sin(x) for initial condition
    # IMPORTANT: .detach() because this is ground truth — we don't want gradients
    # flowing through it, and it must survive multiple backward() calls in LBFGS.
    data["ic_target"] = torch.sin(data["x_left"][:, 0]).detach()  # shape: (n_left, 1)

    return data


def build_test_data(pde: str, device: str):
    cfg = PDE_CONFIG[pde]
    res_test, _, _, _, _ = get_data(
        cfg["x_range"], cfg["t_range"], GRID_TEST, GRID_TEST
    )
    res_test = make_time_sequence(res_test, num_step=NUM_STEP, step=STEP_DT)
    return torch.tensor(res_test, dtype=torch.float32, device=device)


# ---------------------------------------------------------------------------
# Closure factories — standard (4 forward) vs batched (1 forward)
# ---------------------------------------------------------------------------

def make_closure_standard(model, optim, data, beta=50.0, use_amp=False):
    """Standard closure: 4 separate forward passes (unoptimized baseline)."""
    x_res, t_res     = data["x_res"], data["t_res"]
    x_upper, t_upper = data["x_upper"], data["t_upper"]
    x_lower, t_lower = data["x_lower"], data["t_lower"]
    x_left, t_left   = data["x_left"], data["t_left"]
    ones_res          = data["ones_res"]
    ic_target         = data["ic_target"]

    amp_ctx = lambda: torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()

    def closure():
        optim.zero_grad()

        with amp_ctx():
            pred_res   = model(x_res,   t_res)
            pred_upper = model(x_upper, t_upper)
            pred_lower = model(x_lower, t_lower)
            pred_left  = model(x_left,  t_left)

        # Derivatives ALWAYS in float32 (critical for PINN stability)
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
        loss.backward()
        return loss

    return closure


def make_closure_batched(model, optim, data, beta=50.0, use_amp=False):
    """Optimized closure: 1 batched forward pass for all 4 point sets.

    Key insight: the model forward(x, t) processes each batch element
    independently (no cross-batch attention). We stack all points along
    the batch dimension, run once, then split the output.

    This eliminates 3 of 4 forward pass calls per closure invocation.
    With ~15 closure calls per LBFGS step, that is 45 eliminated forward
    passes per outer iteration.

    NOTE: x_all/t_all are re-created inside the closure each call via
    torch.cat. This is necessary because LBFGS calls the closure multiple
    times per step (line search), and backward() frees the graph. The cat
    op must be in the fresh graph each time. The cat itself is negligible
    cost (~microseconds for these tensor sizes).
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

    amp_ctx = lambda: torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()

    def closure():
        optim.zero_grad()

        # Re-create batched input each closure call (cheap cat; required because
        # backward() frees the graph and LBFGS calls closure multiple times)
        x_all = torch.cat([x_res, x_upper, x_lower, x_left], dim=0)
        t_all = torch.cat([t_res, t_upper, t_lower, t_left], dim=0)

        # Single batched forward pass
        with amp_ctx():
            pred_all = model(x_all, t_all)

        # Split back into components
        pred_res, pred_upper, pred_lower, pred_left = torch.split(
            pred_all, split_sizes, dim=0
        )

        # Derivatives in float32 — use the x_res/t_res leaf tensors
        # (they are the first `n_res` elements of x_all/t_all, sharing storage)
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
        loss.backward()
        return loss

    return closure


# ---------------------------------------------------------------------------
# Reference solution & evaluation
# ---------------------------------------------------------------------------

def load_reference(pde: str):
    cfg = PDE_CONFIG[pde]
    mat_path = cfg["ref_mat"]
    if not os.path.exists(mat_path):
        print(f"  [warn] reference not found: {mat_path}")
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


def compute_rl2(model, pde: str, device: str) -> float:
    ref = load_reference(pde)
    if ref is None:
        return None

    u_ref, x_ref, t_ref = ref
    cfg = PDE_CONFIG[pde]

    res_test = build_test_data(pde, device)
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

    rl2 = float(np.sqrt(np.sum((u_eval - pred) ** 2) / (np.sum(u_eval ** 2) + 1e-10)))
    return rl2


# ---------------------------------------------------------------------------
# Timing-instrumented closure wrapper
# ---------------------------------------------------------------------------

class ClosureTimer:
    """Wraps a closure to collect per-call timing breakdown."""

    def __init__(self, model, optim, data, beta, use_amp, use_batch, device):
        self.device = device
        self.call_count = 0
        self.forward_times = []
        self.autograd_times = []
        self.backward_times = []

        # Build the instrumented closure inline for maximum control
        x_res       = data["x_res"]
        t_res       = data["t_res"]
        x_upper     = data["x_upper"]
        t_upper     = data["t_upper"]
        x_lower     = data["x_lower"]
        t_lower     = data["t_lower"]
        x_left      = data["x_left"]
        t_left      = data["t_left"]
        split_sizes = data["split_sizes"]
        ones_res    = data["ones_res"]
        ic_target   = data["ic_target"]

        amp_ctx = lambda: torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
        is_cuda = device != "cpu"
        timer = self

        def closure():
            optim.zero_grad()

            # --- Forward pass ---
            if is_cuda:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            if use_batch:
                # Re-create batched input each closure call (required: LBFGS
                # calls closure multiple times, backward frees the graph)
                x_all = torch.cat([x_res, x_upper, x_lower, x_left], dim=0)
                t_all = torch.cat([t_res, t_upper, t_lower, t_left], dim=0)
                with amp_ctx():
                    pred_all = model(x_all, t_all)
                pred_res, pred_upper, pred_lower, pred_left = torch.split(
                    pred_all, split_sizes, dim=0
                )
            else:
                with amp_ctx():
                    pred_res   = model(x_res,   t_res)
                    pred_upper = model(x_upper, t_upper)
                    pred_lower = model(x_lower, t_lower)
                    pred_left  = model(x_left,  t_left)

            if is_cuda:
                torch.cuda.synchronize(device)
            t1 = time.perf_counter()

            # --- Autograd (derivatives) ---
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

            if is_cuda:
                torch.cuda.synchronize(device)
            t2 = time.perf_counter()

            # --- Backward ---
            loss.backward()

            if is_cuda:
                torch.cuda.synchronize(device)
            t3 = time.perf_counter()

            timer.forward_times.append(t1 - t0)
            timer.autograd_times.append(t2 - t1)
            timer.backward_times.append(t3 - t2)
            timer.call_count += 1

            return loss

        self.closure = closure

    def __call__(self):
        return self.closure()

    def get_summary(self):
        """Return timing summary over all closure calls."""
        n = len(self.forward_times)
        if n == 0:
            return {}
        return {
            "closure_calls": n,
            "forward_total_s":  sum(self.forward_times),
            "autograd_total_s": sum(self.autograd_times),
            "backward_total_s": sum(self.backward_times),
            "forward_mean_ms":  1000 * np.mean(self.forward_times),
            "autograd_mean_ms": 1000 * np.mean(self.autograd_times),
            "backward_mean_ms": 1000 * np.mean(self.backward_times),
            "forward_pct":  100 * sum(self.forward_times) / (sum(self.forward_times) + sum(self.autograd_times) + sum(self.backward_times) + 1e-12),
            "autograd_pct": 100 * sum(self.autograd_times) / (sum(self.forward_times) + sum(self.autograd_times) + sum(self.backward_times) + 1e-12),
            "backward_pct": 100 * sum(self.backward_times) / (sum(self.forward_times) + sum(self.autograd_times) + sum(self.backward_times) + 1e-12),
        }


# ---------------------------------------------------------------------------
# Core experiment runner
# ---------------------------------------------------------------------------

def run_experiment(
    name: str,
    device: str,
    num_iters: int,
    use_compile: bool = True,
    use_amp: bool = True,
    use_batch: bool = True,
    use_timer: bool = True,
    beta: float = 50.0,
) -> dict:
    """Train identity-baseline on convection with specified optimizations."""

    set_seed(SEED)
    model = make_identity_baseline(device)
    n_params = get_n_params(model)

    # --- CUDA optimizations ---
    if device != "cpu":
        torch.backends.cudnn.benchmark = True

    # --- torch.compile ---
    if use_compile:
        try:
            compiled_model = torch.compile(model, mode="reduce-overhead")
            compile_ok = True
        except Exception as e:
            warnings.warn(f"torch.compile failed ({e}); using eager mode.")
            compiled_model = model
            compile_ok = False
    else:
        compiled_model = model
        compile_ok = False

    # --- Build data (precomputed, cached on GPU) ---
    data = build_train_data("convection", device)

    # --- LBFGS optimizer ---
    optim = LBFGS(
        compiled_model.parameters(),
        line_search_fn="strong_wolfe",
        max_iter=LBFGS_MAX_ITER,
    )

    # --- Build closure ---
    # Note on batched + autograd.grad interaction:
    # When we batch the forward pass, x_all = cat([x_res, x_upper, ...]).
    # autograd.grad(pred_res, x_res) works correctly because x_res is a leaf
    # tensor that participates in the computation graph for pred_res (via the
    # cat -> forward -> split chain). The gradient flows through correctly.
    #
    # HOWEVER: there is a subtlety. x_all is created by torch.cat from leaf
    # tensors that have requires_grad=True. The cat output is NOT a leaf but
    # has grad_fn. autograd.grad(pred_res, x_res) traces from pred_res back
    # through the split -> forward -> cat -> x_res path. This works because
    # x_res is a leaf input to the cat operation.

    if use_timer:
        timer = ClosureTimer(
            compiled_model, optim, data, beta, use_amp, use_batch, device
        )
        closure_fn = timer
    else:
        if use_batch:
            closure_fn = make_closure_batched(
                compiled_model, optim, data, beta, use_amp
            )
        else:
            closure_fn = make_closure_standard(
                compiled_model, optim, data, beta, use_amp
            )
        timer = None

    # --- Training loop ---
    print(f"\n{'='*70}")
    print(f"  Experiment    : {name}")
    print(f"  PDE           : convection (beta={beta})")
    print(f"  Device        : {device}")
    print(f"  Iters         : {num_iters}")
    print(f"  Params        : {n_params:,}")
    print(f"  torch.compile : {compile_ok}")
    print(f"  Mixed prec    : {use_amp}")
    print(f"  Batched fwd   : {use_batch}")
    print(f"  Timer         : {use_timer}")
    print(f"{'='*70}")

    losses = []
    iter_times = []

    if device != "cpu":
        torch.cuda.synchronize(device)

    total_t0 = time.perf_counter()

    for i in range(num_iters):
        iter_t0 = time.perf_counter()
        loss = optim.step(closure_fn)
        if device != "cpu":
            torch.cuda.synchronize(device)
        iter_t1 = time.perf_counter()

        losses.append(float(loss.item()))
        iter_times.append(iter_t1 - iter_t0)

        if (i + 1) % max(1, num_iters // 10) == 0 or i == 0:
            elapsed = time.perf_counter() - total_t0
            eta_s = (elapsed / (i + 1)) * (num_iters - i - 1)
            print(f"  iter {i+1:4d}/{num_iters}  loss={loss.item():.6e}  "
                  f"iter={iter_times[-1]:.3f}s  elapsed={elapsed:.1f}s  "
                  f"ETA={eta_s/60:.1f}min")

    total_wall = time.perf_counter() - total_t0

    # Exclude first 2 iters for stable timing (compilation warmup)
    warmup = min(2, num_iters - 1)
    stable_times = iter_times[warmup:]
    mean_iter = float(np.mean(stable_times)) if stable_times else float(np.mean(iter_times))
    std_iter  = float(np.std(stable_times))  if stable_times else 0.0

    # --- Evaluate ---
    rl2 = compute_rl2(compiled_model, "convection", device)

    # --- Timing breakdown ---
    timing_summary = timer.get_summary() if timer else {}

    print(f"\n  --- Results ---")
    print(f"  Total wall        : {total_wall:.1f}s ({total_wall/60:.1f}min)")
    print(f"  Mean iter (stable): {mean_iter:.3f}s (+/-{std_iter:.3f}s)")
    print(f"  Final loss        : {losses[-1]:.6e}")
    if rl2 is not None:
        print(f"  Relative L2 error : {rl2:.6f}")
        print(f"  Target (expected) : ~0.024")

    if timing_summary:
        print(f"\n  --- Per-Closure Timing Breakdown ---")
        print(f"  Total closure calls : {timing_summary['closure_calls']}")
        print(f"  Forward   : {timing_summary['forward_mean_ms']:.2f}ms/call  "
              f"({timing_summary['forward_pct']:.1f}% of closure)")
        print(f"  Autograd  : {timing_summary['autograd_mean_ms']:.2f}ms/call  "
              f"({timing_summary['autograd_pct']:.1f}% of closure)")
        print(f"  Backward  : {timing_summary['backward_mean_ms']:.2f}ms/call  "
              f"({timing_summary['backward_pct']:.1f}% of closure)")
        print(f"  LBFGS overhead = iter_time - sum(closure_components)")

    result = {
        "name":           name,
        "pde":            "convection",
        "device":         device,
        "n_params":       n_params,
        "num_iters":      num_iters,
        "use_compile":    compile_ok,
        "use_amp":        use_amp,
        "use_batch":      use_batch,
        "total_wall_s":   total_wall,
        "mean_iter_s":    mean_iter,
        "std_iter_s":     std_iter,
        "final_loss":     losses[-1],
        "rl2":            rl2,
        "losses":         losses,
        "iter_times_s":   iter_times,
        "timing_breakdown": timing_summary,
        "torch_version":  torch.__version__,
    }

    return result


# ---------------------------------------------------------------------------
# Profiler run (torch.profiler)
# ---------------------------------------------------------------------------

def run_profile(device: str, num_iters: int = 5, use_batch: bool = True):
    """Run a short profile trace and save to results/profiler_trace.json."""
    print("\n--- Running torch.profiler trace ---")

    set_seed(SEED)
    model = make_identity_baseline(device)
    data = build_train_data("convection", device)

    optim = LBFGS(model.parameters(), line_search_fn="strong_wolfe", max_iter=LBFGS_MAX_ITER)

    if use_batch:
        closure_fn = make_closure_batched(model, optim, data, 50.0, use_amp=False)
    else:
        closure_fn = make_closure_standard(model, optim, data, 50.0, use_amp=False)

    # Warmup
    optim.step(closure_fn)
    if device != "cpu":
        torch.cuda.synchronize(device)

    results_dir = os.path.join(REPO_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    trace_path = os.path.join(results_dir, "profiler_trace")

    activities = [torch.profiler.ProfilerActivity.CPU]
    if device != "cpu":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:
        for i in range(num_iters):
            optim.step(closure_fn)
            if device != "cpu":
                torch.cuda.synchronize(device)

    # Print summary table
    sort_key = "cuda_time_total" if device != "cpu" else "cpu_time_total"
    print(prof.key_averages().table(sort_by=sort_key, row_limit=30))

    # Export chrome trace
    chrome_path = trace_path + ".json"
    prof.export_chrome_trace(chrome_path)
    print(f"\n  Chrome trace saved to: {chrome_path}")
    print(f"  Open in chrome://tracing or https://ui.perfetto.dev/")

    return prof


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Speed-optimized PINNsFormer training"
    )
    parser.add_argument("--iters", type=int, default=500,
                        help="LBFGS outer iterations (default: 500)")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device (default: cuda)")
    parser.add_argument("--no-compile", action="store_true",
                        help="Disable torch.compile")
    parser.add_argument("--no-amp", action="store_true",
                        help="Disable mixed precision")
    parser.add_argument("--no-batch", action="store_true",
                        help="Disable batched forward pass")
    parser.add_argument("--no-timer", action="store_true",
                        help="Disable per-closure timing (slightly less overhead)")
    parser.add_argument("--profile", action="store_true",
                        help="Run torch.profiler trace (5 iters) then exit")
    parser.add_argument("--baseline-only", action="store_true",
                        help="Only run the unoptimized baseline for comparison")
    parser.add_argument("--ablation", action="store_true",
                        help="Run full ablation: baseline, +batch, +compile, +amp")
    args = parser.parse_args()

    # Device selection
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA not available, falling back to cpu.")
        device = "cpu"
    else:
        device = args.device

    # Header
    print(f"\nPINNsFormer Speed-Optimized Training")
    print(f"  torch version : {torch.__version__}")
    print(f"  device        : {device}")
    if device != "cpu":
        print(f"  GPU           : {torch.cuda.get_device_name(device)}")
        cap = torch.cuda.get_device_capability(device)
        print(f"  compute cap   : {cap[0]}.{cap[1]}")
    print(f"  compile avail : {hasattr(torch, 'compile')}")
    print()

    # --- Profiler mode ---
    if args.profile:
        run_profile(device, num_iters=5, use_batch=not args.no_batch)
        return

    num_iters = args.iters
    all_results = []

    if args.ablation:
        # Full ablation study — each optimization added incrementally
        configs = [
            ("01_baseline_no_opts",     False, False, False),
            ("02_batched_fwd_only",     False, False, True),
            ("03_batched+compile",      True,  False, True),
            ("04_batched+compile+amp",  True,  True,  True),
        ]
        for name, use_compile, use_amp, use_batch in configs:
            result = run_experiment(
                name=name, device=device, num_iters=num_iters,
                use_compile=use_compile, use_amp=use_amp,
                use_batch=use_batch, use_timer=True,
            )
            all_results.append(result)

    elif args.baseline_only:
        # Just the unoptimized baseline
        result = run_experiment(
            name="baseline_no_opts", device=device, num_iters=num_iters,
            use_compile=False, use_amp=False, use_batch=False, use_timer=True,
        )
        all_results.append(result)

    else:
        # Default: run both baseline and fully-optimized, then compare
        print("Running baseline (no optimizations) ...")
        r_base = run_experiment(
            name="baseline_no_opts", device=device, num_iters=num_iters,
            use_compile=False, use_amp=False, use_batch=False, use_timer=True,
        )
        all_results.append(r_base)

        print("\nRunning fully optimized ...")
        r_fast = run_experiment(
            name="fully_optimized", device=device, num_iters=num_iters,
            use_compile=not args.no_compile,
            use_amp=not args.no_amp,
            use_batch=not args.no_batch,
            use_timer=not args.no_timer,
        )
        all_results.append(r_fast)

    # --- Summary ---
    print(f"\n{'='*75}")
    print("SPEED COMPARISON SUMMARY")
    print(f"{'='*75}")
    print(f"  {'Name':<30} {'Wall(s)':>8} {'Iter(s)':>8} {'Loss':>12} {'rL2':>8} {'Opts'}")
    print(f"  {'-'*30} {'-'*8} {'-'*8} {'-'*12} {'-'*8} {'-'*20}")
    for r in all_results:
        rl2_str = f"{r['rl2']:.4f}" if r.get("rl2") is not None else "  N/A"
        opts = []
        if r["use_batch"]:   opts.append("batch")
        if r["use_compile"]: opts.append("compile")
        if r["use_amp"]:     opts.append("amp")
        opts_str = "+".join(opts) if opts else "none"
        print(f"  {r['name']:<30} {r['total_wall_s']:>8.1f} "
              f"{r['mean_iter_s']:>8.3f} {r['final_loss']:>12.4e} "
              f"{rl2_str:>8} {opts_str}")

    # Speedup ratios
    if len(all_results) >= 2:
        base_wall = all_results[0]["total_wall_s"]
        base_iter = all_results[0]["mean_iter_s"]
        print(f"\n  Speedup ratios (vs {all_results[0]['name']}):")
        for r in all_results[1:]:
            wall_ratio = base_wall / r["total_wall_s"]
            iter_ratio = base_iter / r["mean_iter_s"]
            print(f"    {r['name']:<30}: wall={wall_ratio:.2f}x  iter={iter_ratio:.2f}x")

    # Reference comparison to known baseline (~27 min on T4)
    if all_results:
        best = min(all_results, key=lambda r: r["total_wall_s"])
        baseline_min = 27.0
        print(f"\n  vs known baseline (~{baseline_min:.0f}min on T4, 500 iters):")
        print(f"    Best run: {best['name']} = {best['total_wall_s']/60:.1f}min "
              f"({baseline_min / (best['total_wall_s']/60):.1f}x speedup)")

    # --- Save results ---
    results_dir = os.path.join(REPO_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, "speed_optimized.json")

    output = {
        "meta": {
            "pde":            "convection",
            "grid_train":     GRID_TRAIN,
            "grid_test":      GRID_TEST,
            "d_model":        D_MODEL,
            "d_hidden":       D_HIDDEN,
            "n_layers":       N_LAYERS,
            "lbfgs_max_iter": LBFGS_MAX_ITER,
            "seed":           SEED,
            "torch_version":  torch.__version__,
        },
        "experiments": all_results,
    }

    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"\nResults saved to {out_path}")
    print(f"{'='*75}\n")


if __name__ == "__main__":
    main()
