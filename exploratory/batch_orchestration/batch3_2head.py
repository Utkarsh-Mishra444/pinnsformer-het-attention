#!/usr/bin/env python3
"""Batch 3 — 2-Head Kernel Experiments (fair head_dim comparison).

Motivation
----------
All previous custom-attention experiments used 4 heads (head_dim = 8), while the
nn.MHA baseline uses 2 heads (head_dim = 16).  Insight #8/#14 showed that this
head_dim confound, not the kernel type, dominates the convection gap.  This batch
fixes the confound: all custom-attention models use 2 heads (head_dim = 16,
matching the baseline), so kernel differences are the ONLY variable.

Experiments (8 configs × 2 PDEs = 16 runs, ~500 iters each)
------------------------------------------------------------
On Burgers and Allen-Cahn:

  1. baseline_2h  — nn.MHA, 2 heads (reference, re-run for same-runtime comparison)
  2. custom_2h_identity — HeteroFast, 2×(identity, identity)   [architectural control]
  3. custom_2h_square   — HeteroFast, 2×(square,   square)     [theory: best for Burgers]
  4. custom_2h_relu     — HeteroFast, 2×(relu,     relu)       [sparse / shock-friendly]
  5. custom_2h_learnable — HeteroFast, 2×(learnable, learnable) [warm init, diverse heads]
  6. custom_2h_het      — HeteroFast, (identity,identity) + (square,square)  [2-head het]
  7. baseline_4h        — nn.MHA, 4 heads                      [head-count ablation]
  8. custom_4h_het_A    — HeteroFast, id+relu+sq+learn (the original het-A at 4h)

Configs 1–6 isolate the kernel effect at fixed head_dim=16.
Configs 7–8 provide the 4-head reference to confirm previous results on same runtime.

Design notes
------------
- Uses PINNsformerHeteroFast (packed projections, no Python loop over heads).
- 500 LBFGS outer iterations (strong_wolfe), same as Phase 2.
- 51×51 train grid, 101×101 test grid — identical to previous batches.
- Seed 42 throughout.
- Results saved incrementally: each run appended to results/batch3_results.json
  so a Colab disconnect does not lose completed work.

Usage (Colab cell)
------------------
    # 1. Mount Drive / clone repo (standard Colab setup)
    # 2. Run all 16 experiments sequentially:
    !python scripts/batch3_2head.py

    # Or run a single PDE:
    !python scripts/batch3_2head.py --pde burgers
    !python scripts/batch3_2head.py --pde allen_cahn

    # Fast-validation mode (50 iters) to verify everything loads on a fresh runtime:
    !python scripts/batch3_2head.py --smoke

    # Fast-implementation validation: check HeteroFast ≈ Hetero (100 iters, same seed):
    !python scripts/batch3_2head.py --validate-fast
"""

import sys
import os
import time
import json
import argparse

# Repo root must be on sys.path so model imports work when run from Colab
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import math
import numpy as np
import torch
import torch.nn as nn
from torch.optim import LBFGS
import scipy.io
from scipy.interpolate import RegularGridInterpolator

from util import get_data, make_time_sequence, get_n_params
from model.pinnsformer import PINNsformer
from model.pinnsformer_hetero_fast import PINNsformerHeteroFast
from model.pinnsformer_hetero import PINNsformerHetero  # used only in --validate-fast

# ---------------------------------------------------------------------------
# Global hyper-parameters  (must match previous batches for cross-comparison)
# ---------------------------------------------------------------------------
GRID_TRAIN  = 51
GRID_TEST   = 101
NUM_STEP    = 5
STEP_DT     = 1e-4
D_MODEL     = 32
D_HIDDEN    = 512
N_LAYERS    = 1
SEED        = 42
LBFGS_OUTER_ITERS = 500   # outer LBFGS steps (each calls closure up to 20×)
SMOKE_ITERS = 50          # fast smoke-test mode

# ---------------------------------------------------------------------------
# PDE configuration
# ---------------------------------------------------------------------------
PDE_CONFIG = {
    "burgers": {
        "x_range": [-1, 1],
        "t_range": [0, 1],
        "ref_mat":    os.path.join(REPO_ROOT, "demo", "burgers", "burgers.mat"),
        "ref_key":    "usol",
        "ref_shape":  (101, 256),   # (nt, nx) in file
        "ref_t_range": [0, 1],
        "ref_x_range": [-1, 1],
    },
    "allen_cahn": {
        "x_range": [-1, 1],
        "t_range": [0, 1],
        "ref_mat":    os.path.join(REPO_ROOT, "demo", "allen_cahn", "allen_cahn.mat"),
        "ref_key":    "u",
        "ref_shape":  (101, 101),
        "ref_t_range": [0, 1],
        "ref_x_range": [-1, 1],
    },
}

# ---------------------------------------------------------------------------
# Experiment registry
# Each entry: (name, heads, kernel_config_or_None, kernel_inits_or_None, use_nn_mha)
#   use_nn_mha=True  → PINNsformer (original nn.MultiheadAttention)
#   use_nn_mha=False → PINNsformerHeteroFast (packed heterogeneous attention)
# ---------------------------------------------------------------------------

def _learnable_warm_inits_2h():
    """Diverse initialization for 2-head learnable config.

    Head 0: slight quadratic mix  (α=0.8, β=0.0, γ=0.2)
    Head 1: slight relu mix       (α=0.9, β=0.1, γ=0.0)

    Breaking symmetry prevents LBFGS from keeping γ=0 throughout training
    (Insight #4: at identity init, γ gradient is zero under linear PDE).
    """
    return [
        ({"init_alpha": 0.8, "init_beta": 0.0, "init_gamma": 0.2},   # head 0 Q
         {"init_alpha": 0.8, "init_beta": 0.0, "init_gamma": 0.2}),  # head 0 K
        ({"init_alpha": 0.9, "init_beta": 0.1, "init_gamma": 0.0},   # head 1 Q
         {"init_alpha": 0.9, "init_beta": 0.1, "init_gamma": 0.0}),  # head 1 K
    ]


# Experiment registry — ordered for readability
EXPERIMENTS = [
    # ------------------------------------------------------------------ #
    # Baselines
    # ------------------------------------------------------------------ #
    {
        "name":          "baseline_2h",
        "label":         "nn.MHA 2-head (baseline)",
        "heads":         2,
        "kernel_config": None,
        "kernel_inits":  None,
        "use_nn_mha":    True,
        "note":          "Original PINNsFormer — reference for all comparisons",
    },
    {
        "name":          "baseline_4h",
        "label":         "nn.MHA 4-head (head-count ablation)",
        "heads":         4,
        "kernel_config": None,
        "kernel_inits":  None,
        "use_nn_mha":    True,
        "note":          "Isolates head-count effect in nn.MHA (head_dim=8)",
    },
    # ------------------------------------------------------------------ #
    # 2-head custom configs — FAIR COMPARISON (head_dim = 16, same as baseline)
    # ------------------------------------------------------------------ #
    {
        "name":          "custom_2h_identity",
        "label":         "HeteroFast 2h identity (architectural control)",
        "heads":         2,
        "kernel_config": [("identity", "identity"), ("identity", "identity")],
        "kernel_inits":  None,
        "use_nn_mha":    False,
        "note":          "Custom attention with identity kernel — should match baseline if arch gap is small",
    },
    {
        "name":          "custom_2h_square",
        "label":         "HeteroFast 2h square (theory: best for Burgers)",
        "heads":         2,
        "kernel_config": [("square", "square"), ("square", "square")],
        "kernel_inits":  None,
        "use_nn_mha":    False,
        "note":          "Square kernel uses corrected temperature (0.15). Prop 5: degree-4 features match u·u_x.",
    },
    {
        "name":          "custom_2h_relu",
        "label":         "HeteroFast 2h relu (sparse / shock-friendly)",
        "heads":         2,
        "kernel_config": [("relu", "relu"), ("relu", "relu")],
        "kernel_inits":  None,
        "use_nn_mha":    False,
        "note":          "ReLU sparsity may help separate shock vs smooth regions in Burgers.",
    },
    {
        "name":          "custom_2h_learnable",
        "label":         "HeteroFast 2h learnable (warm diverse init)",
        "heads":         2,
        "kernel_config": [("learnable", "learnable"), ("learnable", "learnable")],
        "kernel_inits":  _learnable_warm_inits_2h(),
        "use_nn_mha":    False,
        "note":          "Diverse init breaks symmetry — fixes Insight #4 (γ stuck at 0).",
    },
    {
        "name":          "custom_2h_het",
        "label":         "HeteroFast 2h heterogeneous (identity + square)",
        "heads":         2,
        "kernel_config": [("identity", "identity"), ("square", "square")],
        "kernel_inits":  None,
        "use_nn_mha":    False,
        "note":          "2-head het: one sharp (identity) + one polynomial (square). Minimal scale mismatch.",
    },
    # ------------------------------------------------------------------ #
    # 4-head HeteroFast — re-run of best prior config for continuity
    # ------------------------------------------------------------------ #
    {
        "name":          "custom_4h_het_A",
        "label":         "HeteroFast 4h het-A (id+relu+sq+learn) — continuity check",
        "heads":         4,
        "kernel_config": [
            ("identity",  "identity"),
            ("relu",      "relu"),
            ("square",    "square"),
            ("learnable", "learnable"),
        ],
        "kernel_inits":  None,
        "use_nn_mha":    False,
        "note":          "Re-run of Het-A on same runtime for direct comparison with batch3 2-head configs.",
    },
]


# ---------------------------------------------------------------------------
# Weight initialization (xavier uniform, bias=0.01)
# ---------------------------------------------------------------------------
def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0.01)


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------
def make_model(exp: dict, device: str) -> nn.Module:
    if exp["use_nn_mha"]:
        model = PINNsformer(
            d_out=1, d_model=D_MODEL, d_hidden=D_HIDDEN,
            N=N_LAYERS, heads=exp["heads"]
        )
    else:
        model = PINNsformerHeteroFast(
            d_out=1, d_model=D_MODEL, d_hidden=D_HIDDEN,
            N=N_LAYERS, heads=exp["heads"],
            kernel_config=exp["kernel_config"],
            kernel_inits=exp["kernel_inits"],
        )
    model.apply(init_weights)
    return model.to(device)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def build_train_tensors(pde: str, device: str):
    cfg = PDE_CONFIG[pde]
    res, b_left, b_right, b_upper, b_lower = get_data(
        cfg["x_range"], cfg["t_range"], GRID_TRAIN, GRID_TRAIN
    )
    res     = make_time_sequence(res,     num_step=NUM_STEP, step=STEP_DT)
    b_left  = make_time_sequence(b_left,  num_step=NUM_STEP, step=STEP_DT)
    b_upper = make_time_sequence(b_upper, num_step=NUM_STEP, step=STEP_DT)
    b_lower = make_time_sequence(b_lower, num_step=NUM_STEP, step=STEP_DT)

    def t(arr):
        return torch.tensor(arr, dtype=torch.float32, requires_grad=True).to(device)

    res, b_left, b_upper, b_lower = t(res), t(b_left), t(b_upper), t(b_lower)
    return (
        res[:, :, 0:1],    res[:, :, 1:2],    # x_res,   t_res
        b_left[:, :, 0:1], b_left[:, :, 1:2], # x_left,  t_left
        b_upper[:, :, 0:1],b_upper[:, :, 1:2],# x_upper, t_upper
        b_lower[:, :, 0:1],b_lower[:, :, 1:2],# x_lower, t_lower
    )


def build_test_tensor(pde: str, device: str):
    cfg = PDE_CONFIG[pde]
    res_test, _, _, _, _ = get_data(
        cfg["x_range"], cfg["t_range"], GRID_TEST, GRID_TEST
    )
    res_test = make_time_sequence(res_test, num_step=NUM_STEP, step=STEP_DT)
    return torch.tensor(res_test, dtype=torch.float32).to(device)


# ---------------------------------------------------------------------------
# PDE closures
# ---------------------------------------------------------------------------
def make_burgers_closure(model, optim, x_res, t_res, x_upper, t_upper,
                          x_lower, t_lower, x_left, t_left,
                          nu=0.01 / np.pi):
    """u_t + u·u_x - nu·u_xx = 0, BC=0 at x=±1, IC: u(x,0) = -sin(πx)."""
    def closure():
        optim.zero_grad()
        pred_res   = model(x_res,   t_res)
        pred_upper = model(x_upper, t_upper)
        pred_lower = model(x_lower, t_lower)
        pred_left  = model(x_left,  t_left)

        u_x  = torch.autograd.grad(pred_res, x_res,
                                    torch.ones_like(pred_res),
                                    retain_graph=True, create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, x_res,
                                    torch.ones_like(u_x),
                                    retain_graph=True, create_graph=True)[0]
        u_t  = torch.autograd.grad(pred_res, t_res,
                                    torch.ones_like(pred_res),
                                    retain_graph=True, create_graph=True)[0]

        loss_res = torch.mean((u_t + pred_res * u_x - nu * u_xx) ** 2)
        loss_bc  = torch.mean(pred_upper ** 2) + torch.mean(pred_lower ** 2)
        ic_tgt   = -torch.sin(np.pi * x_left[:, 0])
        loss_ic  = torch.mean((pred_left[:, 0] - ic_tgt) ** 2)

        loss = loss_res + loss_bc + loss_ic
        loss.backward()
        return loss
    return closure


def make_allen_cahn_closure(model, optim, x_res, t_res, x_upper, t_upper,
                              x_lower, t_lower, x_left, t_left,
                              eps=0.01):
    """u_t - eps·u_xx - 5u + 5u³ = 0, BC=-1, IC: u(x,0) = x²·cos(πx)."""
    def closure():
        optim.zero_grad()
        pred_res   = model(x_res,   t_res)
        pred_upper = model(x_upper, t_upper)
        pred_lower = model(x_lower, t_lower)
        pred_left  = model(x_left,  t_left)

        u_x  = torch.autograd.grad(pred_res, x_res,
                                    torch.ones_like(pred_res),
                                    retain_graph=True, create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, x_res,
                                    torch.ones_like(u_x),
                                    retain_graph=True, create_graph=True)[0]
        u_t  = torch.autograd.grad(pred_res, t_res,
                                    torch.ones_like(pred_res),
                                    retain_graph=True, create_graph=True)[0]

        loss_res = torch.mean((u_t - eps * u_xx - 5 * pred_res + 5 * pred_res ** 3) ** 2)
        loss_bc  = (torch.mean((pred_upper - (-1.0)) ** 2) +
                    torch.mean((pred_lower - (-1.0)) ** 2))
        ic_tgt   = x_left[:, 0] ** 2 * torch.cos(np.pi * x_left[:, 0])
        loss_ic  = torch.mean((pred_left[:, 0] - ic_tgt) ** 2)

        loss = loss_res + loss_bc + loss_ic
        loss.backward()
        return loss
    return closure


CLOSURE_FACTORY = {
    "burgers":    make_burgers_closure,
    "allen_cahn": make_allen_cahn_closure,
}


# ---------------------------------------------------------------------------
# Reference solution loading & rL1/rL2 evaluation
# ---------------------------------------------------------------------------
def load_reference(pde: str):
    cfg = PDE_CONFIG[pde]
    mat_path = cfg["ref_mat"]
    if not os.path.exists(mat_path):
        print(f"  [WARN] Reference not found: {mat_path}")
        return None

    mat  = scipy.io.loadmat(mat_path)
    key  = cfg["ref_key"]
    if key not in mat:
        for k in ["u", "usol", "uu", "sol"]:
            if k in mat:
                key = k
                break
        else:
            print(f"  [WARN] Key '{cfg['ref_key']}' not in mat. Keys: {list(mat.keys())}")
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


def compute_errors(model, pde: str, device: str):
    """Return (rL1, rL2) relative errors on 101×101 test grid."""
    ref = load_reference(pde)
    if ref is None:
        return None, None

    u_ref, x_ref, t_ref = ref
    cfg = PDE_CONFIG[pde]

    res_test = build_test_tensor(pde, device)
    x_t = res_test[:, :, 0:1]
    t_t = res_test[:, :, 1:2]

    model.eval()
    with torch.no_grad():
        pred = model(x_t, t_t)[:, 0:1].cpu().numpy()
    model.train()

    pred = pred.reshape(GRID_TEST, GRID_TEST)

    # Interpolate reference onto our test grid
    interp = RegularGridInterpolator(
        (t_ref, x_ref), u_ref, method="linear",
        bounds_error=False, fill_value=None
    )
    t_eval = np.linspace(cfg["t_range"][0], cfg["t_range"][1], GRID_TEST)
    x_eval = np.linspace(cfg["x_range"][0], cfg["x_range"][1], GRID_TEST)
    tt, xx  = np.meshgrid(t_eval, x_eval, indexing="ij")
    pts     = np.stack([tt.ravel(), xx.ravel()], axis=-1)
    u_eval  = interp(pts).reshape(GRID_TEST, GRID_TEST)

    denom_l2 = float(np.sqrt(np.sum(u_eval ** 2) + 1e-10))
    denom_l1 = float(np.sum(np.abs(u_eval)) + 1e-10)

    rl2 = float(np.sqrt(np.sum((u_eval - pred) ** 2)) / denom_l2)
    rl1 = float(np.sum(np.abs(u_eval - pred)) / denom_l1)
    return rl1, rl2


# ---------------------------------------------------------------------------
# Results I/O — incremental append so disconnects don't lose data
# ---------------------------------------------------------------------------
RESULTS_PATH = os.path.join(REPO_ROOT, "results", "batch3_results.json")


def load_results() -> list:
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return []
    return []


def save_result(record: dict):
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    results = load_results()
    results.append(record)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  [Saved] {RESULTS_PATH}  ({len(results)} total records)")


def already_done(exp_name: str, pde: str) -> bool:
    """Skip if this (exp, pde) pair already has a completed result."""
    for r in load_results():
        if r.get("name") == exp_name and r.get("pde") == pde and r.get("completed"):
            return True
    return False


# ---------------------------------------------------------------------------
# Core training loop
# ---------------------------------------------------------------------------
def run_experiment(exp: dict, pde: str, device: str, num_iters: int) -> dict:
    """Train one configuration on one PDE, return result dict."""
    name  = exp["name"]
    label = exp["label"]

    print(f"\n{'='*70}")
    print(f"  Exp   : {name}")
    print(f"  Config: {label}")
    print(f"  PDE   : {pde}")
    print(f"  Iters : {num_iters}")
    print(f"  Device: {device}")
    print(f"{'='*70}")

    set_seed(SEED)
    model = make_model(exp, device)
    n_params = get_n_params(model)
    head_dim = D_MODEL // exp["heads"]
    print(f"  Params  : {n_params:,}")
    print(f"  Heads   : {exp['heads']} (head_dim={head_dim})")

    tensors = build_train_tensors(pde, device)
    x_res, t_res, x_left, t_left, x_upper, t_upper, x_lower, t_lower = tensors

    optim  = LBFGS(model.parameters(), line_search_fn="strong_wolfe", max_iter=20)
    closure = CLOSURE_FACTORY[pde](
        model, optim,
        x_res, t_res, x_upper, t_upper, x_lower, t_lower, x_left, t_left,
    )

    losses     = []
    iter_times = []
    log_interval = max(1, num_iters // 10)

    if device != "cpu":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for i in range(num_iters):
        it0  = time.perf_counter()
        loss = optim.step(closure)
        if device != "cpu":
            torch.cuda.synchronize(device)
        it1 = time.perf_counter()

        losses.append(float(loss.item()))
        iter_times.append(it1 - it0)

        if (i + 1) % log_interval == 0 or i == 0:
            elapsed = time.perf_counter() - t0
            eta_s   = (elapsed / (i + 1)) * (num_iters - i - 1)
            print(f"  iter {i+1:4d}/{num_iters}  loss={loss.item():.6e}  "
                  f"iter={iter_times[-1]:.2f}s  elapsed={elapsed:.0f}s  "
                  f"ETA≈{eta_s/60:.1f}min")

    total_wall = time.perf_counter() - t0
    print(f"\n  Total wall: {total_wall:.1f}s ({total_wall/60:.1f}min)")
    print(f"  Final loss: {losses[-1]:.6e}")

    rl1, rl2 = compute_errors(model, pde, device)
    if rl2 is not None:
        print(f"  rL1={rl1:.6f}  rL2={rl2:.6f}")
    else:
        print(f"  [WARN] Could not compute rL2 (reference file missing?)")

    # Collect learnable kernel params if applicable
    kernel_params = None
    if not exp["use_nn_mha"] and hasattr(model, "get_kernel_params"):
        try:
            kernel_params = model.get_kernel_params()
        except Exception:
            pass

    record = {
        "name":          name,
        "label":         label,
        "pde":           pde,
        "heads":         exp["heads"],
        "head_dim":      head_dim,
        "use_nn_mha":    exp["use_nn_mha"],
        "kernel_config": exp.get("kernel_config"),
        "n_params":      n_params,
        "num_iters":     num_iters,
        "total_wall_s":  total_wall,
        "mean_iter_s":   float(np.mean(iter_times)),
        "final_loss":    losses[-1],
        "losses":        losses,
        "rl1":           rl1,
        "rl2":           rl2,
        "kernel_params": kernel_params,
        "device":        device,
        "torch_version": torch.__version__,
        "completed":     True,
        "note":          exp.get("note", ""),
    }
    return record


# ---------------------------------------------------------------------------
# Fast-implementation validation: HeteroFast ≈ PINNsformerHetero
# ---------------------------------------------------------------------------
def validate_fast_implementation(pde: str, device: str, num_iters: int = 100):
    """Verify PINNsformerHeteroFast matches PINNsformerHetero within noise.

    Both models are seeded identically (same weights from xavier init),
    then trained for num_iters LBFGS steps.  Expected: rL2 within ±0.005.
    """
    print(f"\n{'='*70}")
    print(f"  FAST IMPLEMENTATION VALIDATION — {pde.upper()}, {num_iters} iters")
    print(f"{'='*70}")

    kernel_config = [
        ("identity",  "identity"),
        ("relu",      "relu"),
        ("square",    "square"),
        ("learnable", "learnable"),
    ]

    results = {}
    for cls_name, cls in [("PINNsformerHetero (slow)", PINNsformerHetero),
                           ("PINNsformerHeteroFast",    PINNsformerHeteroFast)]:
        set_seed(SEED)
        model = cls(d_out=1, d_model=D_MODEL, d_hidden=D_HIDDEN, N=N_LAYERS,
                    heads=4, kernel_config=kernel_config)
        model.apply(init_weights)
        model = model.to(device)

        tensors = build_train_tensors(pde, device)
        x_res, t_res, x_left, t_left, x_upper, t_upper, x_lower, t_lower = tensors

        optim   = LBFGS(model.parameters(), line_search_fn="strong_wolfe", max_iter=20)
        closure = CLOSURE_FACTORY[pde](
            model, optim,
            x_res, t_res, x_upper, t_upper, x_lower, t_lower, x_left, t_left,
        )

        t0 = time.perf_counter()
        losses = []
        for i in range(num_iters):
            loss = optim.step(closure)
            losses.append(float(loss.item()))
        elapsed = time.perf_counter() - t0

        rl1, rl2 = compute_errors(model, pde, device)
        results[cls_name] = {"rl2": rl2, "loss": losses[-1], "time": elapsed}
        print(f"  {cls_name:<35}  rL2={rl2:.4f}  loss={losses[-1]:.4e}  time={elapsed:.0f}s")

    rL2_slow = results["PINNsformerHetero (slow)"]["rl2"]
    rL2_fast = results["PINNsformerHeteroFast"]["rl2"]
    if rL2_slow is not None and rL2_fast is not None:
        delta = abs(rL2_fast - rL2_slow)
        status = "PASS" if delta < 0.01 else "FAIL (delta too large)"
        print(f"\n  |rL2_fast - rL2_slow| = {delta:.4f}  → {status}")
    else:
        print("  Could not compare (missing reference).")

    return results


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------
def print_summary(results_list: list, pde: str):
    rows = [r for r in results_list if r.get("pde") == pde and r.get("completed")]
    if not rows:
        return
    print(f"\n{'='*80}")
    print(f"  SUMMARY — {pde.upper()}")
    print(f"{'='*80}")
    print(f"  {'Name':<28} {'Heads':>5} {'hDim':>5} {'MHA':>5} {'Loss':>12} {'rL1':>8} {'rL2':>8} {'Time':>8}")
    print(f"  {'-'*28} {'-'*5} {'-'*5} {'-'*5} {'-'*12} {'-'*8} {'-'*8} {'-'*8}")
    # Sort by rL2 ascending (best first), None last
    rows_sorted = sorted(rows, key=lambda r: r.get("rl2") or 999)
    for r in rows_sorted:
        rl2_s  = f"{r['rl2']:.4f}"   if r.get("rl2")  is not None else "  N/A"
        rl1_s  = f"{r['rl1']:.4f}"   if r.get("rl1")  is not None else "  N/A"
        mha_s  = "yes" if r.get("use_nn_mha") else "no"
        time_s = f"{r['total_wall_s']:.0f}s"
        print(f"  {r['name']:<28} {r['heads']:>5} {r['head_dim']:>5} {mha_s:>5} "
              f"{r['final_loss']:>12.4e} {rl1_s:>8} {rl2_s:>8} {time_s:>8}")

    # Baseline for ratio
    base = next((r for r in rows_sorted if r["name"] == "baseline_2h"), None)
    if base and base.get("rl2"):
        print(f"\n  Ratios vs baseline_2h (rL2):")
        for r in rows_sorted:
            if r.get("rl2") and r["name"] != "baseline_2h":
                ratio = r["rl2"] / base["rl2"]
                arrow = ">" if ratio > 1 else "<"
                print(f"    {r['name']:<28}  {ratio:.2f}x baseline  ({arrow} baseline)")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Batch 3 — 2-head kernel experiments on Burgers and Allen-Cahn"
    )
    parser.add_argument(
        "--pde", choices=["burgers", "allen_cahn", "both"], default="both",
        help="PDE to run (default: both)"
    )
    parser.add_argument(
        "--iters", type=int, default=LBFGS_OUTER_ITERS,
        help=f"LBFGS outer iterations (default: {LBFGS_OUTER_ITERS})"
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device (default: cuda; falls back to cpu automatically)"
    )
    parser.add_argument(
        "--smoke", action="store_true",
        help=f"Smoke test: run {SMOKE_ITERS} iters only to check imports/shapes"
    )
    parser.add_argument(
        "--validate-fast", action="store_true",
        help="Validate HeteroFast matches Hetero (100 iters, same seed), then exit"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip (name, pde) pairs that already exist in batch3_results.json"
    )
    parser.add_argument(
        "--exp", type=str, default=None,
        help="Run a single experiment by name (e.g. --exp custom_2h_square)"
    )
    args = parser.parse_args()

    # Device selection
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA unavailable — falling back to CPU.")
        device = "cpu"
    else:
        device = args.device

    num_iters = SMOKE_ITERS if args.smoke else args.iters

    # ---------- header ----------
    print(f"\nPINNsFormer Batch 3 — 2-Head Kernel Experiments")
    print(f"  torch    : {torch.__version__}")
    print(f"  device   : {device}", end="")
    if device != "cpu":
        print(f"  ({torch.cuda.get_device_name(device)})", end="")
    print()
    print(f"  iters    : {num_iters}")
    print(f"  PDEs     : {args.pde}")
    print(f"  results  : {RESULTS_PATH}")
    if args.smoke:
        print(f"  MODE     : SMOKE TEST ({SMOKE_ITERS} iters)")
    print()

    # ---------- fast-impl validation ----------
    if args.validate_fast:
        for pde in (["burgers"] if args.pde == "burgers"
                    else ["allen_cahn"] if args.pde == "allen_cahn"
                    else ["burgers", "allen_cahn"]):
            validate_fast_implementation(pde, device, num_iters=100)
        return

    # ---------- determine which PDEs to run ----------
    if args.pde == "both":
        pdes = ["burgers", "allen_cahn"]
    else:
        pdes = [args.pde]

    # ---------- filter experiments ----------
    exps_to_run = EXPERIMENTS
    if args.exp:
        exps_to_run = [e for e in EXPERIMENTS if e["name"] == args.exp]
        if not exps_to_run:
            print(f"[ERROR] Unknown experiment name '{args.exp}'.")
            print(f"  Available: {[e['name'] for e in EXPERIMENTS]}")
            sys.exit(1)

    # ---------- run ----------
    all_results = load_results()

    total_planned = len(exps_to_run) * len(pdes)
    completed_count = 0

    for pde in pdes:
        print(f"\n{'#'*70}")
        print(f"#  PDE: {pde.upper()}")
        print(f"{'#'*70}")

        for exp in exps_to_run:
            name = exp["name"]

            if args.resume and already_done(name, pde):
                print(f"\n  [SKIP] {name} / {pde} — already completed (--resume)")
                completed_count += 1
                continue

            try:
                record = run_experiment(exp, pde, device, num_iters)
            except Exception as exc:
                print(f"\n  [ERROR] {name} / {pde} failed: {exc}")
                import traceback
                traceback.print_exc()
                record = {
                    "name": name, "pde": pde, "completed": False,
                    "error": str(exc),
                }

            save_result(record)
            all_results.append(record)
            completed_count += 1
            remaining = total_planned - completed_count
            print(f"\n  Progress: {completed_count}/{total_planned} done, "
                  f"{remaining} remaining")

        # Print summary after each PDE
        print_summary(all_results, pde)

    # ---------- final cross-PDE summary ----------
    print(f"\n{'='*80}")
    print(f"  BATCH 3 COMPLETE — {completed_count}/{total_planned} experiments")
    print(f"  Results: {RESULTS_PATH}")
    print(f"{'='*80}")

    for pde in pdes:
        print_summary(all_results, pde)


if __name__ == "__main__":
    main()
