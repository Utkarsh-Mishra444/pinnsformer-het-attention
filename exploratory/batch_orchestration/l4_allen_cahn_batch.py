#!/usr/bin/env python3
"""L4 GPU Batch — Allen-Cahn missing experiments + baseline sanity check + timing benchmark.

Experiments (Allen-Cahn, 500 iters, 51x51 grid):
  1. B2_baseline  — PINNsformer nn.MHA, 2 heads (sanity: should match ~0.484)
  2. HA_diverse   — PINNsformerHetero, 4 heads, (id,id)+(relu,relu)+(sq,sq)+(learn,learn)
  3. HB_5050      — PINNsformerHetero, 4 heads, 2x(id,id)+2x(relu,relu)
  4. AsymA        — PINNsformerHetero, 4 heads, (id,relu)+(relu,id)+(sq,sq)+(learn,learn)

Then: Quick timing benchmark on Convection (50 iters) to compare L4 vs T4.

Uses PINNsformerHetero (not Fast) for consistency with previous overnight results.
Results saved incrementally to results/l4_allen_cahn_results.json.
"""

import sys
import os
import time
import json
import datetime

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
# Hyper-parameters (match overnight.py / batch3_2head.py exactly)
# ---------------------------------------------------------------------------
GRID_TRAIN  = 51
GRID_TEST   = 101
NUM_STEP    = 5
STEP_DT     = 1e-4
D_MODEL     = 32
D_HIDDEN    = 512
N_LAYERS    = 1
SEED        = 42

PDE_CONFIG = {
    "allen_cahn": {
        "x_range": [-1, 1],
        "t_range": [0, 1],
        "ref_mat":    os.path.join(REPO_ROOT, "demo", "allen_cahn", "allen_cahn.mat"),
        "ref_key":    "u",
        "ref_shape":  (101, 101),
        "ref_t_range": [0, 1],
        "ref_x_range": [-1, 1],
    },
    "convection": {
        "x_range": [0, 2 * np.pi],
        "t_range": [0, 1],
        "ref_mat":    os.path.join(REPO_ROOT, "demo", "convection", "convection.mat"),
        "ref_key":    "u",
        "ref_shape":  (101, 101),
        "ref_t_range": [0, 1],
        "ref_x_range": [0, 2 * np.pi],
    },
}

# ---------------------------------------------------------------------------
# Experiment registry
# ---------------------------------------------------------------------------
ALLEN_CAHN_EXPERIMENTS = [
    {
        "name":          "B2_baseline",
        "label":         "nn.MHA 2-head baseline (sanity check, expect ~0.484)",
        "pde":           "allen_cahn",
        "heads":         2,
        "kernel_config": None,
        "use_nn_mha":    True,
        "iters":         500,
    },
    {
        "name":          "HA_diverse",
        "label":         "PINNsformerHetero 4h: id+relu+sq+learn (diverse)",
        "pde":           "allen_cahn",
        "heads":         4,
        "kernel_config": [
            ("identity",  "identity"),
            ("relu",      "relu"),
            ("square",    "square"),
            ("learnable", "learnable"),
        ],
        "use_nn_mha":    False,
        "iters":         500,
    },
    {
        "name":          "HB_5050",
        "label":         "PINNsformerHetero 4h: 2xid+2xrelu (50/50 split)",
        "pde":           "allen_cahn",
        "heads":         4,
        "kernel_config": [
            ("identity",  "identity"),
            ("identity",  "identity"),
            ("relu",      "relu"),
            ("relu",      "relu"),
        ],
        "use_nn_mha":    False,
        "iters":         500,
    },
    {
        "name":          "AsymA",
        "label":         "PINNsformerHetero 4h: asymmetric Q/K kernels",
        "pde":           "allen_cahn",
        "heads":         4,
        "kernel_config": [
            ("identity",  "relu"),
            ("relu",      "identity"),
            ("square",    "square"),
            ("learnable", "learnable"),
        ],
        "use_nn_mha":    False,
        "iters":         500,
    },
]

TIMING_EXPERIMENT = {
    "name":          "timing_convection_baseline",
    "label":         "Convection baseline 50-iter timing (L4 vs T4 benchmark)",
    "pde":           "convection",
    "heads":         2,
    "kernel_config": None,
    "use_nn_mha":    True,
    "iters":         50,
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


def make_model(exp: dict, device: str) -> nn.Module:
    if exp["use_nn_mha"]:
        model = PINNsformer(
            d_out=1, d_model=D_MODEL, d_hidden=D_HIDDEN,
            N=N_LAYERS, heads=exp["heads"],
        )
    else:
        model = PINNsformerHetero(
            d_out=1, d_model=D_MODEL, d_hidden=D_HIDDEN,
            N=N_LAYERS, heads=exp["heads"],
            kernel_config=exp["kernel_config"],
        )
    model.apply(init_weights)
    return model.to(device)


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
        res[:, :, 0:1],     res[:, :, 1:2],     # x_res,   t_res
        b_left[:, :, 0:1],  b_left[:, :, 1:2],  # x_left,  t_left
        b_upper[:, :, 0:1], b_upper[:, :, 1:2],  # x_upper, t_upper
        b_lower[:, :, 0:1], b_lower[:, :, 1:2],  # x_lower, t_lower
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
def make_allen_cahn_closure(model, optim, x_res, t_res, x_upper, t_upper,
                              x_lower, t_lower, x_left, t_left, eps=0.01):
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


def make_convection_closure(model, optim, x_res, t_res, x_upper, t_upper,
                              x_lower, t_lower, x_left, t_left, beta=50.0):
    def closure():
        optim.zero_grad()
        pred_res   = model(x_res,   t_res)
        pred_upper = model(x_upper, t_upper)
        pred_lower = model(x_lower, t_lower)
        pred_left  = model(x_left,  t_left)

        u_x = torch.autograd.grad(pred_res, x_res,
                                   torch.ones_like(pred_res),
                                   retain_graph=True, create_graph=True)[0]
        u_t = torch.autograd.grad(pred_res, t_res,
                                   torch.ones_like(pred_res),
                                   retain_graph=True, create_graph=True)[0]

        loss_res = torch.mean((u_t + beta * u_x) ** 2)
        loss_bc  = torch.mean((pred_upper - pred_lower) ** 2)
        loss_ic  = torch.mean((pred_left[:, 0] - torch.sin(x_left[:, 0])) ** 2)

        loss = loss_res + loss_bc + loss_ic
        loss.backward()
        return loss
    return closure


CLOSURE_FACTORY = {
    "allen_cahn": make_allen_cahn_closure,
    "convection": make_convection_closure,
}


# ---------------------------------------------------------------------------
# Reference solution loading & evaluation
# ---------------------------------------------------------------------------
def load_reference(pde: str):
    cfg = PDE_CONFIG[pde]
    mat_path = cfg["ref_mat"]
    if not os.path.exists(mat_path):
        print(f"  [WARN] Reference not found: {mat_path}")
        return None

    mat = scipy.io.loadmat(mat_path)
    key = cfg["ref_key"]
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

    interp = RegularGridInterpolator(
        (t_ref, x_ref), u_ref, method="linear",
        bounds_error=False, fill_value=None
    )
    t_eval = np.linspace(cfg["t_range"][0], cfg["t_range"][1], GRID_TEST)
    x_eval = np.linspace(cfg["x_range"][0], cfg["x_range"][1], GRID_TEST)
    tt, xx = np.meshgrid(t_eval, x_eval, indexing="ij")
    pts    = np.stack([tt.ravel(), xx.ravel()], axis=-1)
    u_eval = interp(pts).reshape(GRID_TEST, GRID_TEST)

    denom_l2 = float(np.sqrt(np.sum(u_eval ** 2) + 1e-10))
    denom_l1 = float(np.sum(np.abs(u_eval)) + 1e-10)

    rl2 = float(np.sqrt(np.sum((u_eval - pred) ** 2)) / denom_l2)
    rl1 = float(np.sum(np.abs(u_eval - pred)) / denom_l1)
    return rl1, rl2


# ---------------------------------------------------------------------------
# Incremental results I/O
# ---------------------------------------------------------------------------
RESULTS_PATH = os.path.join(REPO_ROOT, "results", "l4_allen_cahn_results.json")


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


def already_done(name: str, pde: str) -> bool:
    for r in load_results():
        if r.get("name") == name and r.get("pde") == pde and r.get("completed"):
            return True
    return False


# ---------------------------------------------------------------------------
# Core training loop
# ---------------------------------------------------------------------------
def run_experiment(exp: dict, device: str) -> dict:
    name   = exp["name"]
    label  = exp["label"]
    pde    = exp["pde"]
    iters  = exp["iters"]

    print(f"\n{'='*70}")
    print(f"  [{datetime.datetime.now().strftime('%H:%M:%S')}]")
    print(f"  Exp   : {name}")
    print(f"  Config: {label}")
    print(f"  PDE   : {pde}")
    print(f"  Iters : {iters}")
    print(f"  Device: {device}")
    print(f"{'='*70}")

    set_seed(SEED)
    model    = make_model(exp, device)
    n_params = get_n_params(model)
    head_dim = D_MODEL // exp["heads"]
    print(f"  Params  : {n_params:,}")
    print(f"  Heads   : {exp['heads']} (head_dim={head_dim})")

    tensors = build_train_tensors(pde, device)
    x_res, t_res, x_left, t_left, x_upper, t_upper, x_lower, t_lower = tensors

    optim   = LBFGS(model.parameters(), line_search_fn="strong_wolfe", max_iter=20)
    closure = CLOSURE_FACTORY[pde](
        model, optim,
        x_res, t_res, x_upper, t_upper, x_lower, t_lower, x_left, t_left,
    )

    losses     = []
    iter_times = []
    log_every  = max(1, iters // 10)

    if device != "cpu":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for i in range(iters):
        it0  = time.perf_counter()
        loss = optim.step(closure)
        if device != "cpu":
            torch.cuda.synchronize(device)
        it1 = time.perf_counter()

        losses.append(float(loss.item()))
        iter_times.append(it1 - it0)

        if (i + 1) % log_every == 0 or i == 0:
            elapsed = time.perf_counter() - t0
            eta_s   = (elapsed / (i + 1)) * (iters - i - 1)
            print(f"  iter {i+1:4d}/{iters}  loss={loss.item():.6e}  "
                  f"iter={iter_times[-1]:.2f}s  elapsed={elapsed:.0f}s  "
                  f"ETA={eta_s/60:.1f}min")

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
            kp = model.get_kernel_params()
            # Convert tensors to floats for JSON serialization
            def _serialize(obj):
                if isinstance(obj, torch.Tensor):
                    return obj.detach().cpu().tolist()
                if isinstance(obj, dict):
                    return {k: _serialize(v) for k, v in obj.items()}
                if isinstance(obj, list):
                    return [_serialize(v) for v in obj]
                return obj
            kernel_params = _serialize(kp)
        except Exception as e:
            print(f"  [WARN] Could not collect kernel params: {e}")

    record = {
        "name":          name,
        "label":         label,
        "pde":           pde,
        "heads":         exp["heads"],
        "head_dim":      head_dim,
        "use_nn_mha":    exp["use_nn_mha"],
        "kernel_config": exp.get("kernel_config"),
        "n_params":      n_params,
        "num_iters":     iters,
        "total_wall_s":  total_wall,
        "mean_iter_s":   float(np.mean(iter_times)),
        "final_loss":    losses[-1],
        "losses":        losses,
        "rl1":           rl1,
        "rl2":           rl2,
        "kernel_params": kernel_params,
        "device":        device,
        "gpu":           torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "completed":     True,
        "timestamp":     datetime.datetime.now().isoformat(),
    }
    return record


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\n{'#'*70}")
    print(f"  L4 Allen-Cahn Batch Experiments")
    print(f"  torch={torch.__version__}  device={device}")
    if device != "cpu":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        cap = torch.cuda.get_device_capability(0)
        print(f"  Compute capability: {cap[0]}.{cap[1]}")
    print(f"  Started: {datetime.datetime.now().isoformat()}")
    print(f"{'#'*70}")

    # --- Allen-Cahn experiments ---
    for exp in ALLEN_CAHN_EXPERIMENTS:
        if already_done(exp["name"], exp["pde"]):
            print(f"\n  [SKIP] {exp['name']} on {exp['pde']} already completed.")
            continue
        record = run_experiment(exp, device)
        save_result(record)

    # --- Timing benchmark: convection baseline ---
    timing_exp = TIMING_EXPERIMENT
    if already_done(timing_exp["name"], timing_exp["pde"]):
        print(f"\n  [SKIP] {timing_exp['name']} on {timing_exp['pde']} already completed.")
    else:
        record = run_experiment(timing_exp, device)
        save_result(record)

    # --- Final summary ---
    print(f"\n\n{'#'*70}")
    print(f"  FINAL SUMMARY")
    print(f"{'#'*70}")
    results = load_results()
    print(f"  {'Name':<30}  {'PDE':<12}  {'rL2':>8}  {'Loss':>12}  {'Time':>8}  {'Iter/s':>8}")
    print(f"  {'-'*30}  {'-'*12}  {'-'*8}  {'-'*12}  {'-'*8}  {'-'*8}")
    for r in results:
        rl2_str = f"{r['rl2']:.4f}" if r.get('rl2') is not None else "N/A"
        print(f"  {r['name']:<30}  {r['pde']:<12}  {rl2_str:>8}  "
              f"{r['final_loss']:>12.4e}  {r['total_wall_s']:>7.0f}s  "
              f"{r['mean_iter_s']:>7.2f}s")

    print(f"\n  Finished: {datetime.datetime.now().isoformat()}")
    print(f"  Results: {RESULTS_PATH}")
    print(f"{'#'*70}\n")


if __name__ == "__main__":
    main()
