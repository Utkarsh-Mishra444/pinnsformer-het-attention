#!/usr/bin/env python3
"""Allen-Cahn with Causal Training (Wang et al. "Respecting Causality").

Standard PINNs get rL2 ~ 0.45 on Allen-Cahn because the loss landscape is
deceptive: later time points have small residuals even when the solution is
wrong. Causal training fixes this by weighting the residual loss temporally.

Causal weighting:
    - Sort collocation points by time
    - Compute per-time-step residual: R(t_i) = mean(residual^2 at time t_i)
    - Compute causal weight: w(t_i) = exp(-eps * sum(R(t_j) for j < i))
    - Weighted loss: L_res = sum(w(t_i) * R(t_i)) / sum(w(t_i))
    - eps starts small (1.0) and doubles every 100 iters (curriculum up to 32)

Experiments:
    1. B2_baseline        - PINNsformer (nn.MHA), NO causal weighting
    2. B2_causal          - PINNsformer (nn.MHA), WITH causal weighting
    3. HA_diverse_causal  - PINNsformerHetero (diverse 4-head), WITH causal

Self-contained, ready for Colab.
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
NUM_ITERS   = 500
LOG_EVERY   = 50

# Causal training schedule
EPS_INIT    = 1.0      # starting epsilon
EPS_MULT    = 2.0      # multiply by this
EPS_EVERY   = 100      # every N iters
EPS_MAX     = 32.0     # cap

# Allen-Cahn PDE parameter
AC_EPS      = 0.01     # diffusion coefficient in the Allen-Cahn equation

# Reference data
REF_MAT   = os.path.join(REPO_ROOT, "data", "allen_cahn", "allen_cahn.mat")
REF_KEY   = "u"
X_RANGE   = [-1, 1]
T_RANGE   = [0, 1]

RESULTS_PATH = os.path.join(REPO_ROOT, "results", "allen_cahn_causal.json")

# ---------------------------------------------------------------------------
# Experiment registry
# ---------------------------------------------------------------------------
EXPERIMENTS = [
    {
        "name":          "B2_baseline",
        "label":         "PINNsformer nn.MHA 2-head, NO causal weighting (control)",
        "heads":         2,
        "kernel_config": None,
        "use_nn_mha":    True,
        "causal":        False,
    },
    {
        "name":          "B2_causal",
        "label":         "PINNsformer nn.MHA 2-head, WITH causal weighting",
        "heads":         2,
        "kernel_config": None,
        "use_nn_mha":    True,
        "causal":        True,
    },
    {
        "name":          "HA_diverse_causal",
        "label":         "PINNsformerHetero 4-head diverse, WITH causal weighting",
        "heads":         4,
        "kernel_config": [
            ("identity",  "identity"),
            ("relu",      "relu"),
            ("square",    "square"),
            ("learnable", "learnable"),
        ],
        "use_nn_mha":    False,
        "causal":        True,
    },
]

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


# ---------------------------------------------------------------------------
# Data construction
# ---------------------------------------------------------------------------
def build_train_tensors(device: str):
    """Build training tensors for Allen-Cahn on 51x51 grid.

    Returns:
        x_res, t_res, x_left, t_left, x_upper, t_upper, x_lower, t_lower
        AND unique_times: sorted unique time values from the raw collocation
            grid (before make_time_sequence), shape (51,).
        AND time_indices: list of length 51, where time_indices[i] is a 1-D
            LongTensor of row indices in x_res (dim 0) whose base time == unique_times[i].
    """
    res_raw, b_left, b_right, b_upper, b_lower = get_data(
        X_RANGE, T_RANGE, GRID_TRAIN, GRID_TRAIN
    )
    # res_raw shape: (2601, 2) — columns are (x, t)
    # The meshgrid in get_data uses np.meshgrid(x, t), so res_raw[:,1] contains
    # the time coordinate.  With 51x51 grid, there are 51 unique time values.
    raw_times = res_raw[:, 1]  # (2601,)
    unique_times = np.sort(np.unique(raw_times))  # (51,)

    # Build per-time-slice index mapping (before make_time_sequence, but the
    # row ordering is preserved by make_time_sequence — it just adds a sequence
    # dimension at axis 1).
    time_indices = []
    for t_val in unique_times:
        idx = np.where(np.isclose(raw_times, t_val, atol=1e-10))[0]
        time_indices.append(torch.tensor(idx, dtype=torch.long))

    # Apply pseudo-sequence expansion
    res     = make_time_sequence(res_raw,  num_step=NUM_STEP, step=STEP_DT)
    b_left  = make_time_sequence(b_left,   num_step=NUM_STEP, step=STEP_DT)
    b_upper = make_time_sequence(b_upper,  num_step=NUM_STEP, step=STEP_DT)
    b_lower = make_time_sequence(b_lower,  num_step=NUM_STEP, step=STEP_DT)

    def t(arr):
        return torch.tensor(arr, dtype=torch.float32, requires_grad=True).to(device)

    res, b_left, b_upper, b_lower = t(res), t(b_left), t(b_upper), t(b_lower)

    return (
        res[:, :, 0:1],     res[:, :, 1:2],      # x_res,   t_res
        b_left[:, :, 0:1],  b_left[:, :, 1:2],    # x_left,  t_left
        b_upper[:, :, 0:1], b_upper[:, :, 1:2],    # x_upper, t_upper
        b_lower[:, :, 0:1], b_lower[:, :, 1:2],    # x_lower, t_lower
        unique_times,                               # (51,) numpy
        time_indices,                               # list of 51 LongTensors
    )


def build_test_tensor(device: str):
    res_test, _, _, _, _ = get_data(X_RANGE, T_RANGE, GRID_TEST, GRID_TEST)
    res_test = make_time_sequence(res_test, num_step=NUM_STEP, step=STEP_DT)
    return torch.tensor(res_test, dtype=torch.float32).to(device)


# ---------------------------------------------------------------------------
# Causal epsilon schedule
# ---------------------------------------------------------------------------
def get_epsilon(iteration: int) -> float:
    """Compute epsilon for the causal weighting at a given iteration.

    eps = EPS_INIT * (EPS_MULT ^ floor(iteration / EPS_EVERY)),  capped at EPS_MAX.
    """
    power = iteration // EPS_EVERY
    eps = EPS_INIT * (EPS_MULT ** power)
    return min(eps, EPS_MAX)


# ---------------------------------------------------------------------------
# PDE closures
# ---------------------------------------------------------------------------
def make_allen_cahn_closure_standard(model, optim, x_res, t_res,
                                      x_upper, t_upper, x_lower, t_lower,
                                      x_left, t_left):
    """Standard (non-causal) Allen-Cahn closure — baseline."""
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

        # PDE residual: u_t - eps*u_xx - 5u + 5u^3 = 0
        loss_res = torch.mean(
            (u_t - AC_EPS * u_xx - 5.0 * pred_res + 5.0 * pred_res ** 3) ** 2
        )

        # Boundary conditions: u(-1,t) = u(1,t) = -1
        loss_bc  = (torch.mean((pred_upper - (-1.0)) ** 2) +
                    torch.mean((pred_lower - (-1.0)) ** 2))

        # Initial condition: u(x,0) = x^2 * cos(pi*x)
        ic_tgt   = x_left[:, 0] ** 2 * torch.cos(np.pi * x_left[:, 0])
        loss_ic  = torch.mean((pred_left[:, 0] - ic_tgt) ** 2)

        loss = loss_res + loss_bc + loss_ic
        loss.backward()
        return loss
    return closure


def make_allen_cahn_closure_causal(model, optim, x_res, t_res,
                                    x_upper, t_upper, x_lower, t_lower,
                                    x_left, t_left,
                                    time_indices, eps_fn):
    """Causal Allen-Cahn closure.

    Args:
        time_indices: list of 51 LongTensors, each giving the row indices of
                      collocation points at a particular time slice (sorted by
                      ascending time).
        eps_fn:       callable() -> float, returns current epsilon. The caller
                      updates the underlying iteration counter externally.
    """
    # Pre-move index tensors to the same device
    device = x_res.device
    time_indices_dev = [idx.to(device) for idx in time_indices]
    n_slices = len(time_indices_dev)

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

        # Full residual per collocation point (no reduction yet)
        residual_sq = (u_t - AC_EPS * u_xx - 5.0 * pred_res + 5.0 * pred_res ** 3) ** 2
        # residual_sq shape: (N_col, seq_len, 1)

        # --- Causal weighting ---
        eps_causal = eps_fn()

        # Compute per-time-slice mean residual: R(t_i)
        R = []
        for idx in time_indices_dev:
            # idx selects rows (collocation points) at this time slice
            # residual_sq[idx] shape: (n_x_at_this_t, seq_len, 1)
            R.append(torch.mean(residual_sq[idx]))
        R = torch.stack(R)  # (n_slices,)

        # Compute causal weights: w(t_i) = exp(-eps * cumsum(R(t_j) for j < i))
        # cumsum gives sum(R(t_j) for j <= i), so we shift by one:
        #   prefix_sum[i] = sum(R(t_j) for j < i)
        cumR = torch.cumsum(R, dim=0)
        # Shift: prefix_sum[0]=0, prefix_sum[i]=cumR[i-1] for i>=1
        prefix_sum = torch.zeros_like(cumR)
        prefix_sum[1:] = cumR[:-1]

        w = torch.exp(-eps_causal * prefix_sum)  # (n_slices,)

        # Detach weights so gradients flow only through R, not through w
        # (standard practice from Wang et al.)
        w = w.detach()

        # Weighted residual loss
        loss_res = torch.sum(w * R) / torch.sum(w)

        # Boundary conditions: u(-1,t) = u(1,t) = -1
        loss_bc  = (torch.mean((pred_upper - (-1.0)) ** 2) +
                    torch.mean((pred_lower - (-1.0)) ** 2))

        # Initial condition: u(x,0) = x^2 * cos(pi*x)
        ic_tgt   = x_left[:, 0] ** 2 * torch.cos(np.pi * x_left[:, 0])
        loss_ic  = torch.mean((pred_left[:, 0] - ic_tgt) ** 2)

        loss = loss_res + loss_bc + loss_ic
        loss.backward()
        return loss
    return closure


# ---------------------------------------------------------------------------
# Reference solution loading & evaluation
# ---------------------------------------------------------------------------
def load_reference():
    if not os.path.exists(REF_MAT):
        print(f"  [WARN] Reference not found: {REF_MAT}")
        return None

    mat = scipy.io.loadmat(REF_MAT)
    key = REF_KEY
    if key not in mat:
        for k in ["u", "usol", "uu", "sol"]:
            if k in mat:
                key = k
                break
        else:
            print(f"  [WARN] Key '{REF_KEY}' not in mat. Keys: {list(mat.keys())}")
            return None

    u_ref = mat[key]
    expected = (101, 101)
    if u_ref.shape == expected:
        pass
    elif u_ref.shape == (expected[1], expected[0]):
        u_ref = u_ref.T
    else:
        u_ref = u_ref.reshape(expected[0], -1)[:, :expected[1]]

    nt, nx = u_ref.shape
    t_ref = np.linspace(T_RANGE[0], T_RANGE[1], nt)
    x_ref = np.linspace(X_RANGE[0], X_RANGE[1], nx)
    return u_ref, x_ref, t_ref


def compute_errors(model, device: str):
    ref = load_reference()
    if ref is None:
        return None, None

    u_ref, x_ref, t_ref = ref

    res_test = build_test_tensor(device)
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
    t_eval = np.linspace(T_RANGE[0], T_RANGE[1], GRID_TEST)
    x_eval = np.linspace(X_RANGE[0], X_RANGE[1], GRID_TEST)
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


# ---------------------------------------------------------------------------
# Core training loop
# ---------------------------------------------------------------------------
def run_experiment(exp: dict, device: str) -> dict:
    name   = exp["name"]
    label  = exp["label"]
    causal = exp["causal"]

    print(f"\n{'='*70}")
    print(f"  [{datetime.datetime.now().strftime('%H:%M:%S')}]")
    print(f"  Exp   : {name}")
    print(f"  Config: {label}")
    print(f"  Causal: {causal}")
    print(f"  Iters : {NUM_ITERS}")
    print(f"  Device: {device}")
    print(f"{'='*70}")

    set_seed(SEED)
    model    = make_model(exp, device)
    n_params = get_n_params(model)
    head_dim = D_MODEL // exp["heads"]
    print(f"  Params  : {n_params:,}")
    print(f"  Heads   : {exp['heads']} (head_dim={head_dim})")

    data = build_train_tensors(device)
    x_res, t_res, x_left, t_left, x_upper, t_upper, x_lower, t_lower, \
        unique_times, time_indices = data

    optim = LBFGS(model.parameters(), line_search_fn="strong_wolfe", max_iter=20)

    # Mutable container for the current iteration (read by eps_fn inside closure)
    iter_state = {"current": 0}

    if causal:
        def eps_fn():
            return get_epsilon(iter_state["current"])

        closure = make_allen_cahn_closure_causal(
            model, optim,
            x_res, t_res, x_upper, t_upper, x_lower, t_lower, x_left, t_left,
            time_indices, eps_fn,
        )
        print(f"  Causal eps schedule: {EPS_INIT} -> {EPS_MAX} "
              f"(x{EPS_MULT} every {EPS_EVERY} iters)")
    else:
        closure = make_allen_cahn_closure_standard(
            model, optim,
            x_res, t_res, x_upper, t_upper, x_lower, t_lower, x_left, t_left,
        )

    losses     = []
    eps_log    = []
    iter_times = []

    if device != "cpu":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for i in range(NUM_ITERS):
        iter_state["current"] = i
        cur_eps = get_epsilon(i) if causal else 0.0

        it0  = time.perf_counter()
        loss = optim.step(closure)
        if device != "cpu":
            torch.cuda.synchronize(device)
        it1  = time.perf_counter()

        losses.append(float(loss.item()))
        eps_log.append(cur_eps)
        iter_times.append(it1 - it0)

        if (i + 1) % LOG_EVERY == 0 or i == 0:
            elapsed = time.perf_counter() - t0
            eta_s   = (elapsed / (i + 1)) * (NUM_ITERS - i - 1)
            eps_str = f"  eps={cur_eps:.1f}" if causal else ""
            print(f"  iter {i+1:4d}/{NUM_ITERS}  loss={loss.item():.6e}  "
                  f"iter={iter_times[-1]:.2f}s  elapsed={elapsed:.0f}s  "
                  f"ETA={eta_s/60:.1f}min{eps_str}")

    total_wall = time.perf_counter() - t0
    print(f"\n  Total wall: {total_wall:.1f}s ({total_wall/60:.1f}min)")
    print(f"  Final loss: {losses[-1]:.6e}")

    # Evaluate
    rl1, rl2 = compute_errors(model, device)
    if rl2 is not None:
        print(f"  rL1={rl1:.6f}  rL2={rl2:.6f}")
    else:
        print(f"  [WARN] Could not compute rL2 (reference file missing?)")

    # Collect learnable kernel params if applicable
    kernel_params = None
    if not exp["use_nn_mha"] and hasattr(model, "get_kernel_params"):
        try:
            kp = model.get_kernel_params()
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
        "pde":           "allen_cahn",
        "heads":         exp["heads"],
        "head_dim":      head_dim,
        "use_nn_mha":    exp["use_nn_mha"],
        "kernel_config": exp.get("kernel_config"),
        "causal":        causal,
        "eps_schedule":  {
            "init": EPS_INIT, "mult": EPS_MULT,
            "every": EPS_EVERY, "max": EPS_MAX,
        } if causal else None,
        "n_params":      n_params,
        "num_iters":     NUM_ITERS,
        "total_wall_s":  total_wall,
        "mean_iter_s":   float(np.mean(iter_times)),
        "final_loss":    losses[-1],
        "losses":        losses,
        "eps_history":   eps_log if causal else None,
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
    print(f"  Allen-Cahn Causal Training Experiments")
    print(f"  torch={torch.__version__}  device={device}")
    if device != "cpu":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  Started: {datetime.datetime.now().isoformat()}")
    print(f"{'#'*70}")

    print(f"\n  Causal eps schedule: {EPS_INIT} -> {EPS_MAX} "
          f"(x{EPS_MULT} every {EPS_EVERY} iters)")
    print(f"  Iter schedule examples: "
          f"iter 0 -> eps={get_epsilon(0):.1f}, "
          f"iter 100 -> eps={get_epsilon(100):.1f}, "
          f"iter 200 -> eps={get_epsilon(200):.1f}, "
          f"iter 300 -> eps={get_epsilon(300):.1f}, "
          f"iter 400 -> eps={get_epsilon(400):.1f}")

    for exp in EXPERIMENTS:
        record = run_experiment(exp, device)
        save_result(record)

    # --- Final summary ---
    print(f"\n\n{'#'*70}")
    print(f"  FINAL SUMMARY — Allen-Cahn Causal Training")
    print(f"{'#'*70}")
    results = load_results()
    print(f"\n  {'Name':<25}  {'Causal':>6}  {'rL2':>8}  {'Loss':>12}  {'Time':>8}")
    print(f"  {'-'*25}  {'-'*6}  {'-'*8}  {'-'*12}  {'-'*8}")
    for r in results:
        rl2_str = f"{r['rl2']:.4f}" if r.get('rl2') is not None else "N/A"
        causal_str = "YES" if r.get("causal") else "NO"
        print(f"  {r['name']:<25}  {causal_str:>6}  {rl2_str:>8}  "
              f"{r['final_loss']:>12.4e}  {r['total_wall_s']:>7.0f}s")

    print(f"\n  Results: {RESULTS_PATH}")
    print(f"  Finished: {datetime.datetime.now().isoformat()}")
    print(f"{'#'*70}\n")


if __name__ == "__main__":
    main()
