"""Allen-Cahn causal / curriculum training.

Extends baseline_diagnose.py with two strategies to defeat the rL2 ~0.48
plateau that plain PINN training falls into on AC (eps=0.01):

  1. --strategy curriculum : time-marching curriculum. The residual loss is
     evaluated only on collocation points with t <= T_k, where T_k grows
     through a sequence of stages. At each stage we do `--stage-adam` Adam
     iters and optionally `--stage-lbfgs` LBFGS outer iters. IC/BC losses
     are always on the full boundary (they don't depend on t).

  2. --strategy causal     : Wang et al. 2022 per-time-slice causal weighting.
     Let R(t_i) = mean residual^2 at time slice t_i. Weight
         w(t_i) = exp(-eps_c * sum_{j<i} R(t_j)),   w detached.
     Loss_res = sum(w_i * R_i) / sum(w_i).

Both strategies use the baseline PINNsformer (d_model=32, N=1, heads=2,
packed nn.MHA). Same init (xavier, bias 0.01), same dt, same 51x51 grid,
same NUM_STEP=5 pseudo-sequence as baseline_diagnose.py.

Saves JSON + pred npy in the same layout as baseline_diagnose.py:
    results/diag_allen_cahn_{tag}.json
    results/diag_allen_cahn_{tag}_pred.npy

Usage examples:

  # Smoke test (CPU, curriculum, 50 iters total)
  python scripts/ac_causal.py --strategy curriculum \\
        --stages 5 --stage-adam 10 --stage-lbfgs 0 \\
        --lam-ic 100 --lam-bc 10 --tag ac_curr_smoke

  # Full T4 run: curriculum, 10 stages, 300 Adam + 50 LBFGS each,
  # plus 500 LBFGS global refine at the end.
  python scripts/ac_causal.py --strategy curriculum \\
        --stages 10 --stage-adam 300 --stage-lbfgs 50 \\
        --final-lbfgs 500 --lam-ic 100 --lam-bc 10 \\
        --tag ac_curr10_a300_l50_f500

  # Wang causal weights
  python scripts/ac_causal.py --strategy causal \\
        --adam-iters 5000 --lbfgs-iters 1000 \\
        --eps-causal 10.0 --lam-ic 100 --lam-bc 10 \\
        --tag ac_causal_e10
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.io
import torch
import torch.nn as nn
from scipy.interpolate import RegularGridInterpolator
from torch.optim import LBFGS, Adam

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
sys.path.insert(0, REPO_ROOT)

from util import get_data, make_time_sequence, get_n_params
from model.pinnsformer import PINNsformer

# -----------------------------------------------------------------------------
# Constants — keep in lockstep with baseline_diagnose.py so results are
# directly comparable.
# -----------------------------------------------------------------------------
GRID_TRAIN = 51
GRID_TEST = 101
NUM_STEP = 5
D_MODEL = 32
D_HIDDEN = 512
N_LAYERS = 1

X_RANGE = [-1.0, 1.0]
T_RANGE = [0.0, 1.0]
AC_EPS = 0.01  # Allen-Cahn diffusion coefficient

REF_MAT = os.path.join(REPO_ROOT, "demo", "allen_cahn", "allen_cahn.mat")
REF_KEY = "u"


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0.01)


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
def build_tensors(dt, device):
    """Build Allen-Cahn train tensors and per-time-slice index arrays.

    Returns:
      tensors: dict with keys x_res, t_res, x_left, t_left, x_upper, t_upper,
               x_lower, t_lower (all requires_grad=True on device).
      base_t_res: (N_col,) numpy, the BASE (pre-make_time_sequence) time value
                  of each collocation row. Used to build time-slice indices.
      unique_times: (n_slices,) numpy, sorted unique base-time values.
      time_indices: list of torch.LongTensor on device, one per unique time.
    """
    res_raw, b_left, _b_right, b_upper, b_lower = get_data(
        X_RANGE, T_RANGE, GRID_TRAIN, GRID_TRAIN
    )
    # res_raw has shape (N_col, 2) = (x, t). Rows share the same t within each
    # x-row of the meshgrid.
    base_t_res = res_raw[:, 1].copy()
    unique_times = np.sort(np.unique(base_t_res))

    time_indices = []
    for t_val in unique_times:
        idx = np.where(np.isclose(base_t_res, t_val, atol=1e-10))[0]
        time_indices.append(torch.tensor(idx, dtype=torch.long, device=device))

    res = make_time_sequence(res_raw, num_step=NUM_STEP, step=dt)
    b_left = make_time_sequence(b_left, num_step=NUM_STEP, step=dt)
    b_upper = make_time_sequence(b_upper, num_step=NUM_STEP, step=dt)
    b_lower = make_time_sequence(b_lower, num_step=NUM_STEP, step=dt)

    def tt(a):
        return torch.tensor(a, dtype=torch.float32, requires_grad=True).to(device)

    res = tt(res)
    b_left = tt(b_left)
    b_upper = tt(b_upper)
    b_lower = tt(b_lower)

    tensors = {
        "x_res": res[:, :, 0:1], "t_res": res[:, :, 1:2],
        "x_left": b_left[:, :, 0:1], "t_left": b_left[:, :, 1:2],
        "x_upper": b_upper[:, :, 0:1], "t_upper": b_upper[:, :, 1:2],
        "x_lower": b_lower[:, :, 0:1], "t_lower": b_lower[:, :, 1:2],
    }
    return tensors, base_t_res, unique_times, time_indices


def build_test(dt, device):
    res_test, *_ = get_data(X_RANGE, T_RANGE, GRID_TEST, GRID_TEST)
    res_test = make_time_sequence(res_test, num_step=NUM_STEP, step=dt)
    return torch.tensor(res_test, dtype=torch.float32).to(device)


# -----------------------------------------------------------------------------
# Losses
# -----------------------------------------------------------------------------
def compute_ac_residual_sq(model, tensors):
    """Compute the per-point squared AC residual (u_t - eps u_xx - 5u + 5u^3)^2
    and the boundary / IC losses.

    Returns: residual_sq (shape like x_res), loss_bc (scalar), loss_ic (scalar),
             pred_res (unused externally but returned for debugging).
    """
    x_res, t_res = tensors["x_res"], tensors["t_res"]
    x_left, t_left = tensors["x_left"], tensors["t_left"]
    x_upper, t_upper = tensors["x_upper"], tensors["t_upper"]
    x_lower, t_lower = tensors["x_lower"], tensors["t_lower"]

    pred_res = model(x_res, t_res)
    pred_upper = model(x_upper, t_upper)
    pred_lower = model(x_lower, t_lower)
    pred_left = model(x_left, t_left)

    u_x = torch.autograd.grad(pred_res, x_res, torch.ones_like(pred_res),
                              retain_graph=True, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x_res, torch.ones_like(u_x),
                               retain_graph=True, create_graph=True)[0]
    u_t = torch.autograd.grad(pred_res, t_res, torch.ones_like(pred_res),
                              retain_graph=True, create_graph=True)[0]

    residual = u_t - AC_EPS * u_xx - 5.0 * pred_res + 5.0 * pred_res ** 3
    residual_sq = residual ** 2

    loss_bc = (torch.mean((pred_upper - (-1.0)) ** 2)
               + torch.mean((pred_lower - (-1.0)) ** 2))
    ic_target = x_left[:, 0] ** 2 * torch.cos(np.pi * x_left[:, 0])
    loss_ic = torch.mean((pred_left[:, 0] - ic_target) ** 2)

    return residual_sq, loss_bc, loss_ic


def loss_curriculum(model, tensors, base_t_mask, lam_res, lam_ic, lam_bc):
    """Curriculum loss: residual evaluated only on points whose base-time is
    <= current T_k. base_t_mask is a torch BoolTensor on device, shape (N_col,).
    """
    residual_sq, loss_bc, loss_ic = compute_ac_residual_sq(model, tensors)
    # residual_sq shape: (N_col, seq_len, 1). Mask out rows with base_t > T_k.
    # Use mean over active rows only (denominator = sum(mask)*seq_len).
    active = residual_sq[base_t_mask]
    if active.numel() == 0:
        loss_res = residual_sq.sum() * 0.0  # zero with grad
    else:
        loss_res = active.mean()
    total = lam_res * loss_res + lam_bc * loss_bc + lam_ic * loss_ic
    return total, loss_res, loss_bc, loss_ic


def loss_causal(model, tensors, time_indices, eps_c, lam_res, lam_ic, lam_bc):
    """Wang causal weighting. eps_c is the causal tolerance (higher => more
    strongly enforce earlier-slice convergence before weighting later slices)."""
    residual_sq, loss_bc, loss_ic = compute_ac_residual_sq(model, tensors)
    # Per-slice mean residual
    R = torch.stack([residual_sq[idx].mean() for idx in time_indices])
    # prefix_sum[i] = sum_{j<i} R[j]
    cumR = torch.cumsum(R, dim=0)
    prefix_sum = torch.zeros_like(cumR)
    prefix_sum[1:] = cumR[:-1]
    w = torch.exp(-eps_c * prefix_sum).detach()
    loss_res = (w * R).sum() / (w.sum() + 1e-12)
    total = lam_res * loss_res + lam_bc * loss_bc + lam_ic * loss_ic
    return total, loss_res, loss_bc, loss_ic


def loss_plain(model, tensors, lam_res, lam_ic, lam_bc):
    """Plain residual loss (for final global refine, or control runs)."""
    residual_sq, loss_bc, loss_ic = compute_ac_residual_sq(model, tensors)
    loss_res = residual_sq.mean()
    total = lam_res * loss_res + lam_bc * loss_bc + lam_ic * loss_ic
    return total, loss_res, loss_bc, loss_ic


# -----------------------------------------------------------------------------
# Reference & evaluation (lifted from baseline_diagnose.py)
# -----------------------------------------------------------------------------
def load_ref():
    mat = scipy.io.loadmat(REF_MAT)
    key = REF_KEY
    if key not in mat:
        for k in ["u", "usol", "uu", "sol"]:
            if k in mat:
                key = k
                break
    u_ref = mat[key]
    # AC is (101, 101) in file already — no transpose needed (Insight #24 fix)
    if u_ref.shape != (GRID_TEST, GRID_TEST):
        nt, nx = u_ref.shape
        t_src = np.linspace(T_RANGE[0], T_RANGE[1], nt)
        x_src = np.linspace(X_RANGE[0], X_RANGE[1], nx)
        interp = RegularGridInterpolator((t_src, x_src), u_ref,
                                         bounds_error=False, fill_value=None)
        tt, xx = np.meshgrid(np.linspace(T_RANGE[0], T_RANGE[1], GRID_TEST),
                             np.linspace(X_RANGE[0], X_RANGE[1], GRID_TEST),
                             indexing="ij")
        u_ref = interp(np.stack([tt, xx], axis=-1))
    return u_ref


def evaluate(model, dt, device, return_pred=False):
    model.eval()
    test_seq = build_test(dt, device)
    with torch.no_grad():
        pred = model(test_seq[:, :, 0:1], test_seq[:, :, 1:2])
    pred = pred[:, 0, 0].cpu().numpy().reshape(GRID_TEST, GRID_TEST)
    u_ref = load_ref()
    rL2 = np.sqrt(np.mean((pred - u_ref) ** 2)) / np.sqrt(np.mean(u_ref ** 2))
    rL1 = np.mean(np.abs(pred - u_ref)) / np.mean(np.abs(u_ref))
    model.train()
    if return_pred:
        return float(rL1), float(rL2), pred
    return float(rL1), float(rL2)


# -----------------------------------------------------------------------------
# Training drivers
# -----------------------------------------------------------------------------
def run_adam(model, loss_fn, n_iters, lr, tag, log_every=200, history=None):
    if n_iters <= 0:
        return
    opt = Adam(model.parameters(), lr=lr)
    for it in range(n_iters):
        opt.zero_grad()
        total, lr_r, lr_b, lr_i = loss_fn()
        total.backward()
        opt.step()
        if it % log_every == 0 or it == n_iters - 1:
            print(f"[{tag}] adam {it}/{n_iters} total={total.item():.4e} "
                  f"res={lr_r.item():.4e} ic={lr_i.item():.4e} bc={lr_b.item():.4e}")
            if history is not None:
                history.append([it, total.item(), lr_r.item(),
                                lr_i.item(), lr_b.item()])


def run_lbfgs(model, loss_fn, n_iters, tag, log_every=10, history=None,
              eval_fn=None, eval_every=100, rL2_trace=None):
    if n_iters <= 0:
        return
    opt = LBFGS(model.parameters(), line_search_fn="strong_wolfe", max_iter=20,
                tolerance_change=1e-9, history_size=100)
    for it in range(n_iters):
        def closure():
            opt.zero_grad()
            total, *_ = loss_fn()
            total.backward()
            return total
        loss = opt.step(closure)
        if it % log_every == 0 or it == n_iters - 1:
            total, lr_r, lr_b, lr_i = loss_fn()
            print(f"[{tag}] lbfgs {it}/{n_iters} total={total.item():.4e} "
                  f"res={lr_r.item():.4e} ic={lr_i.item():.4e} bc={lr_b.item():.4e}")
            if history is not None:
                history.append([it, total.item(), lr_r.item(),
                                lr_i.item(), lr_b.item()])
        if eval_fn is not None and ((it + 1) % eval_every == 0 or it == n_iters - 1):
            rL1, rL2 = eval_fn()
            print(f"[{tag}] eval @ lbfgs {it+1}: rL2={rL2:.6f} rL1={rL1:.6f}")
            if rL2_trace is not None:
                rL2_trace.append([it + 1, rL1, rL2])


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--strategy", choices=["curriculum", "causal", "plain"],
                   required=True)

    # Common
    p.add_argument("--lam-res", type=float, default=1.0)
    p.add_argument("--lam-ic", type=float, default=100.0,
                   help="IC weight (default 100 — AC benefits from strong IC anchor)")
    p.add_argument("--lam-bc", type=float, default=10.0)
    p.add_argument("--dt", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", type=str, default="ac_causal")
    p.add_argument("--adam-lr", type=float, default=1e-3)

    # Curriculum-specific
    p.add_argument("--stages", type=int, default=10,
                   help="Number of curriculum stages (T_k = k/stages for k=1..stages)")
    p.add_argument("--stage-adam", type=int, default=300,
                   help="Adam iters per curriculum stage")
    p.add_argument("--stage-lbfgs", type=int, default=50,
                   help="LBFGS outer iters per curriculum stage")
    p.add_argument("--t0", type=float, default=0.1,
                   help="Initial time window T_1 for curriculum")

    # Causal-specific
    p.add_argument("--eps-causal", type=float, default=10.0,
                   help="Wang causal tolerance eps_c")

    # Global refine (after strategy)
    p.add_argument("--final-lbfgs", type=int, default=500,
                   help="Final plain-residual LBFGS refine on full domain")
    p.add_argument("--adam-iters", type=int, default=0,
                   help="Plain-strategy Adam warmup (used for strategy=plain "
                        "or as initial pre-curriculum warmup)")
    p.add_argument("--lbfgs-iters", type=int, default=1000,
                   help="Plain-strategy LBFGS iters (used when strategy=plain)")

    p.add_argument("--eval-every", type=int, default=100)

    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(args.seed)

    print(f"[{args.tag}] strategy={args.strategy} device={device}")
    print(f"[{args.tag}] lam=(res={args.lam_res},ic={args.lam_ic},bc={args.lam_bc}) "
          f"dt={args.dt} seed={args.seed}")

    model = PINNsformer(d_out=1, d_model=D_MODEL, d_hidden=D_HIDDEN,
                        N=N_LAYERS, heads=2)
    model.apply(init_weights)
    model = model.to(device)
    print(f"[{args.tag}] params={get_n_params(model)}")

    tensors, base_t, unique_times, time_indices = build_tensors(args.dt, device)
    base_t_gpu = torch.tensor(base_t, dtype=torch.float32, device=device)
    print(f"[{args.tag}] N_col={len(base_t)} n_time_slices={len(unique_times)} "
          f"t_range=[{unique_times[0]:.3f},{unique_times[-1]:.3f}]")

    history = {
        "adam": [], "lbfgs": [], "rL2_trace": [],
        "stages": [],  # for curriculum
    }

    def eval_fn():
        return evaluate(model, args.dt, device)

    t0 = time.time()

    # -------------------------------------------------------------------
    # Strategy dispatch
    # -------------------------------------------------------------------
    if args.strategy == "plain":
        loss_fn = lambda: loss_plain(model, tensors,
                                      args.lam_res, args.lam_ic, args.lam_bc)
        run_adam(model, loss_fn, args.adam_iters, args.adam_lr,
                 args.tag, log_every=500, history=history["adam"])
        run_lbfgs(model, loss_fn, args.lbfgs_iters, args.tag,
                  history=history["lbfgs"], eval_fn=eval_fn,
                  eval_every=args.eval_every, rL2_trace=history["rL2_trace"])

    elif args.strategy == "causal":
        loss_fn = lambda: loss_causal(
            model, tensors, time_indices, args.eps_causal,
            args.lam_res, args.lam_ic, args.lam_bc,
        )
        print(f"[{args.tag}] causal eps_c={args.eps_causal}")
        run_adam(model, loss_fn, args.adam_iters, args.adam_lr,
                 args.tag, log_every=500, history=history["adam"])
        run_lbfgs(model, loss_fn, args.lbfgs_iters, args.tag,
                  history=history["lbfgs"], eval_fn=eval_fn,
                  eval_every=args.eval_every, rL2_trace=history["rL2_trace"])

    elif args.strategy == "curriculum":
        # First, optional pre-curriculum Adam with plain loss to get the model
        # off ground zero (helps on AC).
        if args.adam_iters > 0:
            print(f"[{args.tag}] pre-curriculum Adam warmup ({args.adam_iters} iters)")
            plain_fn = lambda: loss_plain(model, tensors,
                                          args.lam_res, args.lam_ic, args.lam_bc)
            run_adam(model, plain_fn, args.adam_iters, args.adam_lr,
                     args.tag, log_every=500, history=history["adam"])

        t_k_list = np.linspace(args.t0, 1.0, args.stages)
        for k, T_k in enumerate(t_k_list):
            mask = base_t_gpu <= (T_k + 1e-9)
            mask_count = int(mask.sum().item())
            print(f"[{args.tag}] stage {k+1}/{args.stages}  T_k={T_k:.3f}  "
                  f"active_col={mask_count}/{len(base_t)}")
            loss_fn = lambda m=mask: loss_curriculum(
                model, tensors, m, args.lam_res, args.lam_ic, args.lam_bc,
            )
            run_adam(model, loss_fn, args.stage_adam, args.adam_lr,
                     f"{args.tag}/s{k+1}", log_every=max(1, args.stage_adam // 3),
                     history=history["adam"])
            if args.stage_lbfgs > 0:
                run_lbfgs(model, loss_fn, args.stage_lbfgs,
                          f"{args.tag}/s{k+1}",
                          log_every=max(1, args.stage_lbfgs // 5),
                          history=history["lbfgs"])
            # Evaluate after each stage
            rL1, rL2 = eval_fn()
            print(f"[{args.tag}] after stage {k+1} (T_k={T_k:.3f}): "
                  f"rL2={rL2:.6f} rL1={rL1:.6f}")
            history["stages"].append({"k": k+1, "T_k": float(T_k),
                                       "rL2": float(rL2), "rL1": float(rL1)})

    # -------------------------------------------------------------------
    # Final global refine
    # -------------------------------------------------------------------
    if args.final_lbfgs > 0 and args.strategy != "plain":
        print(f"[{args.tag}] final plain-residual LBFGS refine ({args.final_lbfgs} iters)")
        plain_fn = lambda: loss_plain(model, tensors,
                                       args.lam_res, args.lam_ic, args.lam_bc)
        run_lbfgs(model, plain_fn, args.final_lbfgs, f"{args.tag}/final",
                  history=history["lbfgs"], eval_fn=eval_fn,
                  eval_every=args.eval_every, rL2_trace=history["rL2_trace"])

    elapsed = time.time() - t0

    # Final eval + pred save
    rL1, rL2, pred = evaluate(model, args.dt, device, return_pred=True)
    print(f"[{args.tag}] DONE in {elapsed:.1f}s  FINAL rL2={rL2:.6f} rL1={rL1:.6f}")

    out = {
        "tag": args.tag, "pde": "allen_cahn", "strategy": args.strategy,
        "lam_res": args.lam_res, "lam_ic": args.lam_ic, "lam_bc": args.lam_bc,
        "dt": args.dt, "seed": args.seed,
        "stages": args.stages, "stage_adam": args.stage_adam,
        "stage_lbfgs": args.stage_lbfgs, "t0": args.t0,
        "eps_causal": args.eps_causal,
        "adam_iters": args.adam_iters, "lbfgs_iters": args.lbfgs_iters,
        "final_lbfgs": args.final_lbfgs,
        "elapsed_s": elapsed, "final_rL2": float(rL2), "final_rL1": float(rL1),
        "n_params": get_n_params(model),
        "history": history,
    }
    out_path = os.path.join(REPO_ROOT, "results", f"diag_allen_cahn_{args.tag}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    pred_path = os.path.join(REPO_ROOT, "results", f"diag_allen_cahn_{args.tag}_pred.npy")
    np.save(pred_path, pred)
    print(f"[{args.tag}] saved {out_path} and {pred_path}")


if __name__ == "__main__":
    main()
