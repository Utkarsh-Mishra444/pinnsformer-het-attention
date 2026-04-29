"""Baseline PINNsformer diagnostic — fix Burgers/AC failure.

Tests whether identity-kernel baseline PINNsformer can actually solve
Burgers and Allen-Cahn in the "really solving it" regime (rL2 < 0.1),
not the failure regime we saw in April (rL2 0.032 Burgers, 0.48 AC).

Knobs not in compiled_experiment.py:
- --adam-iters N     : Adam warmup before LBFGS (lr=1e-3)
- --lbfgs-iters N    : LBFGS outer iters (default 1000)
- --lam-ic LAM       : IC loss weight (default 1.0)
- --lam-bc LAM       : BC loss weight (default 1.0)
- --lam-res LAM      : residual weight (default 1.0)
- --dt DT            : pseudo-sequence Δt (default 1e-4)
- --seed SEED        : RNG seed (default 42)

Baseline model: PINNsformer(d_model=32, N=1, heads=2), xavier_uniform + bias=0.01.
This is B2_baseline — identity 2-head nn.MultiheadAttention.

Usage:
    python scripts/baseline_diagnose.py --pde allen_cahn \\
        --adam-iters 5000 --lbfgs-iters 1000 --lam-ic 100 --lam-bc 10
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
from model.pinnsformer_hetero import PINNsformerHetero

GRID_TRAIN = 51
GRID_TEST = 101
NUM_STEP = 5
D_MODEL = 32
D_HIDDEN = 512
N_LAYERS = 1

PDE_CONFIG = {
    "convection": {
        "x_range": [0, 2 * np.pi], "t_range": [0, 1],
        "ref_mat": os.path.join(REPO_ROOT, "data", "convection", "convection.mat"),
        "ref_key": "u", "ref_shape": (101, 101),
    },
    "burgers": {
        "x_range": [-1, 1], "t_range": [0, 1],
        "ref_mat": os.path.join(REPO_ROOT, "data", "burgers", "burgers.mat"),
        "ref_key": "usol", "ref_shape": (101, 256),
    },
    "allen_cahn": {
        "x_range": [-1, 1], "t_range": [0, 1],
        "ref_mat": os.path.join(REPO_ROOT, "data", "allen_cahn", "allen_cahn.mat"),
        "ref_key": "u", "ref_shape": (101, 101),
    },
}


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


def build_tensors(pde, dt, device):
    cfg = PDE_CONFIG[pde]
    res, b_left, b_right, b_upper, b_lower = get_data(
        cfg["x_range"], cfg["t_range"], GRID_TRAIN, GRID_TRAIN
    )
    res = make_time_sequence(res, num_step=NUM_STEP, step=dt)
    b_left = make_time_sequence(b_left, num_step=NUM_STEP, step=dt)
    b_upper = make_time_sequence(b_upper, num_step=NUM_STEP, step=dt)
    b_lower = make_time_sequence(b_lower, num_step=NUM_STEP, step=dt)

    def tt(a):
        return torch.tensor(a, dtype=torch.float32, requires_grad=True).to(device)

    res, b_left, b_upper, b_lower = tt(res), tt(b_left), tt(b_upper), tt(b_lower)
    x_res, t_res = res[:, :, 0:1], res[:, :, 1:2]
    x_left, t_left = b_left[:, :, 0:1], b_left[:, :, 1:2]
    x_upper, t_upper = b_upper[:, :, 0:1], b_upper[:, :, 1:2]
    x_lower, t_lower = b_lower[:, :, 0:1], b_lower[:, :, 1:2]
    return (x_res, t_res, x_left, t_left, x_upper, t_upper, x_lower, t_lower)


def build_test(pde, dt, device):
    cfg = PDE_CONFIG[pde]
    res_test, *_ = get_data(cfg["x_range"], cfg["t_range"], GRID_TEST, GRID_TEST)
    res_test = make_time_sequence(res_test, num_step=NUM_STEP, step=dt)
    return torch.tensor(res_test, dtype=torch.float32).to(device)


def compute_losses(model, tensors, pde, lam_res, lam_ic, lam_bc):
    (x_res, t_res, x_left, t_left, x_upper, t_upper, x_lower, t_lower) = tensors

    pred_res = model(x_res, t_res)
    pred_upper = model(x_upper, t_upper)
    pred_lower = model(x_lower, t_lower)
    pred_left = model(x_left, t_left)

    u_x = torch.autograd.grad(pred_res, x_res, torch.ones_like(pred_res),
                              retain_graph=True, create_graph=True)[0]
    u_t = torch.autograd.grad(pred_res, t_res, torch.ones_like(pred_res),
                              retain_graph=True, create_graph=True)[0]

    if pde == "convection":
        loss_res = torch.mean((u_t + 50.0 * u_x) ** 2)
        loss_bc = torch.mean((pred_upper - pred_lower) ** 2)
        loss_ic = torch.mean((pred_left[:, 0] - torch.sin(x_left[:, 0])) ** 2)

    elif pde == "burgers":
        u_xx = torch.autograd.grad(u_x, x_res, torch.ones_like(u_x),
                                   retain_graph=True, create_graph=True)[0]
        nu = 0.01 / np.pi
        loss_res = torch.mean((u_t + pred_res * u_x - nu * u_xx) ** 2)
        loss_bc = torch.mean(pred_upper ** 2) + torch.mean(pred_lower ** 2)
        loss_ic = torch.mean((pred_left[:, 0] - (-torch.sin(np.pi * x_left[:, 0]))) ** 2)

    elif pde == "allen_cahn":
        u_xx = torch.autograd.grad(u_x, x_res, torch.ones_like(u_x),
                                   retain_graph=True, create_graph=True)[0]
        eps = 0.01
        loss_res = torch.mean((u_t - eps * u_xx - 5 * pred_res + 5 * pred_res ** 3) ** 2)
        loss_bc = (torch.mean((pred_upper - (-1.0)) ** 2)
                   + torch.mean((pred_lower - (-1.0)) ** 2))
        ic_target = x_left[:, 0] ** 2 * torch.cos(np.pi * x_left[:, 0])
        loss_ic = torch.mean((pred_left[:, 0] - ic_target) ** 2)

    else:
        raise ValueError(f"Unknown PDE: {pde}")

    total = lam_res * loss_res + lam_bc * loss_bc + lam_ic * loss_ic
    return total, loss_res.item(), loss_bc.item(), loss_ic.item()


def load_ref(pde):
    cfg = PDE_CONFIG[pde]
    mat = scipy.io.loadmat(cfg["ref_mat"])
    key = cfg["ref_key"]
    if key not in mat:
        for k in ["u", "usol", "uu", "sol"]:
            if k in mat:
                key = k
                break
    u_ref = mat[key]
    shape = cfg["ref_shape"]
    # BUG FIX 2026-04-19: for square ref_shape (e.g. AC (101,101)), the old check
    # `u_ref.shape == (shape[1], shape[0])` always fires and unconditionally transposes.
    # Only transpose when the raw mat shape actually differs from expected (nt, nx).
    if u_ref.shape == shape:
        pass  # already (nt, nx) — no transpose needed
    elif u_ref.shape == (shape[1], shape[0]) and shape[0] != shape[1]:
        u_ref = u_ref.T
    # interpolate to GRID_TEST x GRID_TEST if needed
    if u_ref.shape != (GRID_TEST, GRID_TEST):
        nt, nx = u_ref.shape
        t_src = np.linspace(0, 1, nt)
        x_src = np.linspace(cfg["x_range"][0], cfg["x_range"][1], nx)
        interp = RegularGridInterpolator((t_src, x_src), u_ref, bounds_error=False,
                                          fill_value=None)
        tt, xx = np.meshgrid(np.linspace(0, 1, GRID_TEST),
                             np.linspace(cfg["x_range"][0], cfg["x_range"][1], GRID_TEST),
                             indexing="ij")
        u_ref = interp(np.stack([tt, xx], axis=-1))
    return u_ref


def evaluate(model, pde, dt, device, return_pred=False):
    model.eval()
    test_seq = build_test(pde, dt, device)
    with torch.no_grad():
        pred = model(test_seq[:, :, 0:1], test_seq[:, :, 1:2])
    pred = pred[:, 0, 0].cpu().numpy().reshape(GRID_TEST, GRID_TEST)
    u_ref = load_ref(pde)
    rL2 = np.sqrt(np.mean((pred - u_ref) ** 2)) / np.sqrt(np.mean(u_ref ** 2))
    rL1 = np.mean(np.abs(pred - u_ref)) / np.mean(np.abs(u_ref))
    model.train()
    if return_pred:
        return float(rL1), float(rL2), pred
    return float(rL1), float(rL2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pde", choices=["convection", "burgers", "allen_cahn"], required=True)
    p.add_argument("--adam-iters", type=int, default=0)
    p.add_argument("--adam-lr", type=float, default=1e-3)
    p.add_argument("--lbfgs-iters", type=int, default=1000)
    p.add_argument("--lam-res", type=float, default=1.0)
    p.add_argument("--lam-ic", type=float, default=1.0)
    p.add_argument("--lam-bc", type=float, default=1.0)
    p.add_argument("--dt", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-every", type=int, default=100,
                   help="Evaluate rL2 every N LBFGS outer iters")
    p.add_argument("--tag", type=str, default="diag")
    p.add_argument("--model-type", type=str, default="baseline",
                   choices=["baseline",
                            "het2_identity", "het2_identity_fixedbias",
                            "het2_relu", "het2_square", "het2_learnable",
                            "het2_tanh", "het2_idsq", "het2_idtanh"],
                   help="baseline = PINNsformer (2h packed nn.MHA). "
                        "het2_* = PINNsformerHetero 2 heads with given kernel, Q/K/V biases "
                        "zeroed to match nn.MHA init (fixes Insight #27 bug). "
                        "het2_idsq = heterogeneous 2h (one identity head + one square head). "
                        "het2_identity_fixedbias is a backward-compat alias for het2_identity.")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(args.seed)

    print(f"[{args.tag}] PDE={args.pde} device={device}")
    print(f"[{args.tag}] adam={args.adam_iters} lbfgs={args.lbfgs_iters} "
          f"lam=(res={args.lam_res},ic={args.lam_ic},bc={args.lam_bc}) "
          f"dt={args.dt} seed={args.seed}")

    het2_configs = {
        "het2_identity":          [("identity", "identity"), ("identity", "identity")],
        "het2_identity_fixedbias":[("identity", "identity"), ("identity", "identity")],
        "het2_relu":              [("relu",     "relu"),     ("relu",     "relu")],
        "het2_square":            [("square",   "square"),   ("square",   "square")],
        "het2_learnable":         [("learnable","learnable"),("learnable","learnable")],
        "het2_tanh":              [("tanh",     "tanh"),     ("tanh",     "tanh")],
        "het2_idsq":              [("identity", "identity"), ("square",   "square")],
        "het2_idtanh":            [("identity", "identity"), ("tanh",     "tanh")],
    }

    if args.model_type == "baseline":
        model = PINNsformer(d_out=1, d_model=D_MODEL, d_hidden=D_HIDDEN,
                            N=N_LAYERS, heads=2)
    elif args.model_type in het2_configs:
        model = PINNsformerHetero(
            d_out=1, d_model=D_MODEL, d_hidden=D_HIDDEN, N=N_LAYERS, heads=2,
            kernel_config=het2_configs[args.model_type],
        )
    else:
        raise ValueError(f"unknown model-type: {args.model_type}")
    model.apply(init_weights)

    if args.model_type in het2_configs:
        # Insight #27 fix: zero Q/K/V biases to match nn.MHA's default.
        # nn.MultiheadAttention's in_proj_bias is a bare Parameter (not nn.Linear),
        # so init_weights misses it and PyTorch defaults it to zero. Our hetero
        # uses nn.Linear for Q/K/V so they get bias=0.01 from init_weights.
        # Unmatched Q/K/V biases silently broke convection until fixed.
        from model.heterogeneous_attention import HeterogeneousMultiheadAttention
        zeroed = 0
        for m in model.modules():
            if isinstance(m, HeterogeneousMultiheadAttention):
                for proj_list in (m.q_projs, m.k_projs, m.v_projs):
                    for lin in proj_list:
                        if lin.bias is not None:
                            lin.bias.data.zero_()
                            zeroed += 1
        print(f"[{args.tag}] zeroed {zeroed} Q/K/V biases to match nn.MHA default")

    model = model.to(device)
    print(f"[{args.tag}] model={args.model_type}  params={get_n_params(model)}")

    tensors = build_tensors(args.pde, args.dt, device)

    history = {"adam_loss": [], "lbfgs_loss": [], "lbfgs_components": [],
               "rL2_trace": [], "rL1_trace": []}

    t0 = time.time()

    # ---------- Adam warmup ----------
    if args.adam_iters > 0:
        adam = Adam(model.parameters(), lr=args.adam_lr)
        print(f"[{args.tag}] Adam warmup: {args.adam_iters} iters @ lr={args.adam_lr}")
        for it in range(args.adam_iters):
            adam.zero_grad()
            total, lr_r, lr_b, lr_i = compute_losses(
                model, tensors, args.pde, args.lam_res, args.lam_ic, args.lam_bc
            )
            total.backward()
            adam.step()
            if it % 500 == 0 or it == args.adam_iters - 1:
                print(f"[{args.tag}] adam {it}/{args.adam_iters} "
                      f"total={total.item():.4e} res={lr_r:.4e} ic={lr_i:.4e} bc={lr_b:.4e}")
                history["adam_loss"].append([it, total.item(), lr_r, lr_i, lr_b])

        rL1, rL2 = evaluate(model, args.pde, args.dt, device)
        print(f"[{args.tag}] post-adam rL2={rL2:.6f} rL1={rL1:.6f}")
        history["rL2_trace"].append(["post-adam", rL2])

    # ---------- LBFGS ----------
    lbfgs = LBFGS(model.parameters(), line_search_fn="strong_wolfe", max_iter=20,
                  tolerance_change=1e-9, history_size=100)

    print(f"[{args.tag}] LBFGS: {args.lbfgs_iters} outer iters")
    for it in range(args.lbfgs_iters):
        def closure():
            lbfgs.zero_grad()
            total, *_ = compute_losses(model, tensors, args.pde,
                                        args.lam_res, args.lam_ic, args.lam_bc)
            total.backward()
            return total

        loss = lbfgs.step(closure)
        if it % 10 == 0 or it == args.lbfgs_iters - 1:
            # Re-run compute_losses in no-grad-for-params way; inputs still require grad
            # so autograd.grad inside still works. Do NOT wrap in torch.no_grad().
            total, lr_r, lr_b, lr_i = compute_losses(
                model, tensors, args.pde, args.lam_res, args.lam_ic, args.lam_bc
            )
            print(f"[{args.tag}] lbfgs {it}/{args.lbfgs_iters} "
                  f"total={total.item():.4e} res={lr_r:.4e} ic={lr_i:.4e} bc={lr_b:.4e}")
            history["lbfgs_loss"].append([it, total.item()])
            history["lbfgs_components"].append([it, lr_r, lr_i, lr_b])

        if (it + 1) % args.eval_every == 0 or it == args.lbfgs_iters - 1:
            rL1, rL2 = evaluate(model, args.pde, args.dt, device)
            print(f"[{args.tag}] eval @ lbfgs {it+1}: rL2={rL2:.6f} rL1={rL1:.6f}")
            history["rL2_trace"].append([it + 1, rL2])
            history["rL1_trace"].append([it + 1, rL1])

    elapsed = time.time() - t0

    # Final eval — also save prediction for later re-evaluation
    rL1, rL2, pred = evaluate(model, args.pde, args.dt, device, return_pred=True)
    print(f"[{args.tag}] DONE in {elapsed:.1f}s  FINAL rL2={rL2:.6f} rL1={rL1:.6f}")

    out = {
        "tag": args.tag, "pde": args.pde, "adam_iters": args.adam_iters,
        "lbfgs_iters": args.lbfgs_iters, "lam_res": args.lam_res,
        "lam_ic": args.lam_ic, "lam_bc": args.lam_bc, "dt": args.dt,
        "seed": args.seed, "elapsed_s": elapsed, "final_rL2": rL2, "final_rL1": rL1,
        "n_params": get_n_params(model), "history": history,
    }
    out_path = os.path.join(REPO_ROOT, "results", f"diag_{args.pde}_{args.tag}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    pred_path = os.path.join(REPO_ROOT, "results", f"diag_{args.pde}_{args.tag}_pred.npy")
    np.save(pred_path, pred)
    print(f"[{args.tag}] saved {out_path} and {pred_path}")


if __name__ == "__main__":
    main()
