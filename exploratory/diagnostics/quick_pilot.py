#!/usr/bin/env python3
"""Quick pilot: baseline vs het_A on convection, 21x21, 200 LBFGS iters."""

import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
from torch.optim import LBFGS
import scipy.io

from util import get_data, make_time_sequence, get_n_params
from model.pinnsformer import PINNsformer
from model.pinnsformer_hetero import PINNsformerHetero

DEVICE = 'cpu'
SEED = 42
GRID = 21
GRID_TEST = 41
ITERS = 200

def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0.01)

def run(name, model):
    torch.manual_seed(SEED)
    model.apply(init_weights)
    print(f"\n[{name}] params={get_n_params(model)}")

    res, b_left, b_right, b_upper, b_lower = get_data([0,2*np.pi],[0,1],GRID,GRID)
    res = make_time_sequence(res, 5, 1e-4)
    b_left = make_time_sequence(b_left, 5, 1e-4)
    b_upper = make_time_sequence(b_upper, 5, 1e-4)
    b_lower = make_time_sequence(b_lower, 5, 1e-4)

    res = torch.tensor(res, dtype=torch.float32, requires_grad=True).to(DEVICE)
    b_left = torch.tensor(b_left, dtype=torch.float32, requires_grad=True).to(DEVICE)
    b_upper = torch.tensor(b_upper, dtype=torch.float32, requires_grad=True).to(DEVICE)
    b_lower = torch.tensor(b_lower, dtype=torch.float32, requires_grad=True).to(DEVICE)

    x_res, t_res = res[:,:,0:1], res[:,:,1:2]
    x_left, t_left = b_left[:,:,0:1], b_left[:,:,1:2]
    x_upper, t_upper = b_upper[:,:,0:1], b_upper[:,:,1:2]
    x_lower, t_lower = b_lower[:,:,0:1], b_lower[:,:,1:2]

    optim = LBFGS(model.parameters(), line_search_fn='strong_wolfe')
    losses = []

    t0 = time.time()
    for i in range(ITERS):
        def closure():
            pred_res = model(x_res, t_res)
            pred_upper = model(x_upper, t_upper)
            pred_lower = model(x_lower, t_lower)
            pred_left = model(x_left, t_left)

            u_x = torch.autograd.grad(pred_res, x_res, torch.ones_like(pred_res), retain_graph=True, create_graph=True)[0]
            u_t = torch.autograd.grad(pred_res, t_res, torch.ones_like(pred_res), retain_graph=True, create_graph=True)[0]

            loss_res = torch.mean((u_t + 50 * u_x) ** 2)
            loss_bc = torch.mean((pred_upper - pred_lower) ** 2)
            loss_ic = torch.mean((pred_left[:,0] - torch.sin(x_left[:,0])) ** 2)
            loss = loss_res + loss_bc + loss_ic
            optim.zero_grad()
            loss.backward()
            return loss

        l = optim.step(closure)
        losses.append(l.item())
        if (i+1) % 50 == 0:
            elapsed = time.time() - t0
            print(f"  iter {i+1}/{ITERS}: loss={l.item():.6f} ({elapsed:.0f}s)")

    elapsed = time.time() - t0

    # Eval
    mat_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "demo","convection","convection.mat")
    mat = scipy.io.loadmat(mat_path)
    u_ref = mat['u'].reshape(101,101)

    res_test, _, _, _, _ = get_data([0,2*np.pi],[0,1], GRID_TEST, GRID_TEST)
    res_test = make_time_sequence(res_test, 5, 1e-4)
    res_test = torch.tensor(res_test, dtype=torch.float32).to(DEVICE)

    with torch.no_grad():
        pred = model(res_test[:,:,0:1], res_test[:,:,1:2])[:,0:1].cpu().numpy().reshape(GRID_TEST,GRID_TEST)

    from scipy.interpolate import RegularGridInterpolator
    interp = RegularGridInterpolator((np.linspace(0,1,101), np.linspace(0,2*np.pi,101)), u_ref)
    tt, xx = np.meshgrid(np.linspace(0,1,GRID_TEST), np.linspace(0,2*np.pi,GRID_TEST), indexing='ij')
    u_eval = interp(np.stack([tt.ravel(), xx.ravel()], -1)).reshape(GRID_TEST,GRID_TEST)

    rl2 = np.sqrt(np.sum((u_eval-pred)**2)/np.sum(u_eval**2))
    print(f"  DONE: L2={rl2:.4f}, final_loss={losses[-1]:.6f}, time={elapsed:.0f}s")
    return losses, rl2

if __name__ == "__main__":
    np.random.seed(SEED)

    m1 = PINNsformer(d_out=1, d_model=32, d_hidden=256, N=1, heads=2).to(DEVICE)
    l1, e1 = run("BASELINE (2-head)", m1)

    m2 = PINNsformerHetero(d_out=1, d_model=32, d_hidden=256, N=1, heads=4,
        kernel_config=[("identity","identity"),("relu","relu"),("square","square"),("learnable","learnable")]
    ).to(DEVICE)
    l2, e2 = run("HET-A (id+relu+sq+learn)", m2)

    print(f"\n{'='*50}")
    print(f"BASELINE  : L2={e1:.4f}")
    print(f"HET-A     : L2={e2:.4f}")
    print(f"Difference: {((e1-e2)/e1)*100:+.1f}%")
    print(f"{'='*50}")
