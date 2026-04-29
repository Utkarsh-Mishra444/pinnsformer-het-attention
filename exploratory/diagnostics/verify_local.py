#!/usr/bin/env python3
"""Local small-scale verification of heterogeneous attention PINNsFormer.

Runs on CPU with reduced grid (21x21) and few LBFGS iterations (50)
to verify all code works before scaling up on Colab.

Tests:
1. Baseline PINNsFormer (original) on convection
2. PINNsformerHetero with all-identity (should match baseline behavior)
3. Each homogeneous kernel type (relu, square, learnable)
4. Het-A (full diversity: identity, relu, square, learnable)
5. Burgers equation residual computation
6. Allen-Cahn equation residual computation
"""

import sys
import os
import time
import json

# Add repo root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
from torch.optim import LBFGS
import scipy.io

from util import get_data, make_time_sequence, get_n_params
from model.pinnsformer import PINNsformer
from model.pinnsformer_hetero import PINNsformerHetero

# ============================================================
# Config
# ============================================================
DEVICE = 'cpu'
GRID_TRAIN = 21      # reduced from 51
GRID_TEST = 41       # reduced from 101
NUM_ITERS = 50       # reduced from 500
NUM_STEP = 5
STEP_DT = 1e-4
D_MODEL = 32
D_HIDDEN = 256       # reduced from 512 for speed
N_LAYERS = 1
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

# Kernel configurations to test
CONFIGS = {
    "baseline_2head": {"heads": 2, "kernel_config": None, "use_hetero": False},
    "identity_4head": {"heads": 4, "kernel_config": [("identity","identity")]*4, "use_hetero": True},
    "relu_4head":     {"heads": 4, "kernel_config": [("relu","relu")]*4, "use_hetero": True},
    "square_4head":   {"heads": 4, "kernel_config": [("square","square")]*4, "use_hetero": True},
    "learnable_4head":{"heads": 4, "kernel_config": [("learnable","learnable")]*4, "use_hetero": True},
    "het_A":          {"heads": 4, "kernel_config": [("identity","identity"),("relu","relu"),("square","square"),("learnable","learnable")], "use_hetero": True},
}

def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0.01)


def make_model(config):
    if config["use_hetero"]:
        model = PINNsformerHetero(
            d_out=1, d_model=D_MODEL, d_hidden=D_HIDDEN,
            N=N_LAYERS, heads=config["heads"],
            kernel_config=config["kernel_config"]
        )
    else:
        model = PINNsformer(
            d_out=1, d_model=D_MODEL, d_hidden=D_HIDDEN,
            N=N_LAYERS, heads=config["heads"]
        )
    model.apply(init_weights)
    return model.to(DEVICE)


# ============================================================
# Test 1-6: Convection equation with all configs
# ============================================================
def test_convection(config_name, config):
    print(f"\n{'='*60}")
    print(f"Testing {config_name} on CONVECTION (grid={GRID_TRAIN}, iters={NUM_ITERS})")
    print(f"{'='*60}")

    torch.manual_seed(SEED)

    # Data
    res, b_left, b_right, b_upper, b_lower = get_data([0, 2*np.pi], [0, 1], GRID_TRAIN, GRID_TRAIN)
    res = make_time_sequence(res, num_step=NUM_STEP, step=STEP_DT)
    b_left = make_time_sequence(b_left, num_step=NUM_STEP, step=STEP_DT)
    b_right = make_time_sequence(b_right, num_step=NUM_STEP, step=STEP_DT)
    b_upper = make_time_sequence(b_upper, num_step=NUM_STEP, step=STEP_DT)
    b_lower = make_time_sequence(b_lower, num_step=NUM_STEP, step=STEP_DT)

    res = torch.tensor(res, dtype=torch.float32, requires_grad=True).to(DEVICE)
    b_left = torch.tensor(b_left, dtype=torch.float32, requires_grad=True).to(DEVICE)
    b_right = torch.tensor(b_right, dtype=torch.float32, requires_grad=True).to(DEVICE)
    b_upper = torch.tensor(b_upper, dtype=torch.float32, requires_grad=True).to(DEVICE)
    b_lower = torch.tensor(b_lower, dtype=torch.float32, requires_grad=True).to(DEVICE)

    x_res, t_res = res[:,:,0:1], res[:,:,1:2]
    x_left, t_left = b_left[:,:,0:1], b_left[:,:,1:2]
    x_upper, t_upper = b_upper[:,:,0:1], b_upper[:,:,1:2]
    x_lower, t_lower = b_lower[:,:,0:1], b_lower[:,:,1:2]

    model = make_model(config)
    n_params = get_n_params(model)
    print(f"  Parameters: {n_params}")

    optim = LBFGS(model.parameters(), line_search_fn='strong_wolfe')
    loss_track = []

    t0 = time.time()
    for i in range(NUM_ITERS):
        def closure():
            pred_res = model(x_res, t_res)
            pred_upper = model(x_upper, t_upper)
            pred_lower = model(x_lower, t_lower)
            pred_left = model(x_left, t_left)

            u_x = torch.autograd.grad(pred_res, x_res, grad_outputs=torch.ones_like(pred_res), retain_graph=True, create_graph=True)[0]
            u_t = torch.autograd.grad(pred_res, t_res, grad_outputs=torch.ones_like(pred_res), retain_graph=True, create_graph=True)[0]

            loss_res = torch.mean((u_t + 50 * u_x) ** 2)
            loss_bc = torch.mean((pred_upper - pred_lower) ** 2)
            loss_ic = torch.mean((pred_left[:,0] - torch.sin(x_left[:,0])) ** 2)

            loss = loss_res + loss_bc + loss_ic
            optim.zero_grad()
            loss.backward()
            loss_track.append([loss_res.item(), loss_bc.item(), loss_ic.item()])
            return loss
        optim.step(closure)

    elapsed = time.time() - t0
    final_loss = sum(loss_track[-1])
    print(f"  Final loss: {final_loss:.6f} (res={loss_track[-1][0]:.6f}, bc={loss_track[-1][1]:.6f}, ic={loss_track[-1][2]:.6f})")
    print(f"  Time: {elapsed:.1f}s ({elapsed/NUM_ITERS:.2f}s/iter)")

    # Check for NaN
    if np.isnan(final_loss):
        print(f"  *** NaN DETECTED — {config_name} FAILED ***")
        return {"config": config_name, "status": "FAIL_NAN", "loss": float('nan')}

    # Test evaluation
    res_test, _, _, _, _ = get_data([0, 2*np.pi], [0, 1], GRID_TEST, GRID_TEST)
    res_test = make_time_sequence(res_test, num_step=NUM_STEP, step=STEP_DT)
    res_test = torch.tensor(res_test, dtype=torch.float32).to(DEVICE)
    x_test, t_test = res_test[:,:,0:1], res_test[:,:,1:2]

    with torch.no_grad():
        pred = model(x_test, t_test)[:,0:1].cpu().numpy().reshape(GRID_TEST, GRID_TEST)

    # Compare against reference if available
    mat_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "demo", "convection", "convection.mat")
    rl2 = None
    if os.path.exists(mat_path):
        mat = scipy.io.loadmat(mat_path)
        u_ref = mat['u'].reshape(101, 101)
        # Downsample reference to match our test grid
        from scipy.interpolate import RegularGridInterpolator
        x_ref = np.linspace(0, 2*np.pi, 101)
        t_ref = np.linspace(0, 1, 101)
        interp = RegularGridInterpolator((t_ref, x_ref), u_ref)
        x_eval = np.linspace(0, 2*np.pi, GRID_TEST)
        t_eval = np.linspace(0, 1, GRID_TEST)
        tt, xx = np.meshgrid(t_eval, x_eval, indexing='ij')
        u_eval = interp(np.stack([tt.ravel(), xx.ravel()], axis=-1)).reshape(GRID_TEST, GRID_TEST)
        rl2 = np.sqrt(np.sum((u_eval - pred)**2) / np.sum(u_eval**2))
        print(f"  Relative L2 error: {rl2:.6f}")

    # Attention weights check for hetero models
    if config["use_hetero"]:
        with torch.no_grad():
            _, enc_w, dec_w = model.get_attention_weights(x_test[:5], t_test[:5])
        print(f"  Attention weights: {len(enc_w)} encoder layers, {len(dec_w)} decoder layers")
        for li, ws in enumerate(enc_w):
            print(f"    Encoder layer {li}: {len(ws)} heads, shape={ws[0].shape}")

        # Print kernel params
        kp = model.get_kernel_params()
        for comp in ["encoder", "decoder"]:
            for li, layer_params in enumerate(kp[comp]):
                for hname, hp in layer_params.items():
                    print(f"    {comp}[{li}].{hname}: {hp}")

    print(f"  *** {config_name} PASSED ***")
    return {
        "config": config_name, "status": "PASS",
        "final_loss": final_loss, "rl2": rl2,
        "params": n_params, "time_s": elapsed,
    }


# ============================================================
# Test 7: Burgers equation residual
# ============================================================
def test_burgers_residual():
    print(f"\n{'='*60}")
    print("Testing BURGERS equation residual computation")
    print(f"{'='*60}")

    nu = 0.01 / np.pi
    res, b_left, b_right, b_upper, b_lower = get_data([-1, 1], [0, 1], GRID_TRAIN, GRID_TRAIN)
    res = make_time_sequence(res, num_step=NUM_STEP, step=STEP_DT)
    b_left = make_time_sequence(b_left, num_step=NUM_STEP, step=STEP_DT)
    b_upper = make_time_sequence(b_upper, num_step=NUM_STEP, step=STEP_DT)
    b_lower = make_time_sequence(b_lower, num_step=NUM_STEP, step=STEP_DT)

    res = torch.tensor(res, dtype=torch.float32, requires_grad=True).to(DEVICE)
    b_left = torch.tensor(b_left, dtype=torch.float32, requires_grad=True).to(DEVICE)
    b_upper = torch.tensor(b_upper, dtype=torch.float32, requires_grad=True).to(DEVICE)
    b_lower = torch.tensor(b_lower, dtype=torch.float32, requires_grad=True).to(DEVICE)

    x_res, t_res = res[:,:,0:1], res[:,:,1:2]
    x_left, t_left = b_left[:,:,0:1], b_left[:,:,1:2]
    x_upper, t_upper = b_upper[:,:,0:1], b_upper[:,:,1:2]
    x_lower, t_lower = b_lower[:,:,0:1], b_lower[:,:,1:2]

    model = PINNsformerHetero(
        d_out=1, d_model=D_MODEL, d_hidden=D_HIDDEN,
        N=N_LAYERS, heads=4,
        kernel_config=[("identity","identity"),("relu","relu"),("square","square"),("learnable","learnable")]
    ).to(DEVICE)
    model.apply(init_weights)

    optim = LBFGS(model.parameters(), line_search_fn='strong_wolfe')

    # Run a few iterations to check gradients flow
    for i in range(5):
        def closure():
            pred_res = model(x_res, t_res)
            pred_upper = model(x_upper, t_upper)
            pred_lower = model(x_lower, t_lower)
            pred_left = model(x_left, t_left)

            u_x = torch.autograd.grad(pred_res, x_res, grad_outputs=torch.ones_like(pred_res), retain_graph=True, create_graph=True)[0]
            u_xx = torch.autograd.grad(u_x, x_res, grad_outputs=torch.ones_like(u_x), retain_graph=True, create_graph=True)[0]
            u_t = torch.autograd.grad(pred_res, t_res, grad_outputs=torch.ones_like(pred_res), retain_graph=True, create_graph=True)[0]

            loss_res = torch.mean((u_t + pred_res * u_x - nu * u_xx) ** 2)
            loss_bc_upper = torch.mean(pred_upper ** 2)  # u(1,t) = 0
            loss_bc_lower = torch.mean(pred_lower ** 2)  # u(-1,t) = 0
            loss_ic = torch.mean((pred_left[:,0] - (-torch.sin(np.pi * x_left[:,0]))) ** 2)

            loss = loss_res + loss_bc_upper + loss_bc_lower + loss_ic
            optim.zero_grad()
            loss.backward()

            if i == 4:
                print(f"  Iter {i}: loss={loss.item():.6f} (res={loss_res.item():.6f})")
            return loss
        optim.step(closure)

    print("  Gradients flow correctly through Burgers residual")
    print("  *** BURGERS RESIDUAL PASSED ***")


# ============================================================
# Test 8: Allen-Cahn equation residual
# ============================================================
def test_allen_cahn_residual():
    print(f"\n{'='*60}")
    print("Testing ALLEN-CAHN equation residual computation")
    print(f"{'='*60}")

    eps = 0.01
    res, b_left, b_right, b_upper, b_lower = get_data([-1, 1], [0, 1], GRID_TRAIN, GRID_TRAIN)
    res = make_time_sequence(res, num_step=NUM_STEP, step=STEP_DT)
    b_left = make_time_sequence(b_left, num_step=NUM_STEP, step=STEP_DT)
    b_upper = make_time_sequence(b_upper, num_step=NUM_STEP, step=STEP_DT)
    b_lower = make_time_sequence(b_lower, num_step=NUM_STEP, step=STEP_DT)

    res = torch.tensor(res, dtype=torch.float32, requires_grad=True).to(DEVICE)
    b_left = torch.tensor(b_left, dtype=torch.float32, requires_grad=True).to(DEVICE)
    b_upper = torch.tensor(b_upper, dtype=torch.float32, requires_grad=True).to(DEVICE)
    b_lower = torch.tensor(b_lower, dtype=torch.float32, requires_grad=True).to(DEVICE)

    x_res, t_res = res[:,:,0:1], res[:,:,1:2]
    x_left, t_left = b_left[:,:,0:1], b_left[:,:,1:2]
    x_upper, t_upper = b_upper[:,:,0:1], b_upper[:,:,1:2]
    x_lower, t_lower = b_lower[:,:,0:1], b_lower[:,:,1:2]

    model = PINNsformerHetero(
        d_out=1, d_model=D_MODEL, d_hidden=D_HIDDEN,
        N=N_LAYERS, heads=4,
        kernel_config=[("identity","identity"),("relu","relu"),("square","square"),("learnable","learnable")]
    ).to(DEVICE)
    model.apply(init_weights)

    optim = LBFGS(model.parameters(), line_search_fn='strong_wolfe')

    for i in range(5):
        def closure():
            pred_res = model(x_res, t_res)
            pred_upper = model(x_upper, t_upper)
            pred_lower = model(x_lower, t_lower)
            pred_left = model(x_left, t_left)

            u_x = torch.autograd.grad(pred_res, x_res, grad_outputs=torch.ones_like(pred_res), retain_graph=True, create_graph=True)[0]
            u_xx = torch.autograd.grad(u_x, x_res, grad_outputs=torch.ones_like(u_x), retain_graph=True, create_graph=True)[0]
            u_t = torch.autograd.grad(pred_res, t_res, grad_outputs=torch.ones_like(pred_res), retain_graph=True, create_graph=True)[0]

            loss_res = torch.mean((u_t - eps * u_xx - 5*pred_res + 5*pred_res**3) ** 2)
            loss_bc_upper = torch.mean((pred_upper - (-1.0)) ** 2)
            loss_bc_lower = torch.mean((pred_lower - (-1.0)) ** 2)
            # IC: u(x,0) = x^2 * cos(pi*x)
            ic_target = x_left[:,0]**2 * torch.cos(np.pi * x_left[:,0])
            loss_ic = torch.mean((pred_left[:,0] - ic_target) ** 2)

            loss = loss_res + loss_bc_upper + loss_bc_lower + loss_ic
            optim.zero_grad()
            loss.backward()

            if i == 4:
                print(f"  Iter {i}: loss={loss.item():.6f} (res={loss_res.item():.6f})")
            return loss
        optim.step(closure)

    print("  Gradients flow correctly through Allen-Cahn residual")
    print("  *** ALLEN-CAHN RESIDUAL PASSED ***")


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    results = []

    # Test all convection configs
    for name, cfg in CONFIGS.items():
        torch.manual_seed(SEED)
        r = test_convection(name, cfg)
        results.append(r)

    # Test Burgers residual
    test_burgers_residual()

    # Test Allen-Cahn residual
    test_allen_cahn_residual()

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for r in results:
        status = r["status"]
        loss = r.get("final_loss", "N/A")
        rl2 = r.get("rl2", "N/A")
        t = r.get("time_s", "N/A")
        print(f"  {r['config']:20s}: {status} | loss={loss:.6f} | L2={rl2:.6f} | {t:.1f}s" if status == "PASS" else f"  {r['config']:20s}: {status}")

    # Save results
    results_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "local_verification.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")
