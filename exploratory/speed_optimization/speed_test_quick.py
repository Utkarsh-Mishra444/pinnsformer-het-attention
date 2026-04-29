#!/usr/bin/env python3
"""Quick speed comparison: original nn.MHA vs slow custom vs fast custom.
Uses smaller grid and fewer iterations for faster results on CPU.
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torch.nn as nn
from torch.optim import LBFGS
from util import get_data, make_time_sequence, get_n_params
from model.pinnsformer import PINNsformer
from model.pinnsformer_hetero import PINNsformerHetero
from model.pinnsformer_hetero_fast import PINNsformerHeteroFast

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
GRID = 21       # smaller grid for speed
ITERS = 3       # fewer iterations

def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0.01)

def bench(name, model, compile_model=False):
    torch.manual_seed(SEED)
    model.apply(init_weights)

    if compile_model and DEVICE == "cuda":
        model = torch.compile(model, mode="reduce-overhead")

    res, b_left, _, b_upper, b_lower = get_data([0, 2*np.pi], [0, 1], GRID, GRID)
    res = make_time_sequence(res, 5, 1e-4)
    b_left = make_time_sequence(b_left, 5, 1e-4)
    b_upper = make_time_sequence(b_upper, 5, 1e-4)
    b_lower = make_time_sequence(b_lower, 5, 1e-4)
    res = torch.tensor(res, dtype=torch.float32, requires_grad=True).to(DEVICE)
    b_left = torch.tensor(b_left, dtype=torch.float32, requires_grad=True).to(DEVICE)
    b_upper = torch.tensor(b_upper, dtype=torch.float32, requires_grad=True).to(DEVICE)
    b_lower = torch.tensor(b_lower, dtype=torch.float32, requires_grad=True).to(DEVICE)
    x_r, t_r = res[:,:,0:1], res[:,:,1:2]
    x_l, t_l = b_left[:,:,0:1], b_left[:,:,1:2]
    x_u, t_u = b_upper[:,:,0:1], b_upper[:,:,1:2]
    x_lo, t_lo = b_lower[:,:,0:1], b_lower[:,:,1:2]

    # Use max_iter=1 per step to cap line search and make timing predictable
    optim = LBFGS(model.parameters(), line_search_fn="strong_wolfe", max_iter=5)

    def closure():
        p_r = model(x_r, t_r)
        p_u = model(x_u, t_u)
        p_lo = model(x_lo, t_lo)
        p_l = model(x_l, t_l)
        u_x = torch.autograd.grad(p_r, x_r, torch.ones_like(p_r), True, True)[0]
        u_t = torch.autograd.grad(p_r, t_r, torch.ones_like(p_r), True, True)[0]
        loss = torch.mean((u_t + 50 * u_x)**2) + torch.mean((p_u - p_lo)**2) + torch.mean((p_l[:,0] - torch.sin(x_l[:,0]))**2)
        optim.zero_grad()
        loss.backward()
        return loss

    # Warmup (1 iter, not timed)
    optim.step(closure)
    if DEVICE == "cuda":
        torch.cuda.synchronize()

    # Timed iterations
    t0 = time.time()
    for i in range(ITERS):
        optim.step(closure)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        elapsed_so_far = time.time() - t0
        print(f"    iter {i+1}/{ITERS}: {elapsed_so_far:.1f}s elapsed", flush=True)
    elapsed = time.time() - t0

    per_iter = elapsed / ITERS
    print("  %-40s: %6.2fs total, %5.2fs/iter, params=%d" % (name, elapsed, per_iter, get_n_params(model)), flush=True)
    return per_iter

if __name__ == "__main__":
    np.random.seed(SEED)
    print("Device: %s, Grid: %dx%d, Iters: %d\n" % (DEVICE, GRID, GRID, ITERS), flush=True)

    results = {}

    # 1. Original nn.MHA (baseline)
    print("Running: nn.MHA 2-head (original)...", flush=True)
    m = PINNsformer(d_out=1, d_model=32, d_hidden=512, N=1, heads=2).to(DEVICE)
    results["nn_mha_2h"] = bench("nn.MHA 2-head (original)", m)

    # 2. Slow custom identity 2-head
    print("\nRunning: Custom SLOW identity 2-head...", flush=True)
    m = PINNsformerHetero(d_out=1, d_model=32, d_hidden=512, N=1, heads=2,
        kernel_config=[("identity","identity")]*2).to(DEVICE)
    results["slow_identity_2h"] = bench("Custom SLOW identity 2-head", m)

    # 3. Fast custom identity 2-head
    print("\nRunning: Custom FAST identity 2-head...", flush=True)
    m = PINNsformerHeteroFast(d_out=1, d_model=32, d_hidden=512, N=1, heads=2,
        kernel_config=[("identity","identity")]*2).to(DEVICE)
    results["fast_identity_2h"] = bench("Custom FAST identity 2-head", m)

    # 4. Fast + torch.compile identity 2-head (CPU: no compile)
    print("\nRunning: Custom FAST+compile identity 2-head...", flush=True)
    m = PINNsformerHeteroFast(d_out=1, d_model=32, d_hidden=512, N=1, heads=2,
        kernel_config=[("identity","identity")]*2).to(DEVICE)
    results["fast_compiled_2h"] = bench("Custom FAST+compile identity 2-head", m, compile_model=True)

    # 5. Fast square 2-head
    print("\nRunning: Custom FAST square 2-head...", flush=True)
    m = PINNsformerHeteroFast(d_out=1, d_model=32, d_hidden=512, N=1, heads=2,
        kernel_config=[("square","square")]*2).to(DEVICE)
    results["fast_square_2h"] = bench("Custom FAST square 2-head", m)

    # 6. Fast het-A 4-head
    print("\nRunning: Custom FAST het-A 4-head...", flush=True)
    m = PINNsformerHeteroFast(d_out=1, d_model=32, d_hidden=512, N=1, heads=4,
        kernel_config=[("identity","identity"),("relu","relu"),("square","square"),("learnable","learnable")]
    ).to(DEVICE)
    results["fast_hetA_4h"] = bench("Custom FAST het-A 4-head", m)

    print("\n" + "=" * 60)
    print("SPEEDUP vs nn.MHA baseline:")
    baseline = results["nn_mha_2h"]
    for name, t in results.items():
        ratio = t / baseline
        print("  %-35s: %.2fx %s" % (name, ratio, "(slower)" if ratio > 1 else "(faster)" if ratio < 1 else ""))

    print("\nSLOW vs FAST speedup:")
    slow = results["slow_identity_2h"]
    fast = results["fast_identity_2h"]
    print("  FAST is %.2fx %s than SLOW" % (
        slow/fast if fast < slow else fast/slow,
        "faster" if fast < slow else "slower"
    ))
