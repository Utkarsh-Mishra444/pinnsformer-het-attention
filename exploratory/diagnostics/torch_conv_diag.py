"""Minimal PyTorch paper-baseline diagnostic for convection.

Runs 20 LBFGS iters (strong_wolfe) locally on CPU using the paper's exact
PINNsformer and loss. If loss drops below 0.1 in 20 iters, PyTorch is doing
something our JAX port isn't. If it stalls at ~0.5, convergence needs many
more iters than expected.
"""
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from torch.optim import LBFGS

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from model.pinnsformer import PINNsformer
from util import get_data, make_time_sequence


def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        m.bias.data.fill_(0.01)


def main():
    torch.manual_seed(0)
    np.random.seed(0)

    device = 'cpu'

    res, b_left, _, b_upper, b_lower = get_data([0, 2 * np.pi], [0, 1], 51, 51)
    res = make_time_sequence(res, num_step=5, step=1e-4)
    b_left = make_time_sequence(b_left, num_step=5, step=1e-4)
    b_upper = make_time_sequence(b_upper, num_step=5, step=1e-4)
    b_lower = make_time_sequence(b_lower, num_step=5, step=1e-4)

    def tt(a):
        return torch.tensor(a, dtype=torch.float32, requires_grad=True).to(device)

    res = tt(res); b_left = tt(b_left); b_upper = tt(b_upper); b_lower = tt(b_lower)
    x_res, t_res = res[:, :, 0:1], res[:, :, 1:2]
    x_left, t_left = b_left[:, :, 0:1], b_left[:, :, 1:2]
    x_upper, t_upper = b_upper[:, :, 0:1], b_upper[:, :, 1:2]
    x_lower, t_lower = b_lower[:, :, 0:1], b_lower[:, :, 1:2]

    model = PINNsformer(d_out=1, d_hidden=512, d_model=32, N=1, heads=2).to(device)
    model.apply(init_weights)
    optim = LBFGS(model.parameters(), line_search_fn='strong_wolfe')

    def eval_components():
        with torch.no_grad():
            pu = model(x_upper, t_upper); pl_ = model(x_lower, t_lower)
            plft = model(x_left, t_left)
            bc = torch.mean((pu - pl_) ** 2).item()
            ic = torch.mean((plft[:, 0] - torch.sin(x_left[:, 0])) ** 2).item()
        pr = model(x_res, t_res)
        u_x = torch.autograd.grad(pr, x_res, grad_outputs=torch.ones_like(pr),
                                  retain_graph=True, create_graph=False)[0]
        u_t = torch.autograd.grad(pr, t_res, grad_outputs=torch.ones_like(pr),
                                  retain_graph=False, create_graph=False)[0]
        res_loss = torch.mean((u_t + 50 * u_x) ** 2).item()
        return res_loss, bc, ic

    res_i, bc_i, ic_i = eval_components()
    print(f'init    res={res_i:.4e}  bc={bc_i:.4e}  ic={ic_i:.4e}  total={res_i+bc_i+ic_i:.4e}',
          flush=True)

    t0 = time.time()
    for outer in range(20):
        def closure():
            optim.zero_grad()
            pr = model(x_res, t_res)
            pu = model(x_upper, t_upper)
            pl_ = model(x_lower, t_lower)
            plft = model(x_left, t_left)
            u_x = torch.autograd.grad(pr, x_res, torch.ones_like(pr),
                                      retain_graph=True, create_graph=True)[0]
            u_t = torch.autograd.grad(pr, t_res, torch.ones_like(pr),
                                      retain_graph=True, create_graph=True)[0]
            lr = torch.mean((u_t + 50 * u_x) ** 2)
            lb = torch.mean((pu - pl_) ** 2)
            li = torch.mean((plft[:, 0] - torch.sin(x_left[:, 0])) ** 2)
            loss = lr + lb + li
            loss.backward()
            return loss
        optim.step(closure)
        if (outer + 1) % 1 == 0 or outer == 0:
            r, b, i = eval_components()
            print(f'outer {outer+1:3d}/20  res={r:.4e}  bc={b:.4e}  ic={i:.4e}  '
                  f'total={r+b+i:.4e}  elapsed={time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
