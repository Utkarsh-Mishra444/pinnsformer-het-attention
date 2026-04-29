#!/usr/bin/env python3
"""Generate reference solutions for Burgers and Allen-Cahn equations.

Burgers: u_t + u*u_x = nu*u_xx, nu=0.01/pi
         x in [-1,1], t in [0,1], IC: u(x,0) = -sin(pi*x), BC: u(-1,t)=u(1,t)=0

Allen-Cahn: u_t = eps*u_xx + 5u - 5u^3, eps=0.01
            x in [-1,1], t in [0,1], IC: u(x,0) = x^2*cos(pi*x), BC: u(-1,t)=u(1,t)=-1

Uses Method of Lines + SciPy BDF solver.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.io import savemat
import os


def generate_burgers(nx=512, nt=201, nu=0.01/np.pi, save_path=None):
    """Generate Burgers equation reference solution via Method of Lines."""
    x = np.linspace(-1, 1, nx)
    t_span = (0.0, 1.0)
    t_eval = np.linspace(0, 1, nt)
    dx = x[1] - x[0]

    # Initial condition
    u0 = -np.sin(np.pi * x)

    def rhs(t, u):
        dudt = np.zeros_like(u)
        # Interior: central differences for u_xx, upwind for u*u_x
        u_xx = (np.roll(u, -1) - 2*u + np.roll(u, 1)) / dx**2
        # Conservative form: d/dx(u^2/2) using central differences
        u_x = (np.roll(u, -1) - np.roll(u, 1)) / (2*dx)
        dudt = nu * u_xx - u * u_x
        # Enforce BCs
        dudt[0] = 0.0
        dudt[-1] = 0.0
        return dudt

    print("Solving Burgers equation...")
    sol = solve_ivp(rhs, t_span, u0, method='BDF', t_eval=t_eval,
                    rtol=1e-8, atol=1e-8, max_step=1e-3)

    if not sol.success:
        raise RuntimeError(f"Burgers solver failed: {sol.message}")

    # sol.y shape: (nx, nt)
    u = sol.y  # (nx, nt)

    # Interpolate to standard 101x101 grid for evaluation
    from scipy.interpolate import RegularGridInterpolator
    x_eval = np.linspace(-1, 1, 101)
    t_eval_out = np.linspace(0, 1, 101)

    interp = RegularGridInterpolator((x, t_eval), u, method='cubic')
    xx, tt = np.meshgrid(x_eval, t_eval_out)
    points = np.stack([xx.ravel(), tt.ravel()], axis=-1)
    u_interp = interp(points).reshape(101, 101)

    result = {'u': u_interp, 'x': x_eval, 't': t_eval_out}

    if save_path:
        savemat(save_path, result)
        print(f"Burgers reference saved to {save_path} (shape: {u_interp.shape})")

    return result


def generate_allen_cahn(nx=512, nt=201, eps=0.01, save_path=None):
    """Generate Allen-Cahn equation reference solution via Method of Lines."""
    x = np.linspace(-1, 1, nx)
    t_span = (0.0, 1.0)
    t_eval = np.linspace(0, 1, nt)
    dx = x[1] - x[0]

    # Initial condition
    u0 = x**2 * np.cos(np.pi * x)

    def rhs(t, u):
        # u_xx via central differences
        u_xx = (np.roll(u, -1) - 2*u + np.roll(u, 1)) / dx**2
        dudt = eps * u_xx + 5*u - 5*u**3
        # Enforce Dirichlet BCs: u(-1,t) = -1, u(1,t) = -1
        dudt[0] = 0.0
        dudt[-1] = 0.0
        # Fix boundary values
        u[0] = -1.0
        u[-1] = -1.0
        return dudt

    # Fix IC at boundaries
    u0[0] = -1.0
    u0[-1] = -1.0

    print("Solving Allen-Cahn equation...")
    sol = solve_ivp(rhs, t_span, u0, method='BDF', t_eval=t_eval,
                    rtol=1e-10, atol=1e-10, max_step=5e-4)

    if not sol.success:
        raise RuntimeError(f"Allen-Cahn solver failed: {sol.message}")

    u = sol.y  # (nx, nt)

    # Interpolate to 101x101
    from scipy.interpolate import RegularGridInterpolator
    x_eval = np.linspace(-1, 1, 101)
    t_eval_out = np.linspace(0, 1, 101)

    interp = RegularGridInterpolator((x, t_eval), u, method='cubic')
    xx, tt = np.meshgrid(x_eval, t_eval_out)
    points = np.stack([xx.ravel(), tt.ravel()], axis=-1)
    u_interp = interp(points).reshape(101, 101)

    result = {'u': u_interp, 'x': x_eval, 't': t_eval_out}

    if save_path:
        savemat(save_path, result)
        print(f"Allen-Cahn reference saved to {save_path} (shape: {u_interp.shape})")

    return result


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(script_dir)

    burgers_path = os.path.join(base_dir, "data", "burgers", "burgers.mat")
    allen_cahn_path = os.path.join(base_dir, "data", "allen_cahn", "allen_cahn.mat")

    generate_burgers(save_path=burgers_path)
    generate_allen_cahn(save_path=allen_cahn_path)
    print("Done!")
