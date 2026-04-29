"""Re-evaluate rL2/rL1 for a diag_*.json given the corrected reference loading.

Phase 1/2 AC results (run before 2026-04-19 bug fix) used a load_ref that silently
transposed the Allen-Cahn reference (square 101x101). This tool can't re-evaluate
without a model checkpoint, but it CAN sanity-check: load the reference the old way
(buggy-transpose) AND the new way (correct), and report the RMS difference —
quantifying how wrong the buggy metric was vs the correct metric.

It also takes an optional prediction npy if a checkpoint / prediction dump is passed,
and reports both rL2 values.

Usage:
    python scripts/reeval_diag_json.py --pde allen_cahn
    python scripts/reeval_diag_json.py --pde allen_cahn --pred path/to/pred.npy
"""
import argparse
import os
import numpy as np
import scipy.io

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, os.pardir))

PDE_CONFIG = {
    "convection": {"x_range": [0, 2 * np.pi], "t_range": [0, 1],
                   "ref_mat": os.path.join(REPO_ROOT, "demo", "convection", "convection.mat"),
                   "ref_key": "u", "ref_shape": (101, 101)},
    "burgers": {"x_range": [-1, 1], "t_range": [0, 1],
                "ref_mat": os.path.join(REPO_ROOT, "demo", "burgers", "burgers.mat"),
                "ref_key": "usol", "ref_shape": (101, 256)},
    "allen_cahn": {"x_range": [-1, 1], "t_range": [0, 1],
                   "ref_mat": os.path.join(REPO_ROOT, "demo", "allen_cahn", "allen_cahn.mat"),
                   "ref_key": "u", "ref_shape": (101, 101)},
}


def load_ref_buggy(pde):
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
    if u_ref.shape == (shape[1], shape[0]):
        u_ref = u_ref.T
    return u_ref


def load_ref_fixed(pde):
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
    if u_ref.shape == shape:
        pass
    elif u_ref.shape == (shape[1], shape[0]) and shape[0] != shape[1]:
        u_ref = u_ref.T
    return u_ref


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pde", choices=list(PDE_CONFIG.keys()), required=True)
    p.add_argument("--pred", type=str, default=None,
                   help="Optional path to prediction npy of shape (101,101) to eval both ways")
    args = p.parse_args()

    buggy = load_ref_buggy(args.pde)
    fixed = load_ref_fixed(args.pde)

    print(f"PDE: {args.pde}")
    print(f"  buggy ref shape={buggy.shape}  mean={buggy.mean():.4f}  std={buggy.std():.4f}")
    print(f"  fixed ref shape={fixed.shape}  mean={fixed.mean():.4f}  std={fixed.std():.4f}")

    if buggy.shape == fixed.shape:
        diff = np.sqrt(np.mean((buggy - fixed) ** 2))
        relnorm = diff / np.sqrt(np.mean(fixed ** 2))
        print(f"  RMS(buggy - fixed) = {diff:.6f}   relative = {relnorm:.6f}")
        if relnorm < 1e-9:
            print(f"  -> buggy and fixed references are IDENTICAL for this PDE")
        else:
            print(f"  -> buggy ref is DIFFERENT from fixed (transpose bug affected this PDE)")
            # If transposed, u_ref_fixed.T == u_ref_buggy?
            if buggy.shape == fixed.T.shape:
                transpose_match = np.sqrt(np.mean((buggy - fixed.T) ** 2))
                print(f"  RMS(buggy - fixed.T) = {transpose_match:.6e}  <- if ~0, buggy == fixed.T (confirming transpose)")

    if args.pred is not None:
        pred = np.load(args.pred)
        print(f"  pred shape: {pred.shape}")
        for name, ref in [("buggy", buggy), ("fixed", fixed)]:
            if pred.shape == ref.shape:
                rL2 = np.sqrt(np.mean((pred - ref) ** 2)) / np.sqrt(np.mean(ref ** 2))
                rL1 = np.mean(np.abs(pred - ref)) / np.mean(np.abs(ref))
                print(f"  vs {name} ref: rL2={rL2:.6f}  rL1={rL1:.6f}")


if __name__ == "__main__":
    main()
