# Exploratory work

Code under this directory is **not** part of the active code path. It is
preserved here for future-self reference and because some pieces (notably
the JAX port and the causal-training scaffolding) are likely to be useful in
follow-up work.

## `jax_port/`

A JAX/Flax reimplementation of the PINNsFormer + heterogeneous-attention
training loop. Two files:

* `jax_pinnsformer.py` — early port (model + training loop), no Adam pre-warmup.
* `jax_pinnsformer_baseline.py` — later port matched to the PyTorch baseline
  on convection (Adam warmup → `optax.lbfgs` with strong-Wolfe).

**Status:** functionally correct (matches the PyTorch numbers within seed
variance on convection), but ran approximately 3× slower than the PyTorch
version on the same NVIDIA L4 hardware. The bottleneck is `optax.lbfgs`'s
strong-Wolfe line-search bookkeeping, which is not meaningfully accelerated
by XLA. Abandoned for the main experiments. Worth revisiting if a faster
JAX-native L-BFGS becomes available.

## `triton/`

Hand-written Triton kernels for the heterogeneous-attention forward pass.

* `triton_kernels.py` — fused QKV-projection + nonlinearity + softmax kernel.
* `triton_train.py` — training driver wired to the Triton kernels.

**Status:** functional but no measurable speedup at our model size
($d_{\mathrm{model}} = 32$, sequence length $5$). Triton kernels overhead
dominates at this scale; useful only if the model is scaled up substantially.

## `speed_optimization/`

PyTorch-side attempts to reduce per-trial wall-clock cost.

* `compiled_experiment.py` — `torch.compile` on the forward pass and on
  the L-BFGS closure. Defeated by `autograd.grad(create_graph=True)` and
  the strong-Wolfe re-entry pattern.
* `speed_test.py`, `speed_test_quick.py`, `speed_lean.py` — micro-benchmarks
  comparing variants of the closure.
* `fast_train.py`, `func_train.py` — alternate training-loop structures,
  including a `torch.func.functional_call`-based version.

**Status:** none yielded a meaningful speedup. The L-BFGS strong-Wolfe
recipe inherits its cost from the line-search structure, not from anything
the Python frontend can compile away.

## `batch_orchestration/`

Tools used to run the multi-seed sweep on Colab L4 GPUs.

* `batch3_2head.py`, `batch4_tanh_twolayer.py` — parameterized batch
  drivers from earlier experiment-campaign rounds.
* `l4_allen_cahn_batch.py` — Allen–Cahn-specific batch runner.
* `run_all_queued.sh` — bash queue manager.
* `pull_l4_results.sh` — `sshpass`/`scp` pull script for fetching JSONs
  from a Colab L4 over a Cloudflare tunnel.
* `reeval_diag_json.py` — re-evaluates an existing prediction array
  against a (possibly updated) reference solution.

**Status:** Colab-tied, password-auth-tied utilities. Not portable. Kept
for posterity / as a reference if doing similar campaigns again.

## `diagnostics/`

Small one-off scripts written to debug specific observations.

* `torch_conv_diag.py` — convection-specific minimal repro used while
  hunting the silent bias-init bug between `nn.MultiheadAttention` and our
  custom module.
* `verify_local.py` — sanity-check harness for local CPU runs.
* `quick_pilot.py` — first few minutes of training, tiny model, used for
  fast configuration sanity-checks.

## `causal_training/`

* `ac_causal.py` — early scaffold for causal-residual training on
  Allen–Cahn (Wang et al., 2022). Superseded by the in-progress
  `scripts/allen_cahn_causal.py` in the active code path.

## `model_variants/`

* `heterogeneous_attention_fast.py`, `pinnsformer_hetero_fast.py` — earlier
  iterations of the heterogeneous attention with various micro-optimizations.
  The current `model/heterogeneous_attention.py` is the cleaner, fully
  tested version.
* `qres.py` — upstream PINNsFormer's quadratic-residual block. Not used
  in our experiments.
