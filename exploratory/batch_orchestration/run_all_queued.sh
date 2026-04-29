#!/bin/bash
# Run all queued experiments sequentially on L4
# Launch this AFTER the Allen-Cahn batch finishes
set -e
cd /root/pinnsformer

echo "=== SPEED BENCHMARK ==="
python3 scripts/fast_train.py --ablation 2>&1 | tee results/speed_l4.log
echo "Speed benchmark done at $(date)"

echo "=== CAUSAL ALLEN-CAHN ==="
python3 scripts/allen_cahn_causal.py 2>&1 | tee results/causal_allen_cahn.log
echo "Causal Allen-Cahn done at $(date)"

echo "=== BATCH3: 2-HEAD BURGERS ==="
python3 scripts/batch3_2head.py --pde burgers 2>&1 | tee results/batch3_burgers.log
echo "Batch3 Burgers done at $(date)"

echo "=== BATCH3: 2-HEAD ALLEN-CAHN ==="
python3 scripts/batch3_2head.py --pde allen_cahn 2>&1 | tee results/batch3_allen_cahn.log
echo "Batch3 Allen-Cahn done at $(date)"

echo "=== ALL QUEUED EXPERIMENTS COMPLETE ==="
echo "Finished at $(date)"
