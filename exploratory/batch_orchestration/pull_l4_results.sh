#!/bin/bash
# Pull L4 experiment results from Colab
# Usage: bash scripts/pull_l4_results.sh

SSH_HOST="networks-cargo-carries-schools.trycloudflare.com"
SSH_PASS="pinnsformer"
LOCAL_RESULTS="/Users/utkarshmishra/SciMLProposal/pinnsformer/results"

echo "=== Checking status ==="
sshpass -p "$SSH_PASS" ssh -o StrictHostKeyChecking=no "$SSH_HOST" 'bash /root/check_status.sh'

echo ""
echo "=== Pulling results ==="
sshpass -p "$SSH_PASS" scp -o StrictHostKeyChecking=no "$SSH_HOST:/root/pinnsformer/results/l4_allen_cahn_results.json" "$LOCAL_RESULTS/" 2>/dev/null && echo "Got l4_allen_cahn_results.json" || echo "No results file yet"
sshpass -p "$SSH_PASS" scp -o StrictHostKeyChecking=no "$SSH_HOST:/root/l4_experiment.log" "$LOCAL_RESULTS/l4_experiment.log" 2>/dev/null && echo "Got experiment log" || echo "No log yet"

echo ""
echo "=== Done ==="
