#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "==> Python pipeline (train -> int8 -> export -> pkg -> smoke)"
python python/p07_run_pipeline.py

echo "==> RTL smoke (end-to-end exact match vs exported goldens)"
bash sim/02_run_xsim.sh tb_cnn_smoke

echo "==> RTL CSV generation"
bash sim/02_run_xsim.sh tb_cnn_to_csv

echo "ALL DONE. Check cnn_results.csv in repo root."
