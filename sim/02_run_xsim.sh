#!/usr/bin/env bash
set -euo pipefail

TB="${1:-tb_cnn_smoke}"

# Run from repo root
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Basic checks
test -f "rtl/generated/13_model_params_pkg.sv" || {
  echo "Missing rtl/generated/13_model_params_pkg.sv"
  echo "Run: python python/p07_run_pipeline.py"
  exit 1
}

echo "Running xsim TB: ${TB}"
vivado -mode batch -nolog -nojournal -source sim/01_xsim_run.tcl -tclargs "${TB}"

if [[ "${TB}" == "tb_cnn_to_csv" ]]; then
  echo "CSV written (if TB ran): ${REPO_ROOT}/cnn_results.csv"
fi
