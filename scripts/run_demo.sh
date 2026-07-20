#!/usr/bin/env bash
# One-command demo: set up a venv, install, test, and reproduce the headline result.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "==> Creating virtual environment (.venv)"
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate

echo "==> Installing hwssm (CPU-only)"
python -m pip install --upgrade pip >/dev/null
pip install -e ".[dev]" >/dev/null

echo "==> Running test suite"
pytest -q

echo "==> Reproducing the noise-robustness benchmark (~90s on CPU)"
hwssm benchmark -c configs/longrange.yaml --outdir outputs

echo
echo "Done. See:"
echo "  outputs/results.json          (all numbers)"
echo "  outputs/noise_robustness.png  (the figure)"
