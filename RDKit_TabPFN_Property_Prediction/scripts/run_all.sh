#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
QFLAG=()
[ "${1:-}" = "quick" ] && QFLAG=(--quick)
echo "[1/5] Freeze scaffold-grouped splits"
python src/make_splits.py
echo "[2/5] Repeated OOF, external test, multi-level conformal UQ, OOD and Y-scrambling"
python src/run_validation.py "${QFLAG[@]}"
echo "[3/5] Uncertainty-driven active feedback"
python src/run_feedback.py "${QFLAG[@]}"
echo "[4/5] Existing diagnostic figures"
python src/plotting.py
echo "[5/5] Expanded publication figures and tables"
python src/plotting_advanced.py
echo "Complete."
