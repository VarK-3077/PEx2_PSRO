#!/bin/bash
# Run all parallel Ex²PSRO tests
# Usage: bash run_tests.sh
#
# From inside the container, run:
#   cd /repo
#   bash open_spiel/python/algorithms/psro_v2/parallel/tests/run_tests.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../../../../.." && pwd)"

export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/build/python:$PYTHONPATH"

echo "=== Running Payoff/Matchup Tests ==="
python3 -m pytest "$SCRIPT_DIR/test_payoff.py" -v

echo ""
echo "=== Running BC Tests ==="
python3 -m pytest "$SCRIPT_DIR/test_bc.py" -v

echo ""
echo "=== Running SAC+KL Tests ==="
python3 -m pytest "$SCRIPT_DIR/test_sac_kl.py" -v

echo ""
echo "=== Running Welfare Buffer Tests ==="
python3 -m pytest "$SCRIPT_DIR/test_welfare_buffer.py" -v

echo ""
echo "=== All tests passed ==="
