#!/usr/bin/env bash
# Run the full test suite, then re-execute every notebook in place so that
# all outputs and figures are regenerated from the current code.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== Unit tests =="
python -m pytest

echo "== Executing notebooks =="
for nb in 0*/*.ipynb; do
    echo "-> $nb"
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=600 "$nb"
done
echo "All tests passed and all notebooks executed."
