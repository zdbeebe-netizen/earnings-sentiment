#!/usr/bin/env bash
# Reproduce the whole study: data -> scores -> analysis -> report.
set -euo pipefail
cd "$(dirname "$0")/src"
PY="${PYTHON:-../.venv/bin/python}"
"$PY" -W ignore fetch_data.py
"$PY" -W ignore score.py "$@"      # pass --dict-only to skip the LLM
"$PY" -W ignore analyze.py
"$PY" -W ignore build_report.py   # optional HTML version of the results
echo "Done. Open analysis.ipynb (or report/index.html)"
