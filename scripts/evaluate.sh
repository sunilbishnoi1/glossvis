#!/bin/bash
# Run the GlossVis evaluation suite

echo "[info] Starting GlossVis Evaluation Pipeline..."
python eval/run_eval.py "$@"
