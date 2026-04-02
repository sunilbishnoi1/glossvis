#!/bin/bash
# Annotate a PDF with GlossVis

if [ -z "$1" ]; then
    echo "Usage: ./scripts/annotate.sh <paper.pdf> [--api] [--api-key KEY]"
    exit 1
fi

python src/start.py annot --pdf "$1" "${@:2}"
