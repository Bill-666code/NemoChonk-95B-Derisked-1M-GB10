#!/usr/bin/env bash
# Adapt only the model name and the streamed reasoning field in the pinned benchmark.
set -euo pipefail
cd "$(dirname "$0")"
export NANO_URL="http://127.0.0.1:${PORT:-8888}"
sed -e 's/"model": "nemochonk"/"model": "NemoChonk-SojuFX-Derisked-1M"/' \
    -e 's/or delta.get("reasoning"):/or delta.get("reasoning") or delta.get("reasoning_content"):/' \
    work/recipe/eval/checks.py > work/checks-local.py
.venv/bin/python -u work/checks-local.py bench
