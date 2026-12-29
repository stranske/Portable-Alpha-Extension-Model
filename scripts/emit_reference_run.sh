#!/usr/bin/env bash
set -euo pipefail
python -m pa_core.interop.sleeve_facts \
  --config interop/reference_sleeve_study.yml \
  --index-facts tests/fixtures/upstream/inv-man-intake-real-documents-returns/facts.json \
  --seed 42 \
  --out "$1"