#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

OUT="${1:-results/FL16Y_J0159_quick}"

python - <<'PY'
import importlib.util
missing = [m for m in ('emcee','astropy','agnpy','pandas','matplotlib','openpyxl') if importlib.util.find_spec(m) is None]
if missing:
    raise SystemExit('Missing optional dependencies: ' + ', '.join(missing) + '\nInstall with: pip install -e ".[all]"')
PY

python -m cosmoebl.pipeline.cli legacy-fit \
  --profile quick \
  --processes 1 \
  --seed 42 \
  --out "$OUT"
