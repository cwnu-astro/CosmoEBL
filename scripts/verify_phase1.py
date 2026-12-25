#!/usr/bin/env python3
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
expected = {}
for line in (ROOT / 'data' / 'raw.sha256').read_text(encoding='utf-8').splitlines():
    digest, name = line.split(maxsplit=1)
    expected[name.lstrip('* ')] = digest

errors = []
for name, digest in expected.items():
    path = ROOT / 'data' / 'raw' / name
    if not path.exists():
        errors.append(f'missing: {path}')
        continue
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != digest:
        errors.append(f'checksum mismatch: {name}: {actual} != {digest}')

sed = ROOT / 'examples' / 'FL16Y_J0159' / 'FL16Y J0159.5+1046_fit_data.csv'
if not sed.exists():
    errors.append(f'missing: {sed}')

if errors:
    print('Phase-1 verification FAILED')
    for error in errors:
        print(' -', error)
    raise SystemExit(1)

print('Phase-1 data verification OK')
print(f' raw catalogues: {len(expected)} / {len(expected)}')
print(f' FL16Y SED: {sed}')
print(' next: pip install -e ".[all]"')
print('       ./scripts/run_fl16y_quick.sh')
