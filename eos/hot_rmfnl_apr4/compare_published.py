#!/usr/bin/env python3
"""Compares every array of the rebuilt tables (tables/) with published_tables/ (Opus 5.5, 2026-12-03). The metadata (meta_json)
are compared without the build time, the run time, the sha256 of the output files and core_sha256 (the sha256 of the core table
file of an envelope table: that file contains its own build time, so its sha256 changes with every build).
usage: compare_published.py"""
import json, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
names = [f'{m}_emu_{s}{t}' for m in ('RMFNL', 'APR4') for s in ('S1', 'S2', 'S3') for t in ('', '_he_dj')]
worst, bad = 0.0, []
for n in names:
    a, b = np.load(HERE / 'tables' / f'{n}.npz', allow_pickle=True), np.load(HERE / 'published_tables' / f'{n}.npz', allow_pickle=True)
    if sorted(a.files) != sorted(b.files):
        bad.append(f'{n}: different arrays'); continue
    w = 0.0
    for k in a.files:
        if k == 'meta_json':
            strip = lambda d: {x: y for x, y in d.items() if x not in ('built_utc', 'seconds', 'sha256', 'core_sha256')}
            if strip(json.loads(str(a[k]))) != strip(json.loads(str(b[k]))):
                bad.append(f'{n}: metadata differ')
            continue
        x, y = a[k], b[k]
        if x.dtype.kind in 'fc':
            if x.shape != y.shape:
                bad.append(f'{n}:{k} shape'); continue
            d = np.abs(x - y) / np.maximum(np.abs(y), 1e-300)
            w = max(w, float(np.nanmax(d)) if d.size else 0.0)
            if not np.array_equal(np.isnan(x), np.isnan(y)):
                bad.append(f'{n}:{k} NaN pattern')
        elif not np.array_equal(x, y):
            bad.append(f'{n}:{k} differs')
    worst = max(worst, w)
    print(f'{n}: largest relative difference {w:.1e}')
print('RESULT:', 'IDENTICAL' if not bad and worst == 0.0 else ('SAME TO %.1e' % worst if not bad else 'DIFFER: ' + '; '.join(bad)))
sys.exit(1 if bad else 0)
