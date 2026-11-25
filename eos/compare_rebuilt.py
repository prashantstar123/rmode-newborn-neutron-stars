"""Compares rebuilt EOS tables with the tables of the paper (paper_tables/). For every array of a table: the same shape, then the
largest relative difference (absolute where the reference value is zero); strings and integers must be identical. The metadata
(meta_json) are not compared, since they hold build times, paths and file hashes.
usage: python3 compare_rebuilt.py   (after the builds of README.md; tables that are not built yet are skipped)"""
import pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; REF = HERE / 'paper_tables'
PAIRS = [('DD2_N_emu.npz', 'dd2_cold/tables_refined/DD2_N_emu.npz'), ('DD2_NY_emu.npz', 'dd2_cold/tables_refined/DD2_NY_emu.npz'),
         ('DD2_NYD_emu.npz', 'dd2_cold/tables_refined/DD2_NYD_emu.npz'), ('APR4_PP.npz', 'apr4/tables/APR4_PP.npz')] + \
        [(f'DD2_N_emu_{s}_he_dj.npz', f'dd2_hot/tables/DD2_N_emu_{s}_he_dj.npz') for s in ('S1', 'S2', 'S3')]
TOL = 1e-9
ok, n = True, 0
for ref, new in PAIRS:
    if not (HERE / new).exists():
        print(f'{new:42s} not built (skipped)'); continue
    a, b = np.load(REF / ref, allow_pickle=True), np.load(HERE / new, allow_pickle=True)
    ka, kb = sorted(k for k in a.files if k != 'meta_json'), sorted(k for k in b.files if k != 'meta_json')
    if ka != kb:
        print(f'{new:42s} different arrays: {sorted(set(ka) ^ set(kb))}'); ok = False; continue
    worst, where = 0.0, ''
    for k in ka:
        x, y = a[k], b[k]
        if x.shape != y.shape:
            worst, where = np.inf, k + ' (shape)'; break
        if x.dtype.kind in 'fc':
            d, s = np.abs(x - y), np.abs(x)
            m = float(np.max(np.where(s > 0, d / np.where(s > 0, s, 1.0), d))) if x.size else 0.0
        else:
            m = 0.0 if np.array_equal(x, y) else np.inf
        if m > worst:
            worst, where = m, k
    good = worst <= TOL; ok &= good; n += 1
    print(f'{new:42s} {len(ka):2d} arrays; largest relative difference {worst:.1e}' + (f' ({where})' if worst > 0 else '') + ('' if good else '  ABOVE 1e-9'))
print(f'{n} tables compared:', 'ALL AGREE' if ok else 'DIFFERENCES FOUND')
sys.exit(0 if ok else 1)
