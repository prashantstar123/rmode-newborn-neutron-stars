#!/usr/bin/env python3
"""Row-by-row comparison of the Julia tables (output/, neutral text format) with the Python reference tables (.npz,
read-only). For every column of every reference .npz: equal row counts, then the maximum relative difference
|julia - ref| / |ref| and the maximum absolute difference; columns whose reference values are zero somewhere or change
sign are judged by the absolute difference (their relative difference is also given over the non-zero rows).
Integer scalars and string arrays must be identical. Also compared: the envelope rows of results/DD2_N_emu_S*_he.json
(before the junction factors) and the HS(DD2) check of results/compare_hsdd2_h5.json.
usage: python3 compare_tables.py   (writes compare/comparison_results.json and prints a summary)"""
import json
import pathlib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'output'
R = ROOT.parent                                       # eos/
HOT = R / 'dd2_hot'
COLD = R / 'dd2_cold'
TARGET = 1e-8

PAIRS = [(COLD / 'tables' / 'DD2_N_emu.npz', 'DD2_N_emu_cold'),
         (COLD / 'tables_refined' / 'DD2_N_emu.npz', 'DD2_N_emu_cold_refined')]
for s in ('S1', 'S2', 'S3'):
    for suf in ('', '_dj', '_he', '_he_dj'):
        PAIRS.append((HOT / 'tables' / f'DD2_N_emu_{s}{suf}.npz', f'DD2_N_emu_{s}{suf}'))


def load_julia(name):
    hdr = json.loads((OUT / f'{name}.json').read_text())
    cols = {}
    for g, spec in hdr['files'].items():
        a = np.loadtxt(OUT / spec['file'], comments='#', ndmin=2)
        for j, c in enumerate(spec['columns']):
            cols[c] = a[:, j]
    return hdr, cols


def col_stats(ref, jul, nb=None):
    ref = np.asarray(ref, float)
    jul = np.asarray(jul, float)
    d = dict(rows_ref=int(ref.size), rows_julia=int(jul.size))
    if ref.size != jul.size:
        d['status'] = 'ROW_COUNT_DIFFERS'
        return d
    if ref.size == 0:
        d.update(status='EMPTY_BOTH')
        return d
    diff = np.abs(jul - ref)
    nz = ref != 0
    crosses = bool(np.any(ref > 0) and np.any(ref < 0))
    has_zero = bool(np.any(~nz))
    d['max_abs'] = float(diff.max())
    i = int(np.argmax(diff))
    d['max_abs_row'] = i
    d['max_abs_at'] = dict(ref=float(ref[i]), julia=float(jul[i]), nB=None if nb is None else float(nb[i]))
    if np.any(nz):
        rel = diff[nz] / np.abs(ref[nz])
        k = int(np.argmax(rel))
        idx = np.flatnonzero(nz)[k]
        d['max_rel'] = float(rel[k])
        d['max_rel_row'] = int(idx)
        d['max_rel_at'] = dict(ref=float(ref[idx]), julia=float(jul[idx]), nB=None if nb is None else float(nb[idx]))
    else:
        d['max_rel'] = None
    big = np.abs(ref) >= 1e-9 * np.abs(ref).max()          # rows not tiny compared with the column's scale
    if np.any(big & nz):
        relb = diff[big & nz] / np.abs(ref[big & nz])
        d['max_rel_nontiny'] = float(relb.max())
    d['zero_in_ref'] = has_zero
    d['crosses_zero'] = crosses
    d['judged_by'] = 'absolute' if (has_zero or crosses) else 'relative'
    d['exactly_equal_rows'] = int(np.sum(diff == 0))
    return d


def compare_pair(ref_path, name):
    z = np.load(ref_path, allow_pickle=False)
    hdr, cols = load_julia(name)
    res = dict(reference=str(ref_path.relative_to(R)), julia=name, columns={}, scalars={}, strings={})
    for k in z.files:
        if k == 'meta_json':
            continue
        a = z[k]
        if a.dtype.kind in 'US':
            jv = hdr.get(k)
            res['strings'][k] = dict(ref=[str(x) for x in a], julia=jv, identical=[str(x) for x in a] == list(jv or []))
        elif a.ndim == 0 and a.dtype.kind in 'iu':
            jv = hdr.get(k)
            res['scalars'][k] = dict(ref=int(a), julia=jv, identical=int(a) == jv)
        elif k.startswith('join_'):
            res['columns'][k] = col_stats(a, np.asarray(hdr.get(k, []), float))
        else:
            if k not in cols:
                res['columns'][k] = dict(status='MISSING_IN_JULIA')
                continue
            nb = None
            if k in ('nb_fm3', 'eps_mev', 'p_mev'):
                nb = z['nb_fm3']
            elif k.startswith('core_') or k.startswith('Y_'):
                nb = z['core_nb_fm3']
            res['columns'][k] = col_stats(a, cols[k], nb)
    worst_rel = [(k, v['max_rel']) for k, v in res['columns'].items()
                 if v.get('judged_by') == 'relative' and v.get('max_rel') is not None]
    res['max_rel_over_relative_columns'] = max((v for _, v in worst_rel), default=None)
    res['columns_above_target'] = sorted(
        k for k, v in res['columns'].items()
        if v.get('status') not in (None, 'EMPTY_BOTH') or (v.get('judged_by') == 'relative' and v['max_rel'] > TARGET)
        or (v.get('judged_by') == 'absolute' and v['max_abs'] > TARGET))
    res['integers_identical'] = all(v['identical'] for v in res['scalars'].values())
    res['strings_identical'] = all(v['identical'] for v in res['strings'].values())
    return res


def compare_envelope_rows(snap):
    p = HOT / 'results' / f'DD2_N_emu_{snap}_he.json'
    ref = json.loads(p.read_text())['envelope']
    hdr, cols = load_julia(f'DD2_N_emu_{snap}_he')
    out = dict(reference=str(p.relative_to(R)), rows_ref=len(ref), rows_julia=int(cols['envd_nb_fm3'].size))
    rn = np.array([r['nB'] for r in ref])
    jn = cols['envd_nb_fm3']
    out['same_nodes'] = bool(rn.size == jn.size and np.array_equal(rn, jn))
    if rn.size == jn.size:
        out['max_rel_nB'] = float(np.max(np.abs(jn / rn - 1)))
        for key, jk in (('T', 'envd_T_mev'), ('Yq', 'envd_Yq'), ('Ye', 'envd_Ye'), ('Ymu', 'envd_Ymu'), ('Ynu', 'envd_Ynu'),
                        ('P', 'envd_P_unscaled_mev'), ('eps', 'envd_eps_unscaled_mev'), ('Xh', 'envd_Xh'), ('Xa', 'envd_Xa')):
            out[key] = col_stats(np.array([r[key] for r in ref]), cols[jk], rn)
        out['ref_max_root_resid'] = max(r['resid'] for r in ref)
        out['julia_max_root_resid'] = float(cols['envd_resid'].max())
    return out


def compare_hsdd2():
    p = HOT / 'results' / 'compare_hsdd2_h5.json'
    ref = json.loads(p.read_text())
    jul = json.loads((OUT / 'hsdd2_check.json').read_text())
    out = dict(reference=str(p.relative_to(R)))
    for conv in ('m_u', 'm_n'):
        rr = [r for r in ref['rows'] if r['conv'] == conv]
        jr = [r for r in jul['rows'] if r['conv'] == conv]
        o = dict(points_ref=len(rr), points_julia=len(jr))
        if len(rr) == len(jr):
            o['same_points'] = all(a['T'] == b['T'] and a['Ye'] == b['Ye'] and a['nB'] == b['nB'] for a, b in zip(rr, jr))
            o['julia_vs_hsdd2'] = dict(max_abs_dP=max(abs(r['dP']) for r in jr), max_abs_ds=max(abs(r['ds']) for r in jr),
                                       e_offset_mean=float(np.mean([r['e_offset'] for r in jr])),
                                       e_offset_spread=float(np.ptp([r['e_offset'] for r in jr])),
                                       max_abs_dmu_e=max(abs(r['mu_e_ours'] - r['mu_e_hs']) for r in jr))
            o['python_vs_hsdd2'] = ref['conventions'][conv]
            for key in ('P_ours', 's_ours', 'mu_e_ours', 'e_offset', 'P_hs', 's_hs', 'mu_e_hs'):
                o[f'julia_vs_python_{key}'] = col_stats([r[key] for r in rr], [r[key] for r in jr])
        out[conv] = o
    return out


def main():
    results = dict(target_rel=TARGET, tables={})
    for ref_path, name in PAIRS:
        if not (OUT / f'{name}.json').exists():
            results['tables'][name] = dict(status='JULIA_TABLE_NOT_BUILT')
            continue
        results['tables'][name] = compare_pair(ref_path, name)
    results['envelope_rows'] = {s: compare_envelope_rows(s) for s in ('S1', 'S2', 'S3')
                                if (OUT / f'DD2_N_emu_{s}_he.json').exists()}
    if (OUT / 'hsdd2_check.json').exists():
        results['hsdd2'] = compare_hsdd2()
    (HERE / 'comparison_results.json').write_text(json.dumps(results, indent=1))
    for name, r in results['tables'].items():
        if 'columns' not in r:
            print(name, r)
            continue
        mrr = r['max_rel_over_relative_columns']
        print(f"== {name}: max rel (relative columns) {'None' if mrr is None else format(mrr, '.3e')}; integers identical "
              f"{r['integers_identical']}; strings identical {r['strings_identical']}; above {TARGET:g}: {r['columns_above_target']}")
        for k, v in r['columns'].items():
            if 'max_abs' not in v:
                print(f'   {k:18s} {v}')
                continue
            mr = v['max_rel']
            print(f"   {k:18s} rows {v['rows_ref']:6d}  max_rel {'None' if mr is None else format(mr, '.3e'):>10s}  "
                  f"max_abs {v['max_abs']:.3e}  [{v['judged_by']}]")
    for s, r in results.get('envelope_rows', {}).items():
        print(f'== envelope rows {s}: ref {r["rows_ref"]} julia {r["rows_julia"]} same nodes {r["same_nodes"]}')
        for k in ('T', 'Yq', 'Ye', 'Ymu', 'Ynu', 'P', 'eps', 'Xh', 'Xa'):
            if k in r:
                v = r[k]
                print(f"   {k:5s} max_rel {'None' if v.get('max_rel') is None else format(v['max_rel'], '.3e')}  max_abs {v.get('max_abs', float('nan')):.3e}")
    if 'hsdd2' in results:
        for conv in ('m_u', 'm_n'):
            o = results['hsdd2'][conv]
            print(f"== HS(DD2) {conv}: points {o['points_ref']}/{o['points_julia']}, same points {o.get('same_points')}")
            if 'julia_vs_hsdd2' in o:
                print('   julia vs HS(DD2):', json.dumps(o['julia_vs_hsdd2']))
                print('   python vs HS(DD2):', json.dumps(o['python_vs_hsdd2']))
                for key in ('P_ours', 's_ours', 'mu_e_ours', 'e_offset'):
                    v = o[f'julia_vs_python_{key}']
                    print(f"   julia vs python {key:10s} max_rel {v['max_rel']:.3e} max_abs {v['max_abs']:.3e}")


if __name__ == '__main__':
    main()
