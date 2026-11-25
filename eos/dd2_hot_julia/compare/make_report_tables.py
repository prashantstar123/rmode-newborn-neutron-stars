#!/usr/bin/env python3
"""Markdown tables for COMPARISON_REPORT.md from compare/comparison_results.json, output/reference_residuals.json,
output/hsdd2_check.json, the Julia table headers and the reference .npz metadata (read-only).
usage: python3 make_report_tables.py   (writes compare/report_tables.md)"""
import json
import pathlib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'output'
R = ROOT.parent
HOT = R / 'dd2_hot'
cmp_ = json.loads((HERE / 'comparison_results.json').read_text())
T = cmp_['tables']
lines = []
w = lines.append


def f(x, fmt='.2e'):
    return '-' if x is None else format(x, fmt)


def col(t, c):
    return T[t]['columns'].get(c, {})


# 1 summary -------------------------------------------------------------------------------------------------------
w('### Summary per table\n')
w('| Julia table | reference | rows table / core / env | ints, strings identical | max rel n_B | max rel P | max rel eps | '
  'max rel over all relative-judged columns | columns above 1e-8 |')
w('|---|---|---|---|---|---|---|---|---|')
for name, r in T.items():
    if 'columns' not in r:
        w(f'| {name} | {r} |')
        continue
    rows = f"{col(name, 'nb_fm3').get('rows_ref')} / {col(name, 'core_nb_fm3').get('rows_ref')} / " \
           f"{col(name, 'env_T_mev').get('rows_ref', '-')}"
    w(f"| {name} | {r['reference']} | {rows} | {r['integers_identical']}, {r['strings_identical']} | "
      f"{f(col(name, 'nb_fm3').get('max_rel'))} | {f(col(name, 'p_mev').get('max_rel'))} | {f(col(name, 'eps_mev').get('max_rel'))} | "
      f"{f(r['max_rel_over_relative_columns'])} | {', '.join(r['columns_above_target']) or 'none'} |")

# 2 per column, core tables -----------------------------------------------------------------------------------------
for group, names in (('cold', ['DD2_N_emu_cold', 'DD2_N_emu_cold_refined']),
                     ('hot core', ['DD2_N_emu_S1', 'DD2_N_emu_S2', 'DD2_N_emu_S3']),
                     ('hot envelope', ['DD2_N_emu_S1_he', 'DD2_N_emu_S2_he', 'DD2_N_emu_S3_he'])):
    w(f'\n### Every column, {group} tables (max relative difference; max absolute difference in brackets; '
      '"abs" = judged by the absolute difference because the reference column has zeros or changes sign)\n')
    cols = []
    for n in names:
        for c in T[n]['columns']:
            if c not in cols:
                cols.append(c)
    w('| column | ' + ' | '.join(names) + ' |')
    w('|---|' + '---|' * len(names))
    for c in cols:
        cells = []
        for n in names:
            v = T[n]['columns'].get(c)
            if v is None:
                cells.append('n/a')
            elif v.get('status') == 'EMPTY_BOTH':
                cells.append('empty in both')
            elif 'max_abs' not in v:
                cells.append(v.get('status', '?'))
            else:
                tag = ' abs' if v['judged_by'] == 'absolute' else ''
                cells.append(f"{f(v['max_rel'])} [{f(v['max_abs'])}]{tag}")
        w(f'| {c} | ' + ' | '.join(cells) + ' |')

# 3 joins ----------------------------------------------------------------------------------------------------------
w('\n### Joins (species, direction identical in every table; n_B, P, eps: relative difference)\n')
w('| table | join n_B (Julia) | rel n_B | rel P | rel eps |')
w('|---|---|---|---|---|')
for name in T:
    hdr = json.loads((OUT / f'{name}.json').read_text())
    if not hdr['join_nb_fm3']:
        w(f'| {name} | none (as reference) | - | - | - |')
        continue
    w(f"| {name} | {hdr['join_nb_fm3'][0]:.17g} | {f(col(name, 'join_nb_fm3').get('max_rel'))} | "
      f"{f(col(name, 'join_p_mev').get('max_rel'))} | {f(col(name, 'join_eps_mev').get('max_rel'))} |")

# 4 envelope construction ------------------------------------------------------------------------------------------
w('\n### Envelope construction (Julia / reference)\n')
w('| snapshot | envelope rows below junction | failed nodes | junction n_B | P factor | eps shift [MeV per baryon] | '
  'max root residual |')
w('|---|---|---|---|---|---|---|')
for s in ('S1', 'S2', 'S3'):
    jc = json.loads((OUT / f'DD2_N_emu_{s}_he.json').read_text())['checks']
    rc = json.loads(str(np.load(HOT / 'tables' / f'DD2_N_emu_{s}_he.npz')['meta_json']))['checks']
    w(f"| {s} | {jc['envelope_nodes']} / {rc['envelope_nodes']} | {jc['failed_nodes']} / {rc['failed_nodes']} | "
      f"{jc['junction_nB']:.17g} / {rc['junction_nB']:.17g} | {jc['junction_P_factor']:.15f} / {rc['junction_P_factor']:.15f} | "
      f"{jc['junction_eps_shift_MeV_per_baryon']:.12e} / {rc['junction_eps_shift_MeV_per_baryon']:.12e} | "
      f"{jc['max_root_resid']:.1e} / {rc['max_root_resid']:.1e} |")
w('\n### Envelope rows before the junction factors (Julia vs results/DD2_N_emu_S*_he.json)\n')
w('| snapshot | rows (ref / Julia) | same n_B nodes | T | Y_q | Y_e | Y_mu | Y_nue | P | eps | Xh, Xa |')
w('|---|---|---|---|---|---|---|---|---|---|---|')
for s, r in cmp_.get('envelope_rows', {}).items():
    def e(k):
        v = r[k]
        tag = ' abs' if v.get('judged_by') == 'absolute' else ''
        return f"{f(v.get('max_rel'))} [{f(v.get('max_abs'))}]{tag}"
    w(f"| {s} | {r['rows_ref']} / {r['rows_julia']} | {r['same_nodes']} | {e('T')} | {e('Yq')} | {e('Ye')} | {e('Ymu')} | "
      f"{e('Ynu')} | {e('P')} | {e('eps')} | {f(r['Xh']['max_abs'])}, {f(r['Xa']['max_abs'])} |")

# 5 HS(DD2) --------------------------------------------------------------------------------------------------------
if 'hsdd2' in cmp_:
    w('\n### HS(DD2) check (stellarcollapse.org table, uniform-matter nodes)\n')
    w('| convention | points (ref / Julia) | same points | | max abs dP/P | max abs ds/s | e offset mean [MeV] | e offset spread [MeV] | max abs d mu_e [MeV] |')
    w('|---|---|---|---|---|---|---|---|---|')
    for conv in ('m_u', 'm_n'):
        o = cmp_['hsdd2'][conv]
        for who, d in (('Julia vs HS(DD2)', o['julia_vs_hsdd2']), ('Python vs HS(DD2)', o['python_vs_hsdd2'])):
            w(f"| {conv} | {o['points_ref']} / {o['points_julia']} | {o['same_points']} | {who} | {d['max_abs_dP']:.6e} | "
              f"{d['max_abs_ds']:.6e} | {d['e_offset_mean']:.10f} | {d['e_offset_spread']:.10f} | {d['max_abs_dmu_e']:.6e} |")
    w('\n| convention | Julia vs Python, per point: P | s | mu_e | e offset |')
    w('|---|---|---|---|---|')
    for conv in ('m_u', 'm_n'):
        o = cmp_['hsdd2'][conv]
        w(f"| {conv} | " + ' | '.join(f"{o[f'julia_vs_python_{k}']['max_rel']:.2e} rel" for k in ('P_ours', 's_ours', 'mu_e_ours'))
          + f" | {o['julia_vs_python_e_offset']['max_abs']:.2e} MeV abs |")

# 6 residual diagnostic --------------------------------------------------------------------------------------------
rr = json.loads((OUT / 'reference_residuals.json').read_text())['results']
w('\n### Julia equations evaluated at the stored states (max |residual| per equation; reference row of the maximum)\n')
eqs = ['sigma', 'omega', 'rho', 'phi', 'charge', 'baryon_number', 'Y_Le', 'Y_Lmu', 'entropy']
w('| table | states | ' + ' | '.join(eqs) + ' |')
w('|---|---|' + '---|' * len(eqs))
for t, v in rr.items():
    for side in ('reference_states', 'julia_states'):
        cells = []
        for q in eqs:
            x = v[side].get(q)
            cells.append('-' if x is None else (f"{x['max_abs']:.1e}" + (f" (row {x['row']})" if side == 'reference_states' and x['max_abs'] > 1e-13 else '')))
        w(f"| {t} | {side.split('_')[0]} | " + ' | '.join(cells) + ' |')

# 7 cold limit of the finite-T solver ------------------------------------------------------------------------------
cl = json.loads((OUT / 'cold_limit.json').read_text())
w(f"\n### Cold limit of the finite-T solver: neutrino-free isotherms at T = {', '.join(str(t) for t in cl['temperatures_MeV'])} MeV, "
  f"fit {cl['fit']}, T -> 0 value against the cold reference table (relative; Y_mu absolute)\n")
qs = ['P', 'eps', 'mu_n', 'mu_e', 'sigma', 'omega', 'rho', 'Y_p', 'Y_e', 'Y_mu']
w('| n_B [fm^-3] | ' + ' | '.join(qs) + ' |')
w('|---|' + '---|' * len(qs))
for r in cl['rows']:
    cells = []
    for q in qs:
        v = r[q]
        cells.append(f"{v['abs_diff_extrapolated_vs_reference']:.1e}" if q == 'Y_mu' else f"{v['rel_diff_extrapolated_vs_reference']:.1e}")
    w(f"| {r['nB']} | " + ' | '.join(cells) + ' |')
lowT = cl['temperatures_MeV'][-1]
w(f"\nAt the lowest temperature itself ({lowT} MeV, no extrapolation) the largest relative offsets are: " + ', '.join(
    f"{q} {max(abs(r[q]['rel_diff_lowest_T_vs_reference']) for r in cl['rows']):.1e}" for q in qs if q != 'Y_mu') + '.')

(HERE / 'report_tables.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
