#!/usr/bin/env python3
"""Quantitative explanation of the only columns whose relative differences exceed 1e-8 (or are large at tiny values):
  1. Y_numu (S1, S2): the trapped constraint Y_Lmu = Y_mu + Y_numu = 0 is solved by the reference only to its root
     tolerance; Y_numu(julia) - Y_numu(ref) = -[Y_mu,ref + Y_numu,ref] - [Y_mu,julia - Y_mu,ref] row by row.
  2. Y_mu (S1, row of the largest reference residual): the residual shifts the reference mu_numu by
     delta = r n / (dn_numu/dmu), hence mu_mu = mu_e - mu_nue + mu_numu, hence Y_mu by delta / T (Boltzmann muons).
  3. Y_mu (cold tables) next to the muon onset: Y_mu ~ (n_B - n_onset)^(3/2); the reference onset (brentq with
     xtol = rtol = 1e-14) and the Julia onset (Brent to a few ulp) differ, which shifts Y_mu by ~ 1.5 dn_onset / d at
     distance d above the onset.
usage: python3 explain_differences.py   (writes compare/explain_differences.json)"""
import json
import math
import pathlib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'output'
R = ROOT.parent
HOT = R / 'dd2_hot' / 'tables'
COLD = R / 'dd2_cold'
HC3 = 197.3269804 ** 3


def julia_cols(name, group='core'):
    hdr = json.loads((OUT / f'{name}.json').read_text())
    a = np.loadtxt(OUT / hdr['files'][group]['file'], comments='#', ndmin=2)
    return hdr, {c: a[:, j] for j, c in enumerate(hdr['files'][group]['columns'])}


res = {}
for s in ('S1', 'S2'):
    z = np.load(HOT / f'DD2_N_emu_{s}.npz')
    _, j = julia_cols(f'DD2_N_emu_{s}')
    r_ref = z['Y_mu'] + z['Y_numu']
    r_jul = j['Y_mu'] + j['Y_numu']
    d_numu = j['Y_numu'] - z['Y_numu']
    d_mu = j['Y_mu'] - z['Y_mu']
    k = int(np.argmax(np.abs(r_ref)))
    T = z['core_T_mev'][k]
    n = z['core_nb_fm3'][k] * HC3
    mnumu = 0.0                                          # |mu_numu| << T here: dn/dmu = (3 mu^2 + pi^2 T^2)/(6 pi^2)
    dndmu = (3 * mnumu ** 2 + math.pi ** 2 * T ** 2) / (6 * math.pi ** 2)
    delta_mu = r_ref[k] * n / dndmu
    res[s] = dict(max_abs_reference_YLmu_residual=float(np.abs(r_ref).max()), row_of_max=k,
                  nB_of_max=float(z['core_nb_fm3'][k]), max_abs_julia_YLmu_residual=float(np.abs(r_jul).max()),
                  max_abs_dY_numu=float(np.abs(d_numu).max()),
                  max_abs_of_dY_numu_plus_ref_residual_plus_dY_mu=float(np.abs(d_numu + r_ref + d_mu).max()),
                  implied_shift_of_reference_mu_numu_MeV=float(delta_mu),
                  predicted_rel_shift_Y_mu=float(delta_mu / T), observed_rel_diff_Y_mu=float(d_mu[k] / z['Y_mu'][k]),
                  Y_mu_at_row=float(z['Y_mu'][k]), T_at_row=float(T))

for label, path, name in (('cold', COLD / 'tables' / 'DD2_N_emu.npz', 'DD2_N_emu_cold'),
                          ('cold_refined', COLD / 'tables_refined' / 'DD2_N_emu.npz', 'DD2_N_emu_cold_refined')):
    z = np.load(path)
    hdr, j = julia_cols(name)
    n_on_ref = float(z['join_nb_fm3'][0])
    n_on_jul = float(hdr['join_nb_fm3'][0])
    dn = n_on_ref - n_on_jul
    above = (z['core_nb_fm3'] > n_on_ref) & (z['Y_mu'] > 0)
    d = z['core_nb_fm3'][above] - n_on_ref
    rel = (j['Y_mu'][above] - z['Y_mu'][above]) / z['Y_mu'][above]
    order = np.argsort(d)
    rows = [dict(distance_fm3=float(d[i]), Y_mu_ref=float(z['Y_mu'][above][i]), rel_diff=float(rel[i]),
                 rel_diff_times_d_over_onset_shift=float(rel[i] * d[i] / dn)) for i in order[:12]]
    far = d > 1e-6
    res[label] = dict(onset_reference=n_on_ref, onset_julia=n_on_jul, onset_difference=dn,
                      closest_rows_above_onset=rows,
                      max_rel_Y_mu_for_distance_gt_1e_6=float(np.abs(rel[far]).max()),
                      max_rel_Y_mu_for_distance_gt_1e_4=float(np.abs(rel[d > 1e-4]).max()),
                      event_row=dict(Y_mu_ref=float(z['Y_mu'][np.argmin(np.abs(z['core_nb_fm3'] - n_on_ref))]),
                                     Y_mu_julia=float(j['Y_mu'][np.argmin(np.abs(j['core_nb_fm3'] - n_on_jul))])))

(HERE / 'explain_differences.json').write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
