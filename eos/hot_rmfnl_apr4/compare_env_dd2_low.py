#!/usr/bin/env python3
"""Diagnostic E1 (Opus 5.5, 2026-12-03): the envelope recipe of the RMF-NL and APR4 tables (HS(DD2) envelope below 0.005728,
first-law bridge to the uniform core at 0.04 fm^-3) applied to hot DD2 (regression/DD2_N_emu_<S>_he_dj_bridge.npz), against the
hot DD2 tables of the paper (../paper_tables/) (nuclei from HS(DD2) up to 0.16 fm^-3, core from 0.22/0.20). P and eps of the accepted rows vs
log-log PCHIP of the new table, by density range: the size of the envelope approximation carried by the RMF-NL and APR4 tables.
usage: compare_env_dd2_low.py > results/E1_dd2_envelope_recipe.txt"""
import json, pathlib
import numpy as np
from scipy.interpolate import PchipInterpolator
HERE = pathlib.Path(__file__).resolve().parent
PT = HERE.parent / 'paper_tables'
out = {}
for s in ('S1', 'S2', 'S3'):
    a = np.load(PT / f'DD2_N_emu_{s}_he_dj.npz', allow_pickle=True); b = np.load(HERE / 'regression' / f'DD2_N_emu_{s}_he_dj_bridge.npz', allow_pickle=True)
    nJ = float(json.loads(str(a['meta_json']))['envelope']['junction_nB'])
    lnb = np.log(b['nb_fm3']); fP = PchipInterpolator(lnb, np.log(b['p_mev'])); fE = PchipInterpolator(lnb, np.log(b['eps_mev']))
    na = a['nb_fm3']; r = {}
    for lab, lo, hi in (('envelope < 0.005728', 0, 0.005728), ('bridge 0.005728-0.04', 0.005728, 0.04), ('0.04-0.10', 0.04, 0.10), ('0.10-n_J', 0.10, nJ), ('core > n_J', nJ, 9)):
        sel = (na > lo * 1.0001) & (na < hi * 0.9999)
        if not sel.any():
            continue
        x = na[sel]; dP = np.exp(fP(np.log(x))) / a['p_mev'][sel] - 1; dE = np.exp(fE(np.log(x))) / a['eps_mev'][sel] - 1
        r[lab] = dict(rows=int(sel.sum()), max_abs_dP=float(np.max(np.abs(dP))), max_abs_deps=float(np.max(np.abs(dE))))
    out[s] = r
    print(s, json.dumps(r))
json.dump(out, open(HERE / 'results' / 'E1_dd2_envelope_recipe.json', 'w'), indent=1)
