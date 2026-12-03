#!/usr/bin/env python3
"""Probe of the R2 FSUgold difference (Opus 5.5, 2026-12-03). (1) Thermal part: at each (nB, Y_q) the change of P and s between
T = 10 MeV and higher T, ours vs HS(FSG) (couplings largely cancel); from results/R2_compare_hs_FSU.json. (2) Coupling variants
at the T = 10 MeV nodes: lambda = 0.0238 (the rounded value often quoted) and the nucleon-mass choices."""
import json, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hot_rmfnl as H
d = json.load(open(HERE / 'results' / 'R2_compare_hs_FSU.json'))
pts = d['points']
for mk in ('939/939', 'header'):
    worst_th, worst_s = 0.0, 0.0
    by = {}
    for p in pts:
        by.setdefault((round(p['nB'], 6), round(p['Yq'], 6)), []).append(p)
    for k, L in by.items():
        L = sorted(L, key=lambda q: q['T'])
        r = L[0]
        for q in L[1:]:
            Pc_th = q['P_compose'] - r['P_compose']
            Po_th = q['P_compose'] * (1 + q[mk]['dP']) - r['P_compose'] * (1 + r[mk]['dP'])
            worst_th = max(worst_th, abs(Po_th / Pc_th - 1))
            sc = q['s_compose'] - r['s_compose']; so = q['s_compose'] * (1 + q[mk]['ds']) - r['s_compose'] * (1 + r[mk]['ds'])
            worst_s = max(worst_s, abs(so / sc - 1))
    print(f'{mk}: thermal pressure P(T) - P(T_lowest) ours vs table: max |rel| {worst_th:.2e};  thermal entropy: {worst_s:.2e}')
grid = lambda f: np.loadtxt(HERE / d['table'] / f, skiprows=2)
mn_c, mp_c = d['header_masses']
T10 = [p for p in pts if abs(p['T'] - 10.0) < 0.5]
import dataclasses
base = H.fattoyev2010('FSU')
variants = {'Fattoyev 939/939': base, 'lambda 0.0238, 939/939': dataclasses.replace(base, lam0=0.0238),
            'lambda 0.0238, header masses': dataclasses.replace(base, lam0=0.0238, mn=mn_c, mp=mp_c),
            'Fattoyev, header masses': dataclasses.replace(base, mn=mn_c, mp=mp_c)}
for name, M in variants.items():
    dP = [H.uniform(M, p['T'], p['nB'], p['Yq'])['P'] / p['P_compose'] - 1 for p in T10]
    print(f'{name:30s}: T = 10 MeV, {len(T10)} nodes: max |dP| {max(abs(x) for x in dP):.2e}, mean {np.mean(dP):+.2e}')
