#!/usr/bin/env python3
"""Gate R2 of the hot RMF-NL code (Opus 5.5, 2026-12-03): the same code with published couplings of the same functional form
(FSUgold, IUFSU; hot_rmfnl.fattoyev2010) against the public HS tables of Hempel & Schaffner-Bielich on CompOSE (HS(FSG),
HS(IUF), 'with_electrons'), as compare_hsdd2.py checked hot DD2 against HS(DD2). At nodes where the table's matter is uniform
(free-nucleon fractions Y_n + Y_p >= 1 - 1e-8 in eos.compo; n_B >= 0.1 fm^-3, T >= 5 MeV) our nucleons at the same T, n_B, Y_q
(hot_rmfnl.uniform: no beta equilibrium, no muons, no neutrinos; electrons with n_e = n_p; photons) are compared in P and s
per baryon (convention free) and in e per baryon (zero point of the energy may differ). Variants: nucleon masses 939/939
(Fattoyev Table I) or the masses in the CompOSE header; with and without photons. Node sets: 'dd2set' = the 5 x 4 x 3 nodes
of the hot DD2 check (T 5-50 MeV, n_B 0.1/0.2/0.4/0.8, Y_q 0.1/0.2/0.3) and 'all' = every selected uniform node.
usage: compare_hs_rmfnl.py compose_hs_fsg FSU     (or compose_hs_iuf IUFSU)"""
import dataclasses, json, pathlib, sys, time
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hot_rmfnl as H  # noqa: E402
D, which = HERE / sys.argv[1], sys.argv[2]
grid = lambda f: np.loadtxt(D / f, skiprows=2)
Tg, ng, yg = grid('eos.t'), grid('eos.nb'), grid('eos.yq')
near = lambda g, vals: {int(np.argmin(abs(g - v))) + 1 for v in vals}
DD2SET = (near(Tg, (5.0, 10.0, 20.0, 30.0, 50.0)), near(ng, (0.1, 0.2, 0.4, 0.8)), near(yg, (0.1, 0.2, 0.3)))
rows = {}
with open(D / 'eos.thermo.sel') as fh:
    head = fh.readline().split(); mn_c, mp_c, lep = float(head[0]), float(head[1]), int(head[2])
    for line in fh:
        a = line.split()
        rows[(int(a[0]), int(a[1]), int(a[2]))] = [float(v) for v in a[3:10]]
comp = {}
with open(D / 'eos.compo.sel') as fh:
    for line in fh:
        a = line.split()
        k = (int(a[0]), int(a[1]), int(a[2])); npair = int(a[4])
        pairs = {int(a[5 + 2 * j]): float(a[6 + 2 * j]) for j in range(npair)}
        comp[k] = pairs.get(10, 0.0) + pairs.get(11, 0.0)
print(f'{which}: CompOSE header m_n {mn_c} m_p {mp_c} leptons {lep}; thermo rows {len(rows)}, compo rows {len(comp)}', flush=True)
t0 = time.time()
models = {'939/939': H.fattoyev2010(which), 'header': H.fattoyev2010(which, mn=mn_c, mp=mp_c)}
# identified 2026-12-03 (fsg_probe.py): HS(FSG) uses lambda = 0.0238 (the three-digit FSUgold value; Fattoyev et al. 2010 print
# 0.023762) and the nucleon masses of the CompOSE header; at the T = 10 MeV nodes this gives |dP| <= 4.3e-7
if which == 'FSU':
    models['header, lambda 0.0238'] = dataclasses.replace(H.fattoyev2010(which, mn=mn_c, mp=mp_c), lam0=0.0238)
pts = []
for k in sorted(rows):
    T, nB, yq = float(Tg[k[0] - 1]), float(ng[k[1] - 1]), float(yg[k[2] - 1])
    if nB < 0.099 or T < 4.9 or comp.get(k, 0.0) < 1 - 1e-8:
        continue
    q = rows[k]
    Pc, sc, ec = q[0] * nB, q[1], (q[6] + 1) * mn_c
    d = dict(T=T, nB=nB, Yq=yq, Xfree=comp.get(k), dd2set=bool(k[0] in DD2SET[0] and k[1] in DD2SET[1] and k[2] in DD2SET[2]),
             P_compose=Pc, s_compose=sc, e_compose=ec)
    for mk, M in models.items():
        o = H.uniform(M, T, nB, yq)
        g = H.PI2 / 45 * T ** 4 / M.H3
        sg = 4 * H.PI2 / 45 * T ** 3 / (nB * M.H3)
        d[mk] = dict(dP=o['P'] / Pc - 1, ds=o['s'] / sc - 1, de_MeV=o['e'] - ec, dP_nophot=(o['P'] - g) / Pc - 1,
                     ds_nophot=(o['s'] - sg) / sc - 1, resid=o['resid'], gibbs_b=o['gibbs_b'])
    pts.append(d)
summ = {}
for mk in models:
    for setname, sel in (('dd2set', [p for p in pts if p['dd2set']]), ('all', pts)):
        summ[f'{mk}|{setname}'] = dict(points=len(sel), max_abs_dP=max(abs(p[mk]['dP']) for p in sel), max_abs_ds=max(abs(p[mk]['ds']) for p in sel),
                                       max_abs_dP_nophot=max(abs(p[mk]['dP_nophot']) for p in sel), max_abs_ds_nophot=max(abs(p[mk]['ds_nophot']) for p in sel),
                                       e_offset_mean=float(np.mean([p[mk]['de_MeV'] for p in sel])), e_offset_spread=float(np.ptp([p[mk]['de_MeV'] for p in sel])),
                                       max_resid=max(p[mk]['resid'] for p in sel), max_gibbs_b=max(abs(p[mk]['gibbs_b']) for p in sel))
        print(f'{mk:8s} {setname:6s}: ' + json.dumps(summ[f"{mk}|{setname}"]), flush=True)
best = min(models, key=lambda m: summ[f'{m}|all']['max_abs_dP'])
print(f'\nper node ({best} masses, with photons):')
for p in pts:
    b = p[best]
    print(f"T {p['T']:6.2f} nB {p['nB']:.4f} Yq {p['Yq']:.2f}{' *' if p['dd2set'] else '  '}: dP {b['dP']:+.2e} ds {b['ds']:+.2e} "
          f"e offset {b['de_MeV']:+.4f} MeV (no photons dP {b['dP_nophot']:+.2e})")
json.dump(dict(table=sys.argv[1], model=which, header_masses=[mn_c, mp_c], summary=summ, best=best, points=pts,
               stream=json.load(open(D / 'stream_record.json')), seconds=time.time() - t0),
          open(HERE / 'results' / f'R2_compare_hs_{which}.json', 'w'), indent=1)
print(f'\n{which}: done in {time.time() - t0:.0f} s')
