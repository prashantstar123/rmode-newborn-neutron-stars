#!/usr/bin/env python3
"""Gate A4 of the hot APR code (Opus 5.5, 2026-12-03): hot_apr.nucleons
against the bulk-matter routine SKYRME_BULK_PROPERTIES of Schneider et al.'s public APR code (bitbucket.org/andschn/apreos,
GPLv3, the code behind their APR tables; built from its unmodified bulk_matter and modules sources with apr_bulk_driver.f90, see
README.md). Same Hamiltonian, independent implementation (their Fermi integrals, their derivatives). Compared at
T = 5, 10, 20, 30, 50 MeV, n = 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0 fm^-3, y = 0.1-0.5, in each phase forced (LDP: flag -1,
HDP: flag +1): pressure, entropy density, energy and free-energy density (theirs relative to m_n n), mu_n and mu_p (theirs
relative to m_n). Their proton mass is 938.2720213 MeV (ours 938.2720813, CODATA 2014); the comparison uses theirs, and the
effect of ours is reported. Phase rule: theirs switches at the fitted density n_tr(y) (their Eq. 15), ours at U_L = U_H; the
nodes where the two rules pick different phases are listed.
usage: compare_apr_schneider.py DRIVER_BINARY"""
import json, pathlib, subprocess, sys, time
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hot_apr as A  # noqa: E402
drv = sys.argv[1]
t0 = time.time()
pts = [(n, y, T, fl) for T in (5.0, 10.0, 20.0, 30.0, 50.0) for n in (0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0)
       for y in (0.1, 0.2, 0.3, 0.4, 0.5) for fl in (-1, 1, 0)]
inp = ''.join(f'{n!r} {y!r} {T!r} {fl}\n' for n, y, T, fl in pts)
res = subprocess.run([drv], input=inp, capture_output=True, text=True, timeout=600)
lines = [l.split() for l in res.stdout.splitlines() if l.strip() and not l.startswith('#')]
head = [l for l in res.stdout.splitlines() if l.startswith('#')]
assert len(lines) == len(pts), (len(lines), len(pts), res.stderr[:500])
MP_OURS = A.MP
rows, phase_rule = [], []
for (n, y, T, fl), l in zip(pts, lines):
    P_, F_, S_, E_, mun_, mup_, mn_, mp_ = map(float, l[4:12]); hd = l[12] == 'T'
    if fl == 0:
        ours_ph = A.stable_phase((1 - y) * n, y * n)
        if (ours_ph == 'H') != hd:
            phase_rule.append(dict(n=n, y=y, T=T, theirs='H' if hd else 'L', ours=ours_ph))
        continue
    ph = 'H' if fl == 1 else 'L'
    A.MP = 938.2720213
    N = A.nucleons((1 - y) * n, y * n, T, ph)
    A.MP = MP_OURS
    No = A.nucleons((1 - y) * n, y * n, T, ph)
    e_rel = N['eps'] - A.MN * n
    f_rel = e_rel - T * N['s']
    rows.append(dict(n=n, y=y, T=T, phase=ph, dP=N['P'] / P_ - 1 if abs(P_) > 1e-6 else N['P'] - P_, P_abs_diff=N['P'] - P_, ds=N['s'] / S_ - 1,
                     dE=e_rel - E_, dF=f_rel - F_, dmu_n=N['mu_n'] - A.MN - mun_, dmu_p=N['mu_p'] - A.MN - mup_,
                     dP_our_mp=No['P'] / N['P'] - 1, theirs=dict(P=P_, S=S_, E=E_, F=F_, mu_n=mun_, mu_p=mup_)))
summ = dict(points=len(rows), max_abs_rel_P=max(abs(r['dP']) for r in rows), max_abs_P_diff_MeVfm3=max(abs(r['P_abs_diff']) for r in rows),
            max_abs_rel_s=max(abs(r['ds']) for r in rows), max_abs_dE_MeVfm3=max(abs(r['dE']) for r in rows),
            max_abs_dF_MeVfm3=max(abs(r['dF']) for r in rows), max_abs_dmu_n_MeV=max(abs(r['dmu_n']) for r in rows),
            max_abs_dmu_p_MeV=max(abs(r['dmu_p']) for r in rows), max_abs_effect_of_our_proton_mass_on_P=max(abs(r['dP_our_mp']) for r in rows),
            phase_rule_differences=len(phase_rule))
for k, v in summ.items():
    print(f'{k}: {v}')
w = max(rows, key=lambda r: abs(r['dP']))
print(f"worst P node: n {w['n']} y {w['y']} T {w['T']} {w['phase']}DP: ours/theirs - 1 = {w['dP']:+.3e} (theirs P {w['theirs']['P']:.6e})")
for d in phase_rule:
    print(f"phase rule differs at n {d['n']} y {d['y']} T {d['T']}: theirs {d['theirs']}DP, ours {d['ours']}DP")
ok = summ['max_abs_rel_P'] < 1e-8 and summ['max_abs_rel_s'] < 1e-8 and summ['max_abs_dmu_n_MeV'] < 1e-8 and summ['max_abs_dmu_p_MeV'] < 1e-8
json.dump(dict(driver=pathlib.Path(drv).name, driver_header=head, summary=summ, phase_rule=phase_rule, rows=rows, PASS=bool(ok), seconds=time.time() - t0),
          open(HERE / 'results' / 'A4_apr_vs_schneider_code.json', 'w'), indent=1)
print(f'\nRESULT A4: {"PASS" if ok else "FAIL"} ({time.time() - t0:.0f} s)')
