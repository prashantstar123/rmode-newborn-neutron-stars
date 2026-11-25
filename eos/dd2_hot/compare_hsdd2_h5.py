#!/usr/bin/env python3
"""Second, independent route for the hot EOS (Opus 5.5, 2026-11-06). NEW file.
HS(DD2) of Hempel & Schaffner-Bielich in the stellarcollapse.org HDF5 format (O'Connor & Ott layout; electrons, positrons and
photons included; sha256 of the downloaded .h5.bz2 recorded). At its grid NODES with uniform matter (heavy-nucleus and light-
cluster fractions zero, n_B >= 0.1 fm^-3) our solver (hot_ddrmf.fd with the ddrmf DD2 couplings) is evaluated at the
same T, n_B and proton fraction Y_p = Y_e (no beta equilibrium, no muons, no neutrinos; e+-, photons added as in the table) and
compared in P and s per baryon (convention free) and in e per baryon (an offset from the energy zero point is expected and
reported, its spread is the test). n_B from rho with the atomic mass unit (tested against the neutron mass as the alternative).
usage: compare_hsdd2_h5.py hsdd2/hsdd2.h5   (writes results/compare_hsdd2_h5.json)"""
import sys, json, math, pathlib
import numpy as np
import h5py
from scipy.optimize import root, brentq
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hot_ddrmf import fd, specs, PI2  # noqa: E402
MU_G = 1.66053906660e-24; MN_G = 1.67492749804e-24; DYN_PER_MEVFM3 = 1.602176634e33; MEV_ERG = 1.602176634e-6
f = h5py.File(sys.argv[1], 'r')
lr, lt, ye = f['logrho'][:], f['logtemp'][:], f['ye'][:]
M = specs.dd2(muons=False)
H3 = M.H3
bn, bp = M.baryons[0], M.baryons[1]


def nu_for(m, target, T, g):
    """Effective chemical potential giving net number density `target` (MeV^3); monotone, bracketed."""
    kf = (6 * PI2 * abs(target) / g) ** (1 / 3)
    lo, hi = -abs(m) - 60 * T - 50.0, math.hypot(kf, m) + 60 * T + 50.0
    return brentq(lambda nu: fd(m, nu, T, g)[0] - target, lo, hi, xtol=1e-12, rtol=1e-15)


def ours(T, nB, yq):
    """Nested, bracketed solve: sigma from the scalar field equation; nu_n, nu_p from the fixed densities."""
    n = nB * H3
    gs, gw, gr, dgs, dgw, dgr = M.couplings(n)
    nnt, npt = (1 - yq) * n, yq * n
    def scal(s):
        msn, msp = bn.mass - gs * s, bp.mass - gs * s
        Nn = fd(msn, nu_for(msn, nnt, T, 2), T, 2); Np = fd(msp, nu_for(msp, npt, T, 2), T, 2)
        return gs * (Nn[1] + Np[1]) / M.ms ** 2 - s
    s = brentq(scal, 0.0, 0.999 * bn.mass / gs, xtol=1e-13, rtol=1e-15)
    msn, msp = bn.mass - gs * s, bp.mass - gs * s
    nun, nup = nu_for(msn, nnt, T, 2), nu_for(msp, npt, T, 2)
    Nn = fd(msn, nun, T, 2); Np = fd(msp, nup, T, 2)
    w = gw * n / M.mw ** 2; r = gr * (bn.tau * nnt + bp.tau * npt) / M.mr ** 2
    SR = dgw * w * n + dgr * r * (bn.tau * nnt + bp.tau * npt) - dgs * s * (Nn[1] + Np[1])
    eb = Nn[2] + Np[2] + 0.5 * (M.ms ** 2 * s * s + M.mw ** 2 * w * w + M.mr ** 2 * r * r)
    pb = Nn[3] + Np[3] + 0.5 * (-M.ms ** 2 * s * s + M.mw ** 2 * w * w + M.mr ** 2 * r * r) + n * SR
    mue = nu_for(M.m_e, npt, T, 2)
    E = fd(M.m_e, mue, T, 2)
    eg, pg, sg = PI2 / 15 * T ** 4, PI2 / 45 * T ** 4, 4 * PI2 / 45 * T ** 3
    return dict(resid=abs(scal(s)) / max(s, 1e-30), P=(pb + E[3] + pg) / H3, s=(Nn[4] + Np[4] + E[4] + sg) / n, e=(eb + E[2] + eg) / n,
                mu_e=mue)


rows = []
for Tt in (5.0, 10.0, 20.0, 30.0, 50.0):
    it = int(np.argmin(abs(lt - math.log10(Tt))))
    for yy in (0.1, 0.2, 0.3):
        iy = int(np.argmin(abs(ye - yy)))
        for nb_t in (0.1, 0.2, 0.4, 0.8):
            for conv, mg in (('m_u', MU_G), ('m_n', MN_G)):
                ir = int(np.argmin(abs(lr - math.log10(nb_t * 1e39 * mg))))
                if f['Xh'][iy, it, ir] > 1e-8 or f['Xa'][iy, it, ir] > 1e-8:
                    continue
                T, Y, rho = 10 ** lt[it], float(ye[iy]), 10 ** lr[ir]
                nB = rho / mg / 1e39
                P_hs = 10 ** f['logpress'][iy, it, ir] / DYN_PER_MEVFM3
                s_hs = float(f['entropy'][iy, it, ir])
                e_hs = (10 ** f['logenergy'][iy, it, ir] - f['energy_shift'][0]) * MU_G / MEV_ERG     # MeV per baryon above m_u c^2
                o = ours(T, nB, Y)
                rows.append(dict(conv=conv, T=T, Ye=Y, nB=nB, P_hs=P_hs, P_ours=o['P'], dP=o['P'] / P_hs - 1, s_hs=s_hs, s_ours=o['s'], ds=o['s'] / s_hs - 1,
                                 e_offset=o['e'] - e_hs, mu_e_hs=float(f['mu_e'][iy, it, ir]), mu_e_ours=o['mu_e'], resid=o['resid']))
out = {}
for conv in ('m_u', 'm_n'):
    R = [r for r in rows if r['conv'] == conv]
    out[conv] = dict(points=len(R), max_abs_dP=max(abs(r['dP']) for r in R), max_abs_ds=max(abs(r['ds']) for r in R),
                     e_offset_mean=float(np.mean([r['e_offset'] for r in R])), e_offset_spread=float(np.ptp([r['e_offset'] for r in R])),
                     max_abs_dmu_e=max(abs(r['mu_e_ours'] - r['mu_e_hs']) for r in R))
    print(conv, json.dumps(out[conv]), flush=True)
best = min(out, key=lambda c: out[c]['max_abs_dP'])
for r in rows:
    if r['conv'] == best:
        print(f"T {r['T']:6.2f} Ye {r['Ye']:.2f} nB {r['nB']:.4f}: dP {r['dP']:+.2e} ds {r['ds']:+.2e} e_offset {r['e_offset']:+.4f} MeV dmu_e {r['mu_e_ours'] - r['mu_e_hs']:+.3f}")
json.dump(dict(source='stellarcollapse.org Hempel_DD2EOS_rho234_temp180_ye60_version_1.1_20120817.h5.bz2', conventions=out, best=best, rows=rows),
          open(HERE / 'results' / 'compare_hsdd2_h5.json', 'w'), indent=1)
