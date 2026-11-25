#!/usr/bin/env python3
"""APR4 production table, version-2 layout (Opus 5.5, 2026-11-11). NEW file. The soft EOS of the paper
(r-mode frequency range at a known spin over stiff and soft EOSs and a range of masses).

EOS: the APR4 piecewise polytrope of Read, Lackey, Owen & Friedman 2009 (PRD 79, 124032), Table III: log10 p1 = 34.269 (p in dyn cm^-2 at
rho1 = 10^14.7 g cm^-3), Gamma1 = 2.830, Gamma2 = 3.445, Gamma3 = 3.348, rho2 = 10^15 g cm^-3, joined at rho0 to the four-piece SLy crust fit of
their Table II (K0 = 6.80110e-9, Gamma 1.58425 / 1.28733 / 0.62223 / 1.35692, breaks 2.44034e7 / 3.78358e11 / 2.62780e12 g cm^-3; K in units
p / c^2 [g cm^-3] = K rho^Gamma). eps / c^2 = (1 + a_i) rho + K_i rho^Gamma_i / (Gamma_i - 1), a_i from continuity of eps (a_0 = 0): the first law
d eps / d rho = (eps + p) / rho holds exactly on every piece. Baryon density nB = rho / m_u (the convention of LALSimulation's
SimNeutronStarEOS4ParameterPiecewisePolytrope; with it Mb = 2.0 gives M 1.7416, R 11.18 km, vs Gao & Shibata's APR4 M 1.743, R 11.11 km).
The same model is the 'APR4' of LALSimulation and the APR4 of Gao & Shibata (arXiv:2611.03986, smoothed four segments).

Layout (exactly the recipe of ../dd2_cold/build_tables.py for every table of the paper): BPS rows of the present RMF-NL table
(nB <= 0.005728 fm^-3), the same first-law bridge (cubic Hermite eps(nB), end slopes (eps + P) / nB, 2048 interior rows; where the cubic is not monotone / causal, the
convex-exponential fallback of ../dd2_hot/build_hot.py, same end values and slopes) to the first core row at nB = 0.04 fm^-3, then the PP model from 0.04 fm^-3. The PP joins rho0 (SLy fit -> Gamma1), rho1 and rho2 are kinks of eps(P) (d eps / dP
jumps): each is one table row and one stored event (species 'PP', direction 'Gamma a->b'), so the reader cuts its segments there. Inside every
segment the rows are uniform in nB with step <= DN and end exactly on the joins (no short interval next to an event).
Below 0.04 fm^-3 the table is the common prescribed crust of all tables of the Letter, not the SLy fit of Read et al.

usage: build_apr4_table.py [dn=1e-4] [nmax=1.60]   writes tables/APR4_PP.npz, .dat, .json"""
import sys, json, hashlib, pathlib, datetime
import numpy as np
from scipy.interpolate import CubicHermiteSpline
HERE = pathlib.Path(__file__).resolve().parent
opts = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
DN, NMAX = float(opts.get('dn', 1e-4)), float(opts.get('nmax', 1.60))
PRESENT = HERE.parent / 'paper_tables' / 'rmfnl_theta8fid_fg2r_corrected_crust.npz'      # BPS crust rows of the RMF-NL table
N_JOIN, N_BRIDGE = 0.04, 2048
C2 = 2.99792458e10 ** 2                        # cm^2 s^-2
MEVFM3_CGS = 1.602176634e33                     # erg cm^-3 per MeV fm^-3
MU_G = 1.66053906660e-24                        # atomic mass unit [g] (CODATA 2018)
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()

# ---- the model (Read et al. 2009, Tables II and III)
GC, RC, K0 = [1.58425, 1.28733, 0.62223, 1.35692], [2.44034e7, 3.78358e11, 2.62780e12], 6.80110e-9
LOG10_P1, G_CORE, RHO1, RHO2 = 34.269, [2.830, 3.445, 3.348], 10 ** 14.7, 1e15
K = [K0]
for i in range(3):
    K.append(K[i] * RC[i] ** (GC[i] - GC[i + 1]))
K1 = 10 ** LOG10_P1 / C2 / RHO1 ** G_CORE[0]; K2 = K1 * RHO1 ** (G_CORE[0] - G_CORE[1]); K3 = K2 * RHO2 ** (G_CORE[1] - G_CORE[2])
RHO0 = (K[3] / K1) ** (1.0 / (G_CORE[0] - GC[3]))
GS, KS, RB = GC + G_CORE, K + [K1, K2, K3], [0.0] + RC + [RHO0, RHO1, RHO2, np.inf]
A = [0.0]
for i in range(1, 7):
    r = RB[i]
    A.append(((1 + A[i - 1]) * r + KS[i - 1] * r ** GS[i - 1] / (GS[i - 1] - 1)) / r - 1 - KS[i] * r ** (GS[i] - 1) / (GS[i] - 1))


def piece_state(n, i):
    """P, eps [MeV fm^-3] at nB [fm^-3] on piece i (explicit piece: the event rows are evaluated on both sides)."""
    rho = np.asarray(n, float) * 1e39 * MU_G
    p = KS[i] * rho ** GS[i]
    e = (1 + A[i]) * rho + KS[i] * rho ** GS[i] / (GS[i] - 1)
    return p * C2 / MEVFM3_CGS, e * C2 / MEVFM3_CGS


def model(n):
    rho = np.asarray(n, float) * 1e39 * MU_G
    i = np.clip(np.searchsorted(RB, rho, side='right') - 1, 0, 6)
    p = np.array(KS)[i] * rho ** np.array(GS)[i]
    e = (1 + np.array(A)[i]) * rho + np.array(KS)[i] * rho ** np.array(GS)[i] / (np.array(GS)[i] - 1)
    return p * C2 / MEVFM3_CGS, e * C2 / MEVFM3_CGS, i


if __name__ == '__main__':
    NJ = [RHO0 / MU_G * 1e-39, RHO1 / MU_G * 1e-39, RHO2 / MU_G * 1e-39]
    assert N_JOIN < NJ[0] < NJ[1] < NJ[2] < NMAX
    # ---- core rows: uniform in every segment, ending exactly on the joins
    edges = [N_JOIN] + NJ + [NMAX]
    nb = np.unique(np.concatenate([np.linspace(a, b, int(np.ceil((b - a) / DN)) + 1) for a, b in zip(edges[:-1], edges[1:])]))
    P, eps, piece = model(nb)
    ev = []
    for k, nj in enumerate(NJ):
        j = int(np.argmin(np.abs(nb - nj))); assert abs(nb[j] - nj) < 1e-15 * nj + 1e-17, (nj, nb[j])
        pl, el = piece_state(nj, 3 + k); pr, er = piece_state(nj, 4 + k)
        P[j], eps[j] = pl, el                                    # the join row from the lower piece; continuity checked below
        ev.append(dict(species='PP', direction=f'Gamma {GS[3 + k]:g}->{GS[4 + k]:g}', state=dict(nB=float(nj), P=float(pl), eps=float(el)),
                       continuity=dict(dP_rel=float(pr / pl - 1), deps_rel=float(er / el - 1))))
    dmin = np.diff(nb).min(); dmax = np.diff(nb).max()
    # ---- crust and bridge, exactly as build_tables.py
    z = np.load(PRESENT, allow_pickle=True)
    bps_last = float(z['bridge_bps_last_nb_fm3'])
    kb = z['nb_table_fm3'] <= bps_last * (1 + 1e-12)
    n_bps, e_bps, p_bps = z['nb_table_fm3'][kb], z['eps_table_mev'][kb], z['p_table_mev'][kb]
    assert abs(n_bps[-1] - bps_last) < 1e-15 and np.all(np.diff(p_bps) > 0)
    crust_hash = hashlib.sha256(np.ascontiguousarray(np.c_[n_bps, e_bps, p_bps]).tobytes()).hexdigest()
    n0, e0, p0 = float(n_bps[-1]), float(e_bps[-1]), float(p_bps[-1])
    n1, e1, p1 = float(nb[0]), float(eps[0]), float(P[0])
    mu0, mu1 = (e0 + p0) / n0, (e1 + p1) / n1
    spl = CubicHermiteSpline([n0, n1], [e0, e1], [mu0, mu1])
    na = np.linspace(n0, n1, 10001)
    pa_ = na * spl(na, 1) - spl(na)
    c2b = na * spl(na, 2) / spl(na, 1)
    bridge_form = 'cubic Hermite eps(nB), end slopes (eps + P)/nB (the cold tables\' recipe)'
    if not (np.all(np.diff(pa_) > 0) and c2b.min() > 0 and c2b.max() <= 1):
        # verbatim the fallback of ../dd2_hot/build_hot.py: the cubic is not convex here
        # (APR4 at 0.04 fm^-3: P well above the cubic's reach). Convex bridge with the same end values and end slopes:
        # eps(n) = e0 + mu0 x + C (exp(lam x) - 1 - lam x), x = n - n0, so eps'' = C lam^2 exp(lam x) > 0 and P = n eps' - eps is increasing.
        # C and lam follow from eps(n1) = e1, eps'(n1) = mu1; a solution exists iff the secant slope lies strictly between mu0 and mu1 (R in (0, 1)).
        D = n1 - n0
        R = (e1 - e0 - mu0 * D) / ((mu1 - mu0) * D)
        assert 0.0 < R < 1.0, ('no convex first-law bridge', R)
        g = lambda u: (np.expm1(u) - u) / (u * np.expm1(u)) - R
        from scipy.optimize import brentq as _bq
        u = 0.0 if abs(R - 0.5) < 1e-12 else _bq(g, 1e-9, 200.0) if R < 0.5 else _bq(g, -200.0, -1e-9)
        lam = u / D
        C = (mu1 - mu0) / (lam * np.expm1(u))
        eb_ = lambda n: e0 + mu0 * (n - n0) + C * (np.expm1(lam * (n - n0)) - lam * (n - n0))
        d1 = lambda n: mu0 + C * lam * np.expm1(lam * (n - n0))
        d2 = lambda n: C * lam * lam * np.exp(lam * (n - n0))
        assert abs(eb_(n1) / e1 - 1) < 1e-12 and abs(d1(n1) / mu1 - 1) < 1e-12
        pa_ = na * d1(na) - eb_(na); c2b = na * d2(na) / d1(na)
        nbr = np.linspace(n0, n1, N_BRIDGE + 2)[1:-1]; ebr = eb_(nbr); pbr = nbr * d1(nbr) - ebr
        spl = type('S', (), {'__call__': lambda self, n, k=0: (eb_, d1, d2)[k](n)})()
        bridge_form = f'convex exponential eps(nB) = e0 + mu0 x + C (exp(lam x) - 1 - lam x), C {C:.6e}, lam {lam:.6e} fm^3, R {R:.6f}'
    else:
        nbr = np.linspace(n0, n1, N_BRIDGE + 2)[1:-1]
        ebr = spl(nbr); pbr = nbr * spl(nbr, 1) - ebr
    # ---- checks
    cs2 = np.r_[[np.nan], np.diff(P) / np.diff(eps)]
    checks = dict(join_continuity_max_rel=max(max(abs(e['continuity']['dP_rel']), abs(e['continuity']['deps_rel'])) for e in ev),
                  core_step_min=float(dmin), core_step_max=float(dmax),
                  first_law_core_max_rel=float(np.max(np.abs(np.gradient(eps, nb, edge_order=2)[1:-1] / ((eps + P) / nb)[1:-1] - 1)[
                      np.all(np.abs(nb[1:-1, None] - np.array(NJ)[None, :]) > 2.5 * DN, axis=1)])),
                  core_cs2_max=float(np.nanmax(cs2)), core_n_first_acausal=float(nb[np.flatnonzero(cs2 > 1)[0]]) if np.any(cs2 > 1) else None,
                  bridge_eps_increasing=bool(np.all(np.diff(spl(na)) > 0)), bridge_P_increasing=bool(np.all(np.diff(pa_) > 0)),
                  bridge_min_cs2=float(c2b.min()), bridge_max_cs2=float(c2b.max()), bridge_causal=bool(c2b.min() > 0 and c2b.max() <= 1))
    NB, EPS, PP = np.r_[n_bps, nbr, nb], np.r_[e_bps, ebr, eps], np.r_[p_bps, pbr, P]
    checks['full_table_increasing'] = bool(np.all(np.diff(NB) > 0) and np.all(np.diff(EPS) > 0) and np.all(np.diff(PP) > 0))
    name = 'APR4_PP'
    meta = dict(name=name, version=2, model='APR4 piecewise polytrope (Read et al. 2009, Table III) on the SLy crust fit (their Table II)',
                built_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                conventions=dict(units='nB in fm^-3; eps and P in MeV fm^-3', energy_density='total energy density including rest mass',
                                 baryon_density='core rows: nB = rho / m_u (rest-mass density over the atomic mass unit, LALSimulation convention); BPS and '
                                                'bridge rows: the nB of the present RMF-NL table and of the bridge. A consumer that rebuilds nB(P) from the first '
                                                'law must use ONE prescription for the non-rotating reference and its fixed-baryon-number sequence',
                                 equilibrium='cold, beta-equilibrated (the APR4 model as parametrised)'),
                parameters=dict(log10_p1_cgs=LOG10_P1, rho1_gcm3=RHO1, rho2_gcm3=RHO2, Gamma_core=G_CORE, crust_Gamma=GC, crust_rho_breaks_gcm3=RC, crust_K0=K0,
                                rho0_gcm3=RHO0, K_core=[K1, K2, K3], a=A, m_u_g=MU_G, c_cms=C2 ** 0.5),
                core=dict(n_first=float(nb[0]), n_last=float(nb[-1]), step_max=DN, rows=int(len(nb)),
                          note='0.04 <= nB < n(rho0): the SLy crust fit piece Gamma 1.35692 of Read et al.; above: the APR4 core pieces'),
                crust=dict(source=str(PRESENT), source_sha256=sha(PRESENT), bps_rows_sha256=crust_hash, bps_rows=int(len(n_bps)), bridge_rows=int(len(nbr)),
                           n_bps_last=n0, n_core_first=n1, i_bridge_start=int(len(n_bps)), i_core_start=int(len(n_bps) + len(nbr)),
                           definition=bridge_form + ' between the last BPS row and the first core row, end slopes (eps + P)/nB; P = nB d eps/d nB - eps',
                           nature='prescribed common crust of all tables of the Letter (eos_dd2_20261013/v2/build_tables.py)'),
                events=[dict(species=e['species'], direction=e['direction'], nB=e['state']['nB'], P=e['state']['P'], eps=e['state']['eps']) for e in ev],
                sources=dict(build_script_sha256=sha(__file__), reference='Read, Lackey, Owen, Friedman, PRD 79, 124032 (2009), Tables II-III'),
                checks=checks)
    (HERE / 'tables').mkdir(exist_ok=True)
    out = HERE / 'tables' / name
    np.savez(str(out) + '.npz', nb_fm3=NB, eps_mev=EPS, p_mev=PP, i_bridge_start=len(n_bps), i_core_start=len(n_bps) + len(nbr), core_nb_fm3=nb,
             core_piece=piece, join_species=np.array([e['species'] for e in ev]), join_direction=np.array([e['direction'] for e in ev]),
             join_nb_fm3=np.array([e['state']['nB'] for e in ev]), join_p_mev=np.array([e['state']['P'] for e in ev]),
             join_eps_mev=np.array([e['state']['eps'] for e in ev]), meta_json=json.dumps(meta))
    np.savetxt(str(out) + '.dat', np.c_[NB, EPS, PP], fmt='%.14e',
               header=f'{name} (version 2): nB [fm^-3]  eps [MeV fm^-3]  P [MeV fm^-3]; {len(n_bps)} BPS rows, {len(nbr)} bridge rows, {len(nb)} core rows')
    meta['sha256'] = {f: sha(str(out) + f) for f in ('.npz', '.dat')}
    json.dump(meta, open(str(out) + '.json', 'w'), indent=1)
    print(f"{name}: {len(NB)} rows ({len(n_bps)} BPS + {len(nbr)} bridge + {len(nb)} core to {nb[-1]:.2f} fm^-3); joins at nB "
          + ', '.join(f"{e['state']['nB']:.6f} ({e['direction']})" for e in ev))
    print('   checks: ' + ', '.join(f"{k} {v:.3e}" if isinstance(v, float) else f"{k} {v}" for k, v in checks.items()))
