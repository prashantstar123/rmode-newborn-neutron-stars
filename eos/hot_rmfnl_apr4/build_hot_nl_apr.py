#!/usr/bin/env python3
"""Isentropic hot RMF-NL and hot APR4 snapshot tables in the hot DD2 tables' version-2 layout (Opus 5.5, 2026-12-03). NEW file;
the recipe of ../dd2_hot/build_hot.py (snapshots, log grid, continuation, checks, crust and first-law bridge copied).

Snapshots (as hot DD2): S1 s = 1, Y_Le = 0.4, Y_Lmu = 0 (neutrinos trapped); S2 s = 2, Y_Le = 0.2, Y_Lmu = 0; S3 s = 2,
neutrino free. Core rows on a log grid in nB from 0.04 to 1.25 fm^-3 (continuation in density, sub-steps where needed).
APR4: the low-density phase (LDP) and the pion-condensed phase (HDP) are followed as separate branches; at fixed s and lepton
fractions the stable phase at pressure P has the lower enthalpy per baryon h = (eps + P)/nB, so the two branches are joined
at the pressure P_tr where h_L(P) = h_H(P) (APR 1998's Maxwell construction at T = 0: equal mu_n and P, each phase charge
neutral). The table then has two rows at P_tr (LDP end n_L, HDP start n_H): eps and nB jump, h (and so the log-enthalpy H)
is continuous; the join is recorded in join_* ('pi0', 'in').
Crust and bridge exactly as build_hot.py: the BPS rows of the paper's RMF-NL table (../paper_tables/; nB <= 0.005728 fm^-3) and a first-law
bridge to the first core row (cubic Hermite eps(nB) with end slopes (eps + P)/nB; convex exponential form if the cubic is not
convex), 2048 interior rows. Cold prescribed common crust, as the first hot DD2 tables (hot envelope: build_hot_env_nl_apr.py).
usage: build_hot_nl_apr.py MODEL SNAP [NPTS]      MODEL in RMFNL, APR4; SNAP in S1, S2, S3"""
import sys, json, math, time, hashlib, pathlib, datetime
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hot_rmfnl as NL  # noqa: E402
import hot_apr as AP  # noqa: E402

SNAPS = dict(S1=dict(mode='trapped', s=1.0, YLe=0.4, YLmu=0.0), S2=dict(mode='trapped', s=2.0, YLe=0.2, YLmu=0.0),
             S3=dict(mode='free', s=2.0))
PRESENT = NL.COLD_TABLE
N_JOIN, N_BRIDGE, N_LAST, N_BPS_MAX = 0.04, 2048, 1.25, 0.005728
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()


# ------------------------------------------------------------------ RMF-NL
def nl_first(M, snap):
    """Isotherm at T = 10 MeV from a physical n-p guess (fields of cold n-p matter at proton fraction yp; mu_nue from beta
    equilibrium), then the isentrope from it."""
    n = N_JOIN * M.H3
    best = None
    for yp in ((0.30, 0.25, 0.35, 0.2, 0.15) if snap['mode'] == 'trapped' else (0.05, 0.08, 0.03, 0.1)):
        nn, npp = (1 - yp) * n, yp * n
        kn, kp = (3 * NL.PI2 * nn) ** (1 / 3), (3 * NL.PI2 * npp) ** (1 / 3)
        s, w, r = NL.cold_fields(M, nn, npp)
        mun = math.hypot(kn, M.mn - M.gs * s) + M.gw * w - 0.5 * M.gr * r
        mup = math.hypot(kp, M.mp - M.gs * s) + M.gw * w + 0.5 * M.gr * r
        mue = math.hypot(kp, M.m_e)
        g = [s, w, r, mun, mue, mue - (mun - mup), 0.0, math.log(10.0)] if snap['mode'] == 'trapped' else [s, w, r, mun, mun - mup, math.log(10.0)]
        iso = NL.HotModel(M, snap['mode'], None, snap.get('YLe', 0.0), snap.get('YLmu', 0.0), T_fixed=10.0)
        st = iso.solve(N_JOIN, g)
        if best is None or st['resid'] < best['resid']:
            best = st
        if st['resid'] < 1e-11:
            break
    assert best['resid'] < 1e-10, ('isotherm start failed', best['resid'])
    hm = NL.HotModel(M, snap['mode'], snap['s'], snap.get('YLe', 0.0), snap.get('YLmu', 0.0))
    st = hm.solve(N_JOIN, best['y'])
    assert st['resid'] < 1e-10, ('isentrope start failed', st['resid'])
    return hm, st


# ------------------------------------------------------------------ APR4
def apr_first(snap, phase, nB):
    best = None
    for yp in ((0.30, 0.25, 0.35, 0.2, 0.15) if snap['mode'] == 'trapped' else (0.05, 0.08, 0.03, 0.1)):
        N0 = AP.nucleons((1 - yp) * nB, yp * nB, 0.0, phase)
        mue = math.hypot((3 * AP.PI2 * yp * nB) ** (1 / 3) * AP.HBARC, AP.ME)
        g = [yp, mue, mue - (N0['mu_n'] - N0['mu_p']), 0.0, math.log(10.0)] if snap['mode'] == 'trapped' else [yp, N0['mu_n'] - N0['mu_p'], math.log(10.0)]
        iso = AP.HotAPR(snap['mode'], None, snap.get('YLe', 0.0), snap.get('YLmu', 0.0), T_fixed=10.0, phase=phase)
        st = iso.solve(nB, g)
        if best is None or st['resid'] < best['resid']:
            best = st
        if st['resid'] < 1e-11:
            break
    assert best['resid'] < 1e-10, ('isotherm start failed', phase, best['resid'])
    hm = AP.HotAPR(snap['mode'], snap['s'], snap.get('YLe', 0.0), snap.get('YLmu', 0.0), phase=phase)
    st = hm.solve(nB, best['y'])
    assert st['resid'] < 1e-10, ('isentrope start failed', phase, st['resid'])
    return hm, st


def chain(hm, st, grid):
    states, y = [st], st['y']
    for nb in grid[1:]:
        s_ = hm.solve(float(nb), y)
        if s_['resid'] > 1e-10:
            a = states[-1]['nB']; yy = states[-1]['y']
            for j in range(1, 9):
                s_ = hm.solve(a + (nb - a) * j / 8, yy); yy = s_['y']
            assert s_['resid'] < 1e-10, (nb, s_['resid'])
        states.append(s_); y = s_['y']
    return states


def apr_snapshot(snap, grid):
    """LDP branch up to 0.40 fm^-3, HDP branch from 0.12 fm^-3 (downwards from 0.40 for its start), joined where h_L = h_H."""
    gL = grid[grid <= 0.40]
    hL, s0 = apr_first(snap, 'L', float(gL[0]))
    L = chain(hL, s0, gL)
    gH_up = grid[grid >= 0.40]
    hH, sH = apr_first(snap, 'H', float(gH_up[0]))
    Hup = chain(hH, sH, gH_up)
    gH_dn = grid[(grid >= 0.12) & (grid <= 0.40)][::-1]
    Hdn = chain(hH, Hup[0], gH_dn)[1:][::-1]
    H = Hdn + Hup
    PLa, hLa, nLa = (np.array([s[k] for s in L]) for k in ('P', 'h', 'nB'))
    PHa, hHa, nHa = (np.array([s[k] for s in H]) for k in ('P', 'h', 'nB'))
    assert np.all(np.diff(PLa) > 0) and np.all(np.diff(PHa) > 0), 'a branch is not monotone in P'
    lo, hi = max(PLa[0], PHa[0]), min(PLa[-1], PHa[-1])

    def at(branch, hm, P):
        nb_, P_ = np.array([s['nB'] for s in branch]), np.array([s['P'] for s in branch])
        i = int(np.clip(np.searchsorted(P_, P), 1, len(P_) - 1))
        f = lambda n: hm.solve(n, branch[i]['y'])['P'] - P
        n = brentq(f, nb_[i - 1], nb_[i], xtol=1e-14, rtol=1e-14)
        return hm.solve(n, branch[i]['y'])
    g = lambda P: at(L, hL, P)['h'] - at(H, hH, P)['h']
    Ps = np.linspace(lo, hi, 41)[1:-1]
    gs = [g(P) for P in Ps]
    k = next(i for i in range(len(gs) - 1) if gs[i] < 0 <= gs[i + 1] or gs[i] > 0 >= gs[i + 1])
    Ptr = brentq(g, Ps[k], Ps[k + 1], xtol=1e-13, rtol=1e-14)
    sLt, sHt = at(L, hL, Ptr), at(H, hH, Ptr)
    sLt = dict(sLt, P_solver=sLt['P'], P=Ptr); sHt = dict(sHt, P_solver=sHt['P'], P=Ptr)   # both rows exactly at P_tr (solver P within 1e-13)
    rows = [s for s in L if s['nB'] < sLt['nB']] + [sLt, sHt] + [s for s in H if s['nB'] > sHt['nB']]
    join = dict(P_tr=Ptr, n_L=sLt['nB'], n_H=sHt['nB'], eps_L=sLt['eps'], eps_H=sHt['eps'], h_L=sLt['h'], h_H=sHt['h'], T_L=sLt['T'], T_H=sHt['T'],
                Yp_L=sLt['Y_p'], Yp_H=sHt['Y_p'], dh_rel=sHt['h'] / sLt['h'] - 1, P_solver_L=sLt['P_solver'], P_solver_H=sHt['P_solver'], sign_change_bracket=[float(Ps[k]), float(Ps[k + 1])])
    return rows, join


def main():
    mname, sname = sys.argv[1], sys.argv[2]
    npts = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
    snap = SNAPS[sname]
    t0 = time.time()
    grid = N_JOIN * (N_LAST / N_JOIN) ** (np.arange(npts + 1) / npts)
    grid[-1] = N_LAST
    join = None
    if mname == 'RMFNL':
        M = NL.letter_rmfnl()
        hm, st = nl_first(M, snap)
        states = chain(hm, st, grid)
        model_name, src_files = M.name, ['hot_rmfnl.py']
    elif mname == 'APR4':
        states, join = apr_snapshot(snap, grid)
        model_name, src_files = 'APR4 (A18+dv+UIX*, APR 1998 Hamiltonian; Schneider et al. 2019 Table I)', ['hot_apr.py']
    else:
        raise SystemExit('MODEL in RMFNL, APR4')
    nb = np.array([s['nB'] for s in states]); eps = np.array([s['eps'] for s in states]); P = np.array([s['P'] for s in states])
    Pg = np.array([s['P_gibbs'] for s in states]); T = np.array([s['T'] for s in states])
    seg = [np.arange(len(nb))] if join is None else [np.flatnonzero(nb <= join['n_L']), np.flatnonzero(nb >= join['n_H'])]
    fls = [np.gradient(eps[i], nb[i]) / ((eps[i] + P[i]) / nb[i]) - 1.0 for i in seg]
    fl_int = np.concatenate([f_[2:-2] for f_ in fls if len(f_) > 4])
    cs2 = np.concatenate([np.gradient(P[i], eps[i]) for i in seg if len(i) > 2])
    checks = dict(max_solver_residual=float(max(s['resid'] for s in states)), max_gibbs_vs_direct=float(np.max(np.abs(Pg / P - 1))),
                  max_first_law_violation_interior=float(np.max(np.abs(fl_int))), eps_increasing=bool(np.all(np.diff(eps) > 0)),
                  P_nondecreasing=bool(np.all(np.diff(P) >= 0)), max_cs2=float(cs2.max()), min_cs2=float(cs2.min()),
                  causal=bool(cs2.max() <= 1), max_entropy_dev=float(max(abs(s['s_per_b'] - snap['s']) for s in states)))
    cs2_rows = np.concatenate([np.gradient(P[i], eps[i]) for i in seg if len(i) > 2]); nb_rows = np.concatenate([nb[i] for i in seg if len(i) > 2])
    checks['acausal_from_nB'] = float(nb_rows[np.argmax(cs2_rows > 1)]) if np.any(cs2_rows > 1) else None   # APR is nonrelativistic (Read's APR4: above 0.871)
    if join is not None:
        checks['phase_join'] = join
    z = np.load(PRESENT)
    bps_last = min(float(z['bridge_bps_last_nb_fm3']), N_BPS_MAX)
    kb = z['nb_table_fm3'] <= bps_last * (1 + 1e-12)
    n_bps, e_bps, p_bps = z['nb_table_fm3'][kb], z['eps_table_mev'][kb], z['p_table_mev'][kb]
    n0, e0, p0 = float(n_bps[-1]), float(e_bps[-1]), float(p_bps[-1])
    n1, e1, p1 = float(nb[0]), float(eps[0]), float(P[0])
    mu0, mu1 = (e0 + p0) / n0, (e1 + p1) / n1
    spl = CubicHermiteSpline([n0, n1], [e0, e1], [mu0, mu1])
    na = np.linspace(n0, n1, 10001); pa_ = na * spl(na, 1) - spl(na); c2 = na * spl(na, 2) / spl(na, 1)
    bridge_form = 'cubic Hermite eps(nB), end slopes (eps + P)/nB (the cold tables\' recipe)'
    if not (np.all(np.diff(pa_) > 0) and c2.min() > 0 and c2.max() <= 1):
        D = n1 - n0
        R = (e1 - e0 - mu0 * D) / ((mu1 - mu0) * D)
        assert 0.0 < R < 1.0, ('no convex first-law bridge', R)
        gfun = lambda u: (np.expm1(u) - u) / (u * np.expm1(u)) - R
        u = 0.0 if abs(R - 0.5) < 1e-12 else brentq(gfun, 1e-9, 200.0) if R < 0.5 else brentq(gfun, -200.0, -1e-9)
        lam = u / D
        C = (mu1 - mu0) / (lam * np.expm1(u))
        eb_ = lambda n: e0 + mu0 * (n - n0) + C * (np.expm1(lam * (n - n0)) - lam * (n - n0))
        d1 = lambda n: mu0 + C * lam * np.expm1(lam * (n - n0))
        d2 = lambda n: C * lam * lam * np.exp(lam * (n - n0))
        assert abs(eb_(n1) / e1 - 1) < 1e-12 and abs(d1(n1) / mu1 - 1) < 1e-12
        pa_ = na * d1(na) - eb_(na); c2 = na * d2(na) / d1(na)
        nbr = np.linspace(n0, n1, N_BRIDGE + 2)[1:-1]; ebr = eb_(nbr); pbr = nbr * d1(nbr) - ebr
        spl = type('S', (), {'__call__': lambda self, n, k=0: (eb_, d1, d2)[k](n)})()
        bridge_form = f'convex exponential eps(nB) = e0 + mu0 x + C (exp(lam x) - 1 - lam x), C {C:.6e}, lam {lam:.6e} fm^3, R {R:.6f}'
    else:
        nbr = np.linspace(n0, n1, N_BRIDGE + 2)[1:-1]; ebr = spl(nbr); pbr = nbr * spl(nbr, 1) - ebr
    checks |= dict(bridge_eps_increasing=bool(np.all(np.diff(spl(na)) > 0)), bridge_P_increasing=bool(np.all(np.diff(pa_) > 0)),
                   bridge_min_cs2=float(c2.min()), bridge_max_cs2=float(c2.max()), bridge_causal=bool(c2.min() > 0 and c2.max() <= 1))
    NB, EPS, PP = np.r_[n_bps, nbr, nb], np.r_[e_bps, ebr, eps], np.r_[p_bps, pbr, P]
    checks['full_table_increasing'] = bool(np.all(np.diff(NB) > 0) and np.all(np.diff(EPS) > 0) and np.all(np.diff(PP) >= 0))
    name = f'{mname}_emu_{sname}'
    ycols = sorted(k for k in states[0] if k.startswith('Y_'))
    meta = dict(name=name, version='2-hot', model=model_name, snapshot=dict(sname=sname, **snap),
                built_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                conventions=dict(units='nB fm^-3; eps, P MeV fm^-3; T, chemical potentials MeV', energy_density='total, including rest masses, leptons, neutrinos, photons',
                                 equilibrium='beta equilibrium with trapped neutrinos (S1, S2) or neutrino free (S3) at fixed entropy per baryon',
                                 first_law='along the isentrope d eps/d nB = (eps + P)/nB', phase_transition=None if join is None else
                                 'APR4 LDP -> HDP (neutral pion condensate): branches joined where h = (eps + P)/nB is equal at equal P (Maxwell); eps and nB jump, h continuous'),
                core=dict(n_first=float(nb[0]), n_last=float(nb[-1]), rows=int(len(nb)), grid='log-uniform (+ the two coexistence rows for APR4)'),
                crust=dict(source=str(PRESENT.relative_to(HERE.parent)), source_sha256=sha(PRESENT), bps_rows=int(len(n_bps)), bridge_rows=int(len(nbr)), n_bps_last=n0, n_core_first=n1,
                           i_bridge_start=int(len(n_bps)), i_core_start=int(len(n_bps) + len(nbr)), nature='cold prescribed common crust + first-law bridge (as the first hot DD2 tables)', bridge_form=bridge_form),
                checks=checks, seconds=time.time() - t0,
                sources={f: sha(HERE / f) for f in src_files + ['build_hot_nl_apr.py']} | dict(hot_ddrmf_sha256=sha(HERE.parent / 'dd2_hot' / 'hot_ddrmf.py')))
    out = HERE / 'tables' / name
    out.parent.mkdir(exist_ok=True)
    jn = dict(join_species=np.array([], dtype='<U3'), join_direction=np.array([], dtype='<U7'), join_nb_fm3=np.array([]), join_p_mev=np.array([]), join_eps_mev=np.array([]))
    if join is not None:
        jn = dict(join_species=np.array(['pi0', 'pi0']), join_direction=np.array(['in_LDP', 'in_HDP']), join_nb_fm3=np.array([join['n_L'], join['n_H']]),
                  join_p_mev=np.array([join['P_tr'], join['P_tr']]), join_eps_mev=np.array([join['eps_L'], join['eps_H']]))
    col = lambda k: np.array([s.get(k, np.nan) for s in states], float)
    np.savez(str(out) + '.npz', nb_fm3=NB, eps_mev=EPS, p_mev=PP, i_bridge_start=len(n_bps), i_core_start=len(n_bps) + len(nbr), core_nb_fm3=nb,
             core_T_mev=T, core_mu_n_mev=col('mu_n'), core_mu_e_mev=col('mu_e'), core_mu_nue_mev=col('mu_nue'), meta_json=json.dumps(meta, default=float),
             **jn, **{k: col(k) for k in ycols})
    np.savetxt(str(out) + '.dat', np.c_[NB, EPS, PP], fmt='%.14e', header=f'{name}: nB [fm^-3]  eps [MeV fm^-3]  P [MeV fm^-3]')
    meta['sha256'] = {f: sha(str(out) + f) for f in ('.npz', '.dat')}
    json.dump(meta, open(str(out) + '.json', 'w'), indent=1, default=float)
    i_sat = int(np.argmin(np.abs(nb - 0.16)))
    print(f"{name}: {len(nb)} core rows in {meta['seconds']:.0f}s; T(0.04) {T[0]:.2f}  T(0.16) {T[i_sat]:.2f}  T(1.25) {T[-1]:.2f} MeV; "
          f"checks {json.dumps(checks, default=float)}", flush=True)


if __name__ == '__main__':
    main()
