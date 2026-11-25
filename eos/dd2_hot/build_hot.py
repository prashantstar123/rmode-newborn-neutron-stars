#!/usr/bin/env python3
"""Isentropic hot DD2 snapshot tables in the cold tables' version-2 layout (Opus 5.5, 2026-11-06). NEW file.

Snapshots (entropy per baryon s, lepton fractions; standard proto-neutron-star stages):
  S1  s = 1, Y_Le = 0.4, Y_Lmu = 0   neutrinos trapped
  S2  s = 2, Y_Le = 0.2, Y_Lmu = 0   neutrinos trapped
  S3  s = 2, neutrino free (mu_nu = 0, no neutrino gas)
Core rows: hot_ddrmf.HotModel equilibrium states on a log grid in nB from 0.04 to 1.25 fm^-3 (continuation in density).
Crust and bridge: exactly the recipe of ../dd2_cold/build_tables.py: the BPS rows of the present RMF-NL table
(nB <= 0.005728 fm^-3) and a first-law bridge to the first core row (cubic Hermite eps(nB) with end slopes (eps + P)/nB,
P = nB d eps/d nB - eps, 2048 interior rows). Along an isentrope with fixed lepton fractions d eps/d nB = (eps + P)/nB,
so the same bridge and the same first-law reader apply. The crust is cold: a prescribed common crust (pilot choice).

usage: build_hot.py MODEL SNAP [NPTS [N_CORE_FIRST N_BPS_MAX]]   MODEL in N, NY, NYD (with muons); SNAP in S1, S2, S3
  (optional hot envelope: hot rows from N_CORE_FIRST, BPS rows only up to N_BPS_MAX; default 0.04 and 0.005728 as cold)"""
import sys, json, math, time, hashlib, pathlib, datetime
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hot_ddrmf import HotModel, ddrmf, specs, PI2  # noqa: E402

SNAPS = dict(S1=dict(mode='trapped', s=1.0, YLe=0.4, YLmu=0.0), S2=dict(mode='trapped', s=2.0, YLe=0.2, YLmu=0.0),
             S3=dict(mode='free', s=2.0))
KW = dict(N=dict(), NY=dict(hyperons=True), NYD=dict(hyperons=True, delta=True))
PRESENT = HERE.parent / 'paper_tables' / 'rmfnl_theta8fid_fg2r_corrected_crust.npz'      # BPS crust rows of the RMF-NL table
N_JOIN, N_BRIDGE, N_LAST = 0.04, 2048, 1.25
N_BPS_MAX = 0.005728          # BPS rows used below the bridge (cold tables: up to 0.005728 fm^-3)
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()


def np_guess(model, nB, yp, T0, mode, YLe):
    """Physical starting point at one density: n-p matter with proton fraction yp at T = 0 for the fields, electrons with
    n_e = yp nB, neutrino chemical potential from beta equilibrium."""
    n = nB * model.H3
    gs, gw, gr = model.couplings(n)[:3]
    bn, bp = model.baryons[0], model.baryons[1]
    kn, kp = (3 * PI2 * (1 - yp) * n) ** (1 / 3), (3 * PI2 * yp * n) ** (1 / 3)
    s = brentq(lambda s_: gs * (ddrmf.ns2(kn, bn.mass - gs * s_) + ddrmf.ns2(kp, bp.mass - gs * s_)) / model.ms ** 2 - s_,
               0.0, 0.999 * bn.mass / gs)
    w = gw * n / model.mw ** 2
    r = gr * (bn.tau * (1 - yp) + bp.tau * yp) * n / model.mr ** 2
    nun = math.hypot(kn, bn.mass - gs * s) + gw * w + gr * bn.tau * r
    efp = math.hypot(kp, bp.mass - gs * s)
    mq = nun - gw * w - gr * bp.tau * r - efp                    # mu_e - mu_nue
    mue = math.hypot((3 * PI2 * yp * n) ** (1 / 3), model.m_e)
    if mode == 'trapped':
        return np.array([s, w, r, 0.0, nun, mue, mue - mq, 0.0, math.log(T0)])
    return np.array([s, w, r, 0.0, nun, mq, math.log(T0)])


def first_state(model, snap):
    """Equilibrium state at N_JOIN: an isotherm at T = 10 MeV from a physical guess, then the isentrope from it."""
    best = None
    for yp in ((0.30, 0.25, 0.35, 0.2, 0.15) if snap['mode'] == 'trapped' else (0.05, 0.08, 0.03, 0.1)):
        iso = HotModel(model, snap['mode'], None, snap.get('YLe', 0.0), snap.get('YLmu', 0.0), T_fixed=10.0)
        st = iso.solve(N_JOIN, np_guess(model, N_JOIN, yp, 10.0, snap['mode'], snap.get('YLe', 0.0)))
        if best is None or st['resid'] < best['resid']:
            best = st
        if st['resid'] < 1e-11:
            break
    assert best['resid'] < 1e-10, ('isotherm start failed', best['resid'])
    hm = HotModel(model, snap['mode'], snap['s'], snap.get('YLe', 0.0), snap.get('YLmu', 0.0))
    st = hm.solve(N_JOIN, best['y'])
    assert st['resid'] < 1e-10, ('isentrope start failed', st['resid'])
    return hm, st


def main():
    mname, sname = sys.argv[1], sys.argv[2]
    npts = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
    global N_JOIN, N_BPS_MAX
    if len(sys.argv) > 4:                       # hot envelope: core rows from argv[4] fm^-3, BPS rows only below argv[5]
        N_JOIN, N_BPS_MAX = float(sys.argv[4]), float(sys.argv[5])
    snap = SNAPS[sname]
    model = specs.dd2(muons=True, **KW[mname])
    t0 = time.time()
    hm, st = first_state(model, snap)
    grid = N_JOIN * (N_LAST / N_JOIN) ** (np.arange(npts + 1) / npts)
    grid[-1] = N_LAST
    states, y = [st], st['y']
    for nb in grid[1:]:
        s_ = hm.solve(float(nb), y)
        if s_['resid'] > 1e-10:                                        # sub-step from the last good density
            a = states[-1]['nB']; yy = states[-1]['y']
            for j in range(1, 9):
                s_ = hm.solve(a + (nb - a) * j / 8, yy); yy = s_['y']
            assert s_['resid'] < 1e-10, (nb, s_['resid'])
        states.append(s_); y = s_['y']
    nb = np.array([s['nB'] for s in states]); eps = np.array([s['eps'] for s in states]); P = np.array([s['P'] for s in states])
    Pg = np.array([s['P_gibbs'] for s in states]); T = np.array([s['T'] for s in states])
    # checks: solver residual, Gibbs vs direct pressure, first law along the isentrope, monotonic, causal
    fl = np.gradient(eps, nb) / ((eps + P) / nb) - 1.0
    cs2 = np.gradient(P, eps)
    checks = dict(max_solver_residual=float(max(s['resid'] for s in states)), max_gibbs_vs_direct=float(np.max(np.abs(Pg / P - 1))),
                  max_first_law_violation_interior=float(np.max(np.abs(fl[2:-2]))), eps_increasing=bool(np.all(np.diff(eps) > 0)),
                  P_increasing=bool(np.all(np.diff(P) > 0)), max_cs2=float(cs2.max()), min_cs2=float(cs2.min()), causal=bool(cs2.max() <= 1),
                  max_entropy_dev=float(max(abs(s['s_per_b'] - snap['s']) for s in states)))
    # crust and bridge, exactly as in build_tables.py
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
        # The cubic is not convex here (hot core: P(n1) far above the cold crust). Convex bridge with the same end values and
        # end slopes: eps(n) = e0 + mu0 x + C (exp(lam x) - 1 - lam x), x = n - n0, so eps'' = C lam^2 exp(lam x) > 0 and
        # P = n eps' - eps is increasing. C and lam follow from eps(n1) = e1, eps'(n1) = mu1; a solution exists iff the
        # secant slope lies strictly between mu0 and mu1 (R in (0, 1)).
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
        pa_ = na * d1(na) - eb_(na); c2 = na * d2(na) / d1(na)
        nbr = np.linspace(n0, n1, N_BRIDGE + 2)[1:-1]; ebr = eb_(nbr); pbr = nbr * d1(nbr) - ebr
        spl = type('S', (), {'__call__': lambda self, n, k=0: (eb_, d1, d2)[k](n)})()
        bridge_form = f'convex exponential eps(nB) = e0 + mu0 x + C (exp(lam x) - 1 - lam x), C {C:.6e}, lam {lam:.6e} fm^3, R {R:.6f}'
    else:
        nbr = np.linspace(n0, n1, N_BRIDGE + 2)[1:-1]; ebr = spl(nbr); pbr = nbr * spl(nbr, 1) - ebr
    checks |= dict(bridge_eps_increasing=bool(np.all(np.diff(spl(na)) > 0)), bridge_P_increasing=bool(np.all(np.diff(pa_) > 0)),
                   bridge_min_cs2=float(c2.min()), bridge_max_cs2=float(c2.max()), bridge_causal=bool(c2.min() > 0 and c2.max() <= 1))
    NB, EPS, PP = np.r_[n_bps, nbr, nb], np.r_[e_bps, ebr, eps], np.r_[p_bps, pbr, P]
    checks['full_table_increasing'] = bool(np.all(np.diff(NB) > 0) and np.all(np.diff(EPS) > 0) and np.all(np.diff(PP) > 0))
    name = f'DD2_{mname}_emu_{sname}' + ('' if N_JOIN == 0.04 else f'_env{N_JOIN:g}')
    ycols = sorted(k for k in states[0] if k.startswith('Y_'))
    meta = dict(name=name, version='2-hot', model=model.name, snapshot=dict(sname=sname, **snap), built_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                conventions=dict(units='nB fm^-3; eps, P MeV fm^-3; T, chemical potentials MeV', energy_density='total, including rest masses, leptons, neutrinos, photons',
                                 equilibrium='beta equilibrium with trapped neutrinos (S1, S2) or neutrino free (S3) at fixed entropy per baryon',
                                 first_law='along the isentrope d eps/d nB = (eps + P)/nB'),
                core=dict(n_first=float(nb[0]), n_last=float(nb[-1]), rows=int(len(nb)), grid='log-uniform'),
                crust=dict(source=str(PRESENT), source_sha256=sha(PRESENT), bps_rows=int(len(n_bps)), bridge_rows=int(len(nbr)), n_bps_last=n0, n_core_first=n1,
                           i_bridge_start=int(len(n_bps)), i_core_start=int(len(n_bps) + len(nbr)), nature='cold prescribed common crust (pilot choice) + first-law bridge', bridge_form=bridge_form),
                events=[], checks=checks, seconds=time.time() - t0,
                sources=dict(hot_ddrmf_sha256=sha(HERE / 'hot_ddrmf.py'), build_hot_sha256=sha(__file__), ddrmf_sha256=sha(pathlib.Path(ddrmf.__file__)), specs_sha256=sha(pathlib.Path(specs.__file__))))
    out = HERE / 'tables' / name
    out.parent.mkdir(exist_ok=True)
    np.savez(str(out) + '.npz', nb_fm3=NB, eps_mev=EPS, p_mev=PP, i_bridge_start=len(n_bps), i_core_start=len(n_bps) + len(nbr), core_nb_fm3=nb,
             core_T_mev=T, core_mu_n_mev=np.array([s['mu_n'] for s in states]), core_mu_e_mev=np.array([s['mu_e'] for s in states]),
             core_mu_nue_mev=np.array([s['mu_nue'] for s in states]), core_sigma_mev=np.array([s['sigma'] for s in states]),
             core_omega_mev=np.array([s['omega'] for s in states]), core_rho_mev=np.array([s['rho'] for s in states]),
             core_phi_mev=np.array([s['phi'] for s in states]), core_SigmaR_mev=np.array([s['SR'] for s in states]),
             join_species=np.array([], dtype='<U2'), join_direction=np.array([], dtype='<U7'), join_nb_fm3=np.array([]), join_p_mev=np.array([]),
             join_eps_mev=np.array([]), meta_json=json.dumps(meta), **{k: np.array([s[k] for s in states]) for k in ycols})
    np.savetxt(str(out) + '.dat', np.c_[NB, EPS, PP], fmt='%.14e', header=f'{name}: nB [fm^-3]  eps [MeV fm^-3]  P [MeV fm^-3]')
    meta['sha256'] = {f: sha(str(out) + f) for f in ('.npz', '.dat')}
    json.dump(meta, open(str(out) + '.json', 'w'), indent=1)
    i_sat = int(np.argmin(np.abs(nb - 0.149065)))
    print(f"{name}: {len(nb)} core rows in {meta['seconds']:.0f}s; T(0.04) {T[0]:.2f}  T(nsat) {T[i_sat]:.2f}  T(1.25) {T[-1]:.2f} MeV; "
          f"Y_e(nsat) {states[i_sat]['Y_e']:.4f} Y_nue(nsat) {states[i_sat].get('Y_nue', 0):.4f}; checks {json.dumps(checks)}", flush=True)


if __name__ == '__main__':
    main()
