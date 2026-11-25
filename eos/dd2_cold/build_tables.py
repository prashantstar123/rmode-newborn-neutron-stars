#!/usr/bin/env python3
"""Production tables of the DD2 composition family, VERSION 2 (Opus 5.5, 2026-10-13).

Changes from version 1:
  * species events are detected in BOTH directions (a species appearing or disappearing with rising density); one row is
    inserted exactly at every event and every event is stored with its species and direction. Version 1 recorded only
    appearances, so the density where the muons vanish again was not a join;
  * the metadata now carries the muon mass, the hashes of the crust source, of the generator, of the model definitions and of
    this script, the conventions for units and energy density, and the declared assumptions.
The equilibrium states themselves are unchanged.

Members (main family of the paper: the three with electrons AND muons):
  DD2_N    nucleons                       DD2_NY   nucleons + hyperons
  DD2_NYD  nucleons + hyperons + Delta    DD2_ND   nucleons + Delta (optional control)
All: cold, charge neutral, numerically converged beta equilibrium (every species population follows its threshold
continuously), one nucleonic sector, one set of hyperon and Delta couplings and masses, one crust.

Core: uniform grid in baryon density (step `dn`) from 0.04 fm^-3, plus one row exactly at every species event.
Crust: identical to the present RMF-NL table of the r-mode project: its BPS rows (n_B <= 0.005728 fm^-3) and the same
first-law bridge to uniform matter at 0.04 fm^-3 (cubic Hermite eps(n_B) with end slopes (eps + P) / n_B;
P = n_B d eps / d n_B - eps; 2048 interior points), as in the builder of the RMF-NL table. This is a prescribed
common crust, not a unified DD2 crust and not the crust of any public table.

usage: build_tables.py [dn=1e-4] [only=DD2_N,...] [leptons=e|emu]   writes tables/<name>.npz, .dat and .json"""
import sys, json, hashlib, pathlib, datetime
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import specs
from ddrmf import fractions

opts = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
dn = float(opts.get('dn', 1e-4))
PRESENT = HERE.parent / 'paper_tables' / 'rmfnl_theta8fid_fg2r_corrected_crust.npz'      # BPS crust rows of the RMF-NL table
N_JOIN, N_BRIDGE = 0.04, 2048
MU = opts.get('leptons', 'e') == 'emu'
SUF = '_emu' if MU else ''
MODELS = {'DD2_N' + SUF: (specs.dd2(muons=MU), 1.25), 'DD2_NY' + SUF: (specs.dd2(hyperons=True, muons=MU), 1.20),
          'DD2_NYD' + SUF: (specs.dd2(hyperons=True, delta=True, muons=MU), 1.20), 'DD2_ND' + SUF: (specs.dd2(delta=True, muons=MU), 1.20)}
only = opts.get('only', ','.join(MODELS)).split(',')
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
z = np.load(PRESENT, allow_pickle=True)
bps_last = float(z['bridge_bps_last_nb_fm3'])
kb = z['nb_table_fm3'] <= bps_last * (1 + 1e-12)
n_bps, e_bps, p_bps = z['nb_table_fm3'][kb], z['eps_table_mev'][kb], z['p_table_mev'][kb]
assert abs(n_bps[-1] - bps_last) < 1e-15 and np.all(np.diff(p_bps) > 0)
crust_hash = hashlib.sha256(np.ascontiguousarray(np.c_[n_bps, e_bps, p_bps]).tobytes()).hexdigest()
(HERE / 'tables').mkdir(exist_ok=True)


def event_root(model, key, a, b):
    """density between the solved states a and b at which the threshold excess `key` changes sign (either direction)."""
    assert a[key] * b[key] < 0.0, (key, a[key], b[key])
    mid = 0.5 * (a['nB'] + b['nB'])
    return brentq(lambda x: model.solve(x, a['y'] if x < mid else b['y'])[key], a['nB'], b['nB'], xtol=1e-14, rtol=1e-14)


for name in only:
    model, top = MODELS[name]
    dens = np.round(np.arange(N_JOIN, top + 0.5 * dn, dn), 10)
    sts = model.sequence(dens)
    species = [b.name for b in model.baryons] + (['mu'] if model.muons else [])
    events = []
    for a, b in zip(sts[:-1], sts[1:]):
        for sp in species:
            pa, pb = a['n_' + sp] > 0.0, b['n_' + sp] > 0.0
            if pa != pb:
                no = event_root(model, 'thr_' + sp, a, b)
                so = model.solve(no, a['y'] if no < 0.5 * (a['nB'] + b['nB']) else b['y'])
                assert so['resid'] < 1e-10
                events.append(dict(species=sp, direction='appears' if pb else 'disappears', state=so))
    events.sort(key=lambda e: e['state']['nB'])
    core = list(sts)
    for e in events:                                   # insert one row per event unless it coincides with a grid row
        if min(abs(s['nB'] - e['state']['nB']) for s in core) > 1e-11:
            core.append(e['state'])
    core.sort(key=lambda s: s['nB'])
    nb = np.array([s['nB'] for s in core]); eps = np.array([s['eps'] for s in core]); P = np.array([s['P'] for s in core])
    mun = np.array([s['mu_n'] for s in core]); mue = np.array([s['mu_e'] for s in core])
    assert np.all(np.diff(nb) > 0)
    jrows = [int(np.argmin(abs(nb - e['state']['nB']))) for e in events]
    away = np.ones(len(nb), bool)
    away[[0, 1, len(nb) - 2, len(nb) - 1]] = False
    for j in jrows:
        away[max(j - 3, 0):j + 4] = False
    first_law = np.abs(np.gradient(eps, nb, edge_order=2) / mun - 1)
    sec = np.diff(P) / np.diff(eps)
    checks = dict(max_solver_residual=float(max(s['resid'] for s in core)), max_gibbs_vs_direct_pressure=float(max(abs(s['P'] / s['P_direct'] - 1) for s in core)),
                  eps_increasing=bool(np.all(np.diff(eps) > 0)), P_increasing=bool(np.all(np.diff(P) > 0)), max_dP_deps=float(sec.max()), min_dP_deps=float(sec.min()),
                  causal=bool(sec.max() <= 1.0 and sec.min() > 0.0), max_first_law_violation_away_from_events=float(first_law[away].max()),
                  mu_n_equals_enthalpy_per_baryon=float(np.abs((eps + P) / nb / mun - 1).max()), min_mu_e_mev=float(mue.min()),
                  electrons_present_everywhere=bool(mue.min() > model.m_e),
                  min_effective_mass_any_baryon_mev=float(min(min(b.mass - b.xs * model.couplings(s['nB'] * model.H3)[0] * s['sigma'] for b in model.baryons) for s in core)))
    # every stored population must change between zero and non-zero ONLY at a recorded event
    unrecorded = 0
    for sp in species:
        pres = np.array([s['n_' + sp] > 0.0 for s in core])
        for i in np.flatnonzero(pres[1:] != pres[:-1]):
            if not any(e['species'] == sp and nb[i] - 1e-12 <= e['state']['nB'] <= nb[i + 1] + 1e-12 for e in events):
                unrecorded += 1
    checks['population_changes_without_recorded_event'] = unrecorded
    # ---- crust and bridge, exactly as for the present RMF-NL table
    n0, e0, p0 = float(n_bps[-1]), float(e_bps[-1]), float(p_bps[-1])
    n1, e1, p1 = float(nb[0]), float(eps[0]), float(P[0])
    mu0, mu1 = (e0 + p0) / n0, (e1 + p1) / n1
    spl = CubicHermiteSpline([n0, n1], [e0, e1], [mu0, mu1])
    na = np.linspace(n0, n1, 10001)
    pa_ = na * spl(na, 1) - spl(na)
    c2 = na * spl(na, 2) / spl(na, 1)
    nbr = np.linspace(n0, n1, N_BRIDGE + 2)[1:-1]
    ebr = spl(nbr); pbr = nbr * spl(nbr, 1) - ebr
    checks |= dict(bridge_eps_increasing=bool(np.all(np.diff(spl(na)) > 0)), bridge_P_increasing=bool(np.all(np.diff(pa_) > 0)), bridge_min_cs2=float(c2.min()),
                   bridge_max_cs2=float(c2.max()), bridge_causal=bool(c2.min() > 0 and c2.max() <= 1))
    NB, EPS, PP = np.r_[n_bps, nbr, nb], np.r_[e_bps, ebr, eps], np.r_[p_bps, pbr, P]
    checks |= dict(full_table_increasing=bool(np.all(np.diff(NB) > 0) and np.all(np.diff(EPS) > 0) and np.all(np.diff(PP) > 0)))
    Y = {k: np.array([fractions(model, s)[k] for s in core]) for k in [b.name for b in model.baryons] + ['e'] + (['mu'] if model.muons else [])}
    hyp = any(b.name == 'L' for b in model.baryons)
    meta = dict(name=name, version=2, model=model.name, built_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                conventions=dict(units='nB in fm^-3; eps and P in MeV fm^-3; chemical potentials and fields in MeV',
                                 energy_density='total energy density including rest masses', pressure='P = mu_n nB - eps (Gibbs, charge neutral)',
                                 baryon_density='core rows: the model\'s own nB; BPS and bridge rows: the nB of the present RMF-NL table and of the bridge. A consumer that '
                                                'rebuilds nB(P) from the first law must use ONE prescription for the non-rotating reference and its fixed-baryon-number sequence',
                                 equilibrium='numerically converged beta equilibrium, T = 0, neutrino free; mu_b = mu_n - q_b mu_e, mu_mu = mu_e'),
                parameters=dict(hbarc=model.hbarc, nsat=model.nsat, m_sigma=model.ms, m_omega=model.mw, m_rho=model.mr, m_phi=model.mphi, Gamma_sigma=model.gs0,
                                Gamma_omega=model.gw0, Gamma_rho=model.gr0, sigma_abcd=model.sig, omega_abcd=model.om, a_rho=model.ar, m_e=model.m_e,
                                m_mu=model.m_mu, muons=model.muons),
                baryons=[dict(name=b.name, mass=b.mass, charge=b.q, tau=b.tau, spin_degeneracy=b.g, x_sigma=b.xs, x_omega=b.xw, x_rho=b.xr, x_phi=b.xphi) for b in model.baryons],
                assumptions=dict(sigma_mass_1193_is_assumed=hyp, lambda_xi_phi_masses='1116, 1318, 1020 MeV: conditional inferences from CompOSE record 252 with its other model choices fixed',
                                 phi_ratios='SU(6): x_phi(Lambda) = x_phi(Sigma) = -sqrt(2)/3, x_phi(Xi) = -2 sqrt(2)/3, relative to Gamma_omega (Marques et al. 2017, Eq. 16); '
                                            'the datasheet of record 252 prints the Xi and Sigma entries transposed, its data support the values used'),
                core=dict(n_first=float(nb[0]), n_last=float(nb[-1]), step=dn, rows=int(len(nb))),
                crust=dict(source=str(PRESENT), source_sha256=sha(PRESENT), bps_rows_sha256=crust_hash, bps_rows=int(len(n_bps)), bridge_rows=int(len(nbr)), n_bps_last=n0,
                           n_core_first=n1, i_bridge_start=int(len(n_bps)), i_core_start=int(len(n_bps) + len(nbr)),
                           definition='cubic Hermite eps(nB) between the last BPS row and the first core row with end slopes (eps + P)/nB; P = nB d eps/d nB - eps',
                           nature='prescribed common crust; not a unified DD2 crust and not the crust of a public table'),
                events=[dict(species=e['species'], direction=e['direction'], nB=e['state']['nB'], P=e['state']['P'], eps=e['state']['eps']) for e in events],
                sources=dict(generator_sha256=sha(HERE / 'ddrmf.py'), specs_sha256=sha(HERE / 'specs.py'), build_script_sha256=sha(HERE / 'build_tables.py')),
                checks=checks)
    out = HERE / 'tables' / name
    np.savez(str(out) + '.npz', nb_fm3=NB, eps_mev=EPS, p_mev=PP, i_bridge_start=len(n_bps), i_core_start=len(n_bps) + len(nbr), core_nb_fm3=nb, core_mu_n_mev=mun,
             core_mu_e_mev=mue, core_sigma_mev=np.array([s['sigma'] for s in core]), core_omega_mev=np.array([s['omega'] for s in core]),
             core_rho_mev=np.array([s['rho'] for s in core]), core_phi_mev=np.array([s['phi'] for s in core]), core_SigmaR_mev=np.array([s['SR'] for s in core]),
             join_species=np.array([e['species'] for e in events]), join_direction=np.array([e['direction'] for e in events]),
             join_nb_fm3=np.array([e['state']['nB'] for e in events]), join_p_mev=np.array([e['state']['P'] for e in events]),
             join_eps_mev=np.array([e['state']['eps'] for e in events]), meta_json=json.dumps(meta), **{'Y_' + k: v for k, v in Y.items()})
    np.savetxt(str(out) + '.dat', np.c_[NB, EPS, PP], fmt='%.14e', header=f'{name} (version 2): nB [fm^-3]  eps [MeV fm^-3]  P [MeV fm^-3]; {len(n_bps)} BPS rows, {len(nbr)} bridge rows, {len(nb)} core rows')
    meta['sha256'] = {f: sha(str(out) + f) for f in ('.npz', '.dat')}
    json.dump(meta, open(str(out) + '.json', 'w'), indent=1)
    print(f"{name}: {len(NB)} rows ({len(n_bps)} BPS + {len(nbr)} bridge + {len(nb)} core to {nb[-1]:.2f} fm^-3); events: "
          + (', '.join(f"{e['species']} {e['direction']} {e['state']['nB']:.6f}" for e in events) or 'none'))
    print('   checks: ' + ', '.join(f"{k} {v:.2e}" if isinstance(v, float) else f"{k} {v}" for k, v in checks.items()))
