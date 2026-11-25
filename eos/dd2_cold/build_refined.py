#!/usr/bin/env python3
"""Event-refined tables (Opus 5.5, 2026-10-13): the version-2 states plus graded native rows around every species event.

Why: at T = 0 a fermion species appears with a population ~ (n - n_event)^(3/2), so d eps/dP is continuous at the event
but has a square-root cusp on the populated side. Rows on a uniform grid cannot represent it: a table reader
(log-log PCHIP per segment) then has d eps/dP wrong by up to 2e-2 in the first rows above the Delta- onset, and an
unusable second derivative next to every event. The event row inserted between two
grid rows also leaves one short interval, which degrades the PCHIP slopes on both sides.

What: around each event at n_e, on both sides, the uniform rows closer than about 2.5e-4 fm^-3 are replaced by native
states at n_e +- D q^-k, k = 0 ... K, with q = 2^(1/4), from D (the distance of the first uniform row beyond 2.5e-4, so that
the graded set ends ON a uniform row) down to 1e-10 fm^-3. Each new row is an equilibrium state solved by ddrmf.py exactly
like the other rows. No existing state is changed; the events, crust and metadata are those of the version-2 table.

usage: build_refined.py NAME [NAME ...]   reads tables/NAME.npz, writes tables_refined/NAME.npz, .dat and .json"""
import sys, json, hashlib, pathlib, datetime
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import specs
from ddrmf import fractions

Q, DMIN, DNEAR = 2.0 ** 0.25, 1e-10, 2.5e-4
KW = dict(N=dict(), NY=dict(hyperons=True), NYD=dict(hyperons=True, delta=True), ND=dict(delta=True))
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
(HERE / 'tables_refined').mkdir(exist_ok=True)
for name in sys.argv[1:]:
    z = np.load(HERE / 'tables' / f'{name}.npz', allow_pickle=True)
    meta = json.loads(str(z['meta_json']))
    model = specs.dd2(muons=name.endswith('_emu'), **KW[name.replace('_emu', '').split('_')[1]])
    assert model.name == meta['model']
    nbc = z['core_nb_fm3']
    Y = np.c_[z['core_sigma_mev'], z['core_omega_mev'], z['core_rho_mev'], z['core_phi_mev'], z['core_mu_n_mev'] - z['core_SigmaR_mev'], z['core_mu_e_mev']]
    ev = sorted(float(x) for x in z['join_nb_fm3'])
    drop = np.zeros(len(nbc), bool)
    new_n = []
    for ne in ev:
        ie = int(np.argmin(np.abs(nbc - ne)))
        assert abs(nbc[ie] - ne) < 1e-11
        for sgn in (-1, 1):
            j = ie + sgn
            while 0 < j < len(nbc) - 1 and abs(nbc[j] - ne) < DNEAR:        # first uniform row at least DNEAR away
                drop[j] = True
                j += sgn
            D = abs(nbc[j] - ne)
            k = 1
            while D * Q ** -k > DMIN:
                new_n.append(ne + sgn * D * Q ** -k)
                k += 1
    keep = ~drop
    states = []
    for n in sorted(new_n):
        i = min(max(int(np.searchsorted(nbc, n)) - 1, 0), len(nbc) - 1)
        st = model.solve(float(n), Y[i])
        assert st['resid'] < 1e-10, (n, st['resid'])
        states.append(st)
    sp = [b.name for b in model.baryons] + ['e'] + (['mu'] if model.muons else [])
    core = dict(nb=np.r_[nbc[keep], [s['nB'] for s in states]])
    o = np.argsort(core['nb'])
    def merged(old, new): return np.r_[old[keep], new][o]
    nb = core['nb'][o]
    assert np.all(np.diff(nb) > 0)
    i0 = int(z['i_core_start'])
    eps = merged(z['eps_mev'][i0:], [s['eps'] for s in states]); P = merged(z['p_mev'][i0:], [s['P'] for s in states])
    mun = merged(z['core_mu_n_mev'], [s['mu_n'] for s in states])
    assert np.all(np.diff(eps) > 0) and np.all(np.diff(P) > 0)
    NB, EPS, PP = np.r_[z['nb_fm3'][:i0], nb], np.r_[z['eps_mev'][:i0], eps], np.r_[z['p_mev'][:i0], P]
    meta = dict(meta, refined=dict(q=Q, smallest_distance=DMIN, rows_added=len(states), uniform_rows_replaced=int(drop.sum()), source_table_sha256=sha(HERE / 'tables' / f'{name}.npz'),
                                   script_sha256=sha(HERE / 'build_refined.py'), built_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                                   max_solver_residual=float(max(s['resid'] for s in states)), max_gibbs_vs_direct=float(max(abs(s['P'] / s['P_direct'] - 1) for s in states))),
                core=dict(meta['core'], rows=int(len(nb))))
    out = HERE / 'tables_refined' / name
    np.savez(str(out) + '.npz', nb_fm3=NB, eps_mev=EPS, p_mev=PP, i_bridge_start=int(z['i_bridge_start']), i_core_start=i0, core_nb_fm3=nb, core_mu_n_mev=mun,
             core_mu_e_mev=merged(z['core_mu_e_mev'], [s['mu_e'] for s in states]), core_sigma_mev=merged(z['core_sigma_mev'], [s['sigma'] for s in states]),
             core_omega_mev=merged(z['core_omega_mev'], [s['omega'] for s in states]), core_rho_mev=merged(z['core_rho_mev'], [s['rho'] for s in states]),
             core_phi_mev=merged(z['core_phi_mev'], [s['phi'] for s in states]), core_SigmaR_mev=merged(z['core_SigmaR_mev'], [s['SR'] for s in states]),
             join_species=z['join_species'], join_direction=z['join_direction'], join_nb_fm3=z['join_nb_fm3'], join_p_mev=z['join_p_mev'], join_eps_mev=z['join_eps_mev'],
             meta_json=json.dumps(meta), **{'Y_' + k: merged(z['Y_' + k], [fractions(model, s)[k] for s in states]) for k in sp})
    np.savetxt(str(out) + '.dat', np.c_[NB, EPS, PP], fmt='%.14e', header=f'{name} (version 2, event-refined): nB [fm^-3]  eps [MeV fm^-3]  P [MeV fm^-3]')
    meta['sha256'] = {f: sha(str(out) + f) for f in ('.npz', '.dat')}
    json.dump(meta, open(str(out) + '.json', 'w'), indent=1)
    print(f"{name}: {len(ev)} events; {int(drop.sum())} uniform rows replaced by {len(states)} graded native rows; core rows {len(nbc)} -> {len(nb)}; "
          f"new rows: solver residual {meta['refined']['max_solver_residual']:.1e}, Gibbs vs direct {meta['refined']['max_gibbs_vs_direct']:.1e}; table increasing: True")
