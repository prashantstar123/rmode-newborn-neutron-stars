#!/usr/bin/env python3
"""Hot envelope for the hot RMF-NL and APR4 snapshot tables (Opus 5.5, 2026-12-03). NEW file.

The envelope of the hot DD2 stars of the paper (../dd2_hot/build_hot_env.py, version 2): below the junction the
nucleons and nuclei come from HS(DD2) (nuclear statistical equilibrium) and the leptons and photons are added exactly as in
the core (e, mu with antiparticles, trapped nu_e and nu_mu or none, beta equilibrium, entropy per baryon and lepton
fractions of the snapshot). These envelope rows depend only on the snapshot, not on the core model, so they are taken
unscaled from inputs/DD2_N_emu_<S>_he.json (written by ../dd2_hot/build_hot_env.py when the paper's tables were built; the
HS(DD2) sha256 is recorded there; ../rebuild_all.sh writes the same files to ../dd2_hot/results/).
For DD2 the accepted tables take the core over at n_J = 0.220 (S1, S2) and 0.200 fm^-3 (S3), where HS(DD2) is uniform DD2
matter. For RMF-NL and APR4 a splice there is impossible: at 0.18-0.22 fm^-3 their energy per baryon differs from DD2 by up to
~1%, more than a first-law bridge over that short range can absorb (no convex bridge exists). So the cold tables' recipe is used with the hot envelope in place of the crust of Baym et al.: the
HS(DD2) envelope up to n_a = its last node below 0.005728 fm^-3, the first-law bridge (cubic Hermite eps(n_B) with end slopes
h = (eps + P)/n_B, P = n_B d eps/d n_B - eps; convex exponential if the cubic is not convex; 2048 rows linear in n_B, as
build_hot.py) to the model's own core table from 0.04 fm^-3. Along an isentrope with fixed lepton fractions d eps/d n_B = h, so
eps, P and h are continuous at both ends. Above 0.04 fm^-3 the matter is the model's uniform matter (no nuclei), as for the cold
stars of the paper.
Joins: one bookkeeping join at the core row nearest 0.11946843 fm^-3 (the density of the hot DD2 production tables' dummy join),
plus for APR4 the LDP-HDP pair ('pi0'). Version-2 layout indices as build_hot_env.py.
Regression / diagnostic: MODEL DD2 builds the same construction on the hot DD2 core (../dd2_hot/tables/DD2_N_emu_<S>.npz,
built by ../dd2_hot/build_hot.py), written to regression/, to compare with ../paper_tables/DD2_N_emu_<S>_he_dj.npz (nuclei from HS(DD2) up to 0.16 fm^-3): the size
of the envelope approximation that the RMF-NL and APR4 tables carry.
usage: build_hot_env_nl_apr.py MODEL SNAP      MODEL in RMFNL, APR4, DD2"""
import sys, json, math, time, hashlib, pathlib, datetime
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq
HERE = pathlib.Path(__file__).resolve().parent
HOT = HERE.parent / 'dd2_hot'
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
N_DUMMY = 0.11946843
N_ENV_MAX = 0.005728          # envelope up to here (the cold tables' last crust density)
N_BRIDGE = 2048
X_FREE = 1e-4


def bridge(n0, e0, p0, n1, e1, p1, nrows):
    """First-law bridge between two rows (as build_hot.py): returns rows, form, checks."""
    mu0, mu1 = (e0 + p0) / n0, (e1 + p1) / n1
    spl = CubicHermiteSpline([n0, n1], [e0, e1], [mu0, mu1])
    na = np.linspace(n0, n1, 20001); pa = na * spl(na, 1) - spl(na); c2 = na * spl(na, 2) / spl(na, 1)
    form = 'cubic Hermite eps(nB), end slopes (eps + P)/nB'
    E, D1, D2 = spl, (lambda n: spl(n, 1)), (lambda n: spl(n, 2))
    if not (np.all(np.diff(pa) > 0) and c2.min() > 0 and c2.max() <= 1):
        Dn = n1 - n0
        R = (e1 - e0 - mu0 * Dn) / ((mu1 - mu0) * Dn)
        if not 0.0 < R < 1.0:
            raise SystemExit(f'no convex first-law bridge (R = {R})')
        g = lambda u: (np.expm1(u) - u) / (u * np.expm1(u)) - R
        u = 0.0 if abs(R - 0.5) < 1e-12 else brentq(g, 1e-9, 200.0) if R < 0.5 else brentq(g, -200.0, -1e-9)
        lam = u / Dn; C = (mu1 - mu0) / (lam * np.expm1(u))
        E = lambda n: e0 + mu0 * (n - n0) + C * (np.expm1(lam * (n - n0)) - lam * (n - n0))
        D1 = lambda n: mu0 + C * lam * np.expm1(lam * (n - n0))
        D2 = lambda n: C * lam * lam * np.exp(lam * (n - n0))
        assert abs(E(n1) / e1 - 1) < 1e-12 and abs(D1(n1) / mu1 - 1) < 1e-12
        pa = na * D1(na) - E(na); c2 = na * D2(na) / D1(na)
        form = f'convex exponential, C {C:.6e}, lam {lam:.6e} fm^3, R {R:.6f}'
    nb = np.linspace(n0, n1, nrows + 2)[1:-1]
    eb = E(nb); pb = nb * D1(nb) - eb
    chk = dict(form=form, eps_increasing=bool(np.all(np.diff(E(na)) > 0)), P_increasing=bool(np.all(np.diff(pa) > 0)),
               min_cs2=float(c2.min()), max_cs2=float(c2.max()), causal=bool(c2.min() > 0 and c2.max() <= 1))
    return nb, eb, pb, chk, (E, D1, D2)


def main():
    model, sname = sys.argv[1], sys.argv[2]
    t0 = time.time()
    envj = json.load(open(HERE / 'inputs' / f'DD2_N_emu_{sname}_he.json'))
    env = sorted(envj['envelope'], key=lambda r: r['nB'])
    n_J = float(envj['meta']['envelope']['junction_nB'])
    nbE = np.array([r['nB'] for r in env]); eE = np.array([r['eps'] for r in env]); pE = np.array([r['P'] for r in env])
    nuc = np.array([(r['Xh'] > X_FREE) or (r['Xa'] > X_FREE) for r in env])
    i_a = int(np.flatnonzero(nbE <= N_ENV_MAX * (1 + 1e-12)).max())
    i_last_nuc = int(np.flatnonzero(nuc).max())
    n_a, e_a, p_a = float(nbE[i_a]), float(eE[i_a]), float(pE[i_a])
    if model == 'DD2':
        core_f = HOT / 'tables' / f'DD2_N_emu_{sname}.npz'
    else:
        core_f = HERE / 'tables' / f'{model}_emu_{sname}.npz'
    z = np.load(core_f, allow_pickle=True)
    ic = int(z['i_core_start'])
    nc, ec, pc = z['nb_fm3'][ic:], z['eps_mev'][ic:], z['p_mev'][ic:]
    ib = 0
    n_b, e_b, p_b = float(nc[0]), float(ec[0]), float(pc[0])
    assert abs(n_b - 0.04) < 1e-9, n_b
    nbr, ebr, pbr, bchk, F = bridge(n_a, e_a, p_a, n_b, e_b, p_b, N_BRIDGE)
    NB = np.r_[nbE[:i_a + 1], nbr, nc[ib:]]; EPS = np.r_[eE[:i_a + 1], ebr, ec[ib:]]; PP = np.r_[pE[:i_a + 1], pbr, pc[ib:]]
    # the model difference the bridge absorbs: HS(DD2) envelope (uniform DD2 matter) interpolated to n_b vs the core row
    kk = np.argsort(np.abs(np.log(nbE / n_b)))[:4]; kk.sort()
    Pj = math.exp(np.polyval(np.polyfit(np.log(nbE[kk]), np.log(pE[kk]), 3), math.log(n_b)))
    hj = np.polyval(np.polyfit(np.log(nbE[kk]), (eE[kk] + pE[kk]) / nbE[kk], 3), math.log(n_b))
    # Gamma on each side of the two bridge ends (rows on either side)
    iA = i_a; iB = i_a + 1 + len(nbr)
    G = lambda i, j: float((NB[i] + NB[j]) / (PP[i] + PP[j]) * (PP[j] - PP[i]) / (NB[j] - NB[i]))
    gam = dict(n_a=dict(below=G(iA - 1, iA), above=G(iA, iA + 1)), n_b=dict(below=G(iB - 1, iB), above=G(iB, iB + 1)))
    joins_sp, joins_dir, joins_n, joins_p, joins_e = ['none'], ['dummy'], [], [], []
    idum = i_a + 1 + len(nbr) + int(np.argmin(np.abs(nc - N_DUMMY)))
    joins_n.append(float(NB[idum])); joins_p.append(float(PP[idum])); joins_e.append(float(EPS[idum]))
    if model == 'APR4':
        for sp, di, n_, p_, e_ in zip(z['join_species'], z['join_direction'], z['join_nb_fm3'], z['join_p_mev'], z['join_eps_mev']):
            joins_sp.append(str(sp)); joins_dir.append(str(di)); joins_n.append(float(n_)); joins_p.append(float(p_)); joins_e.append(float(e_))
    cs2 = np.gradient(PP, EPS)
    ok_inc = bool(np.all(np.diff(NB) > 0) and np.all(np.diff(EPS) > 0) and np.all(np.diff(PP) >= 0))
    fl_env = np.gradient(eE[:i_a + 1], nbE[:i_a + 1]) / ((eE[:i_a + 1] + pE[:i_a + 1]) / nbE[:i_a + 1]) - 1
    meta_core = json.loads(str(z['meta_json']))
    acaus = meta_core.get('checks', {}).get('acausal_from_nB')
    checks = dict(envelope_rows=int(i_a + 1), n_a=n_a, last_nuclei_node_nB_in_HSDD2=float(nbE[i_last_nuc]), n_b=n_b, bridge_rows=int(len(nbr)),
                  bridge=bchk, model_vs_HSDD2_envelope_at_n_b=dict(P_core_over_P_env=p_b / Pj, h_core_over_h_env=((e_b + p_b) / n_b) / hj, note='HS(DD2) at 0.04 has nuclei'),
                  gamma_at_bridge_ends=gam, increasing=ok_inc, max_cs2_below_core_acausal_onset=float(cs2[NB < (acaus or 9.9)].max()),
                  acausal_from_nB=acaus, max_first_law_violation_envelope_interior=float(np.max(np.abs(fl_env[2:-2]))),
                  dummy_join_nB=float(NB[idum]))
    name = f'{model}_emu_{sname}_he_dj' if model != 'DD2' else f'DD2_N_emu_{sname}_he_dj_bridge'
    outdir = HERE / ('tables' if model != 'DD2' else 'regression'); outdir.mkdir(exist_ok=True)
    i_b = int(np.searchsorted(NB, 0.005728)); i_c = int(np.searchsorted(NB, 0.04))
    meta = dict(name=name, version='2-hot-envelope', model=meta_core.get('model', model), snapshot=meta_core.get('snapshot', sname),
                envelope=dict(source='HS(DD2) hadrons + nuclei with our leptons and photons, rows of inputs/DD2_N_emu_%s_he.json (unscaled)' % sname,
                              source_sha256=sha(HERE / 'inputs' / f'DD2_N_emu_{sname}_he.json'), hsdd2_h5_bz2_sha256=envj['meta']['envelope']['h5_sha256'],
                              nature='common prescribed hot envelope below 0.005728 fm^-3 (in place of the crust of Baym et al. of the cold tables); first-law bridge to the core at 0.04 fm^-3'),
                core_source=str(core_f.relative_to(HERE.parent)), core_sha256=sha(core_f), checks=checks, seconds=time.time() - t0,
                built_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                sources={'build_hot_env_nl_apr.py': sha(__file__)})
    np.savez(outdir / f'{name}.npz', nb_fm3=NB, eps_mev=EPS, p_mev=PP, i_bridge_start=i_b, i_core_start=i_c, core_nb_fm3=NB[i_c:],
             join_species=np.array(joins_sp), join_direction=np.array(joins_dir), join_nb_fm3=np.array(joins_n), join_p_mev=np.array(joins_p),
             join_eps_mev=np.array(joins_e), meta_json=json.dumps(meta, default=float),
             env_T_mev=np.array([r['T'] for r in env[:i_a + 1]]), env_Ye=np.array([r['Ye'] for r in env[:i_a + 1]]),
             env_Ynu=np.array([r['Ynu'] for r in env[:i_a + 1]]), env_Xh=np.array([r['Xh'] for r in env[:i_a + 1]]))
    meta['sha256'] = sha(outdir / f'{name}.npz')
    json.dump(meta, open(outdir / f'{name}.json', 'w'), indent=1, default=float)
    print(f'{name}: {len(NB)} rows ({i_a + 1} envelope to n_a {n_a:.4f}, {len(nbr)} bridge to n_b {n_b:.4f}, {len(nc) - ib} core); '
          f'checks {json.dumps(checks, default=float)}', flush=True)


if __name__ == '__main__':
    main()
