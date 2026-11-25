#!/usr/bin/env python3
"""Hot snapshot tables with a HOT envelope (Opus 5.5, 2026-11-06). NEW file.
Below the junction density the isentrope is built from HS(DD2) (Hempel & Schaffner-Bielich; nuclei in nuclear statistical
equilibrium, DD2 nucleons, e+-, photons; stellarcollapse.org HDF5): at every table density node, (Y_e, T) are solved from
  trapped (S1, S2): Y_e + Y_nue = Y_L and s_table + s_nue + s_numu = s, with mu_nue = munu_table (beta equilibrium) and
                    thermal nu_mu pairs (mu_numu = 0, no muons below the junction), as in the core model
  free (S3):        munu_table = 0 and s_table = s
(bicubic splines in (Y_e, log T) at the node). Energy in our convention: eps = n_B (m_u c^2 + m_e Y_e + e_table) + eps_nu (the
table's zero point, measured in compare_hsdd2_h5.py: offset m_u c^2 + m_e Y_e). Above the junction (n_B = 0.115207 fm^-3, the
existing bookkeeping-join row, where HS(DD2) is uniform DD2 matter and agrees with our core to <= 7e-5) the rows are the
validated hot core table. Continuity at the junction is imposed by a constant factor on the envelope pressure and a constant
shift of its energy per baryon (both reported; expected ~1e-4). No interpolated bridge and no cold crust remain.
VERSION 2 (same day): only the HADRONIC part (nucleons + nuclei) is taken from HS(DD2): P_h = P_table - P_e+-(T, Y_q n_B) - P_gamma,
likewise s_h and eps_h (table zero point m_u c^2 + m_e Y_q), mu_n - mu_p = mu_e(table) - munu(table). The leptons are then added
exactly as in the core model: e+- and mu+- (charge neutrality Y_q = Y_e + Y_mu), and for trapped snapshots nu_e (Y_Le fixed) and
nu_mu (Y_Lmu = 0), all in beta equilibrium; photons. The junction is a core row at n_B ~ 0.20 fm^-3 (heavy nuclei absent there);
the envelope there is interpolated (cubic in log n_B) from the four nearest uniform-matter nodes.
usage: build_hot_env.py SNAP [MODEL]   (S1, S2, S3; MODEL N (default), NY, NYD: the core table DD2_<MODEL>_emu_<SNAP>_dj; 2026-11-07,
       the hyperon / Delta tables take the same HS(DD2) hadronic envelope; their heavy-baryon fraction at the junction is reported)"""
import os, sys, json, math, pathlib, hashlib, datetime
import numpy as np, h5py
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import root
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hot_ddrmf import fd, PI2  # noqa: E402
from build_hot import SNAPS     # noqa: E402
snap = sys.argv[1]; S = SNAPS[snap]; MODEL = sys.argv[2] if len(sys.argv) > 2 else 'N'
H5 = pathlib.Path(os.environ.get('HSDD2_H5', HERE / 'hsdd2' / 'hsdd2.h5'))     # get_hsdd2.sh
MU_G = 1.66053906660e-24; MU_MEV = 931.49410242; ME = 0.51099895; DYN = 1.602176634e33; MEV_ERG = 1.602176634e-6; HC3 = 197.3269804 ** 3
f = h5py.File(H5, 'r')
lr, lt, ye = f['logrho'][:], f['logtemp'][:], f['ye'][:]
A = {k: f[k][:] for k in ('logpress', 'logenergy', 'entropy', 'munu', 'mu_e', 'Xh', 'Xa')}; shift = float(f['energy_shift'][0])
core = np.load(HERE / 'tables' / f'DD2_{MODEL}_emu_{snap}_dj.npz', allow_pickle=True)
N_JOIN = float(core['join_nb_fm3'][0])                       # 0.115207 fm^-3
nb_nodes = 10 ** lr / MU_G / 1e39
sel = np.flatnonzero((nb_nodes >= 1e-11) & (nb_nodes < N_JOIN * 0.999))


from scipy.optimize import brentq as _bq
from hot_ddrmf import specs as _specs
_M = _specs.dd2(muons=True)
MMU = _M.m_mu
N_JOIN_TARGET = 0.20


def nu_for(m, target, T, g):
    kf = (6 * PI2 * abs(target) / g) ** (1 / 3)
    lo, hi = -abs(m) - 60 * T - 60.0, math.hypot(kf, m) + 60 * T + 60.0
    return _bq(lambda mu: fd(m, mu, T, g)[0] - target, lo, hi, xtol=1e-12, rtol=1e-15)


def state_at(ir, guess):
    """Equilibrium state on the isentrope at table node ir (exact node density)."""
    nb = nb_nodes[ir]; n = nb * HC3
    sp = {k: RectBivariateSpline(ye, lt, A[k][:, :, ir], kx=3, ky=3) for k in ('logpress', 'logenergy', 'entropy', 'munu', 'mu_e')}
    ev = lambda k, y, l: float(sp[k](y, l)[0, 0])
    def had(y, l):
        T = 10 ** l
        Et = fd(ME, nu_for(ME, y * n, T, 2), T, 2)                    # the table's own e+- (n_e = Y_q n_B)
        eg, pg, sg = PI2 / 15 * T ** 4, PI2 / 45 * T ** 4, 4 * PI2 / 45 * T ** 3
        P_h = 10 ** ev('logpress', y, l) / DYN - (Et[3] + pg) / HC3
        e_h = nb * (MU_MEV + ME * y + (10 ** ev('logenergy', y, l) - shift) * MU_G / MEV_ERG) - (Et[2] + eg) / HC3
        s_h = ev('entropy', y, l) - (Et[4] + sg) / n
        dmu = ev('mu_e', y, l) - ev('munu', y, l)                     # mu_n - mu_p
        return T, P_h, e_h, s_h, dmu
    def leptons(T, dmu, mue, mnumu):
        mnue = (mue - dmu) if S['mode'] == 'trapped' else 0.0
        mumu = (dmu + mnumu) if S['mode'] == 'trapped' else mue
        E = fd(ME, mue, T, 2); Mu = fd(MMU, mumu, T, 2)
        if S['mode'] == 'trapped':
            Ve, Vm = fd(0.0, mnue, T, 1), fd(0.0, mnumu, T, 1)
        else:
            Ve = Vm = np.zeros(5)
        eg, pg, sg = PI2 / 15 * T ** 4, PI2 / 45 * T ** 4, 4 * PI2 / 45 * T ** 3
        return E, Mu, Ve, Vm, (eg, pg, sg)
    def res(v):
        if S['mode'] == 'trapped':
            y, l, mue, mnumu = v
        else:
            (y, l), mnumu = v, 0.0
        T, P_h, e_h, s_h, dmu = had(y, l)
        if S['mode'] != 'trapped':
            mue = dmu                                                 # beta equilibrium, mu_nu = 0
        E, Mu, Ve, Vm, g = leptons(T, dmu, mue, mnumu)
        r = [(y * n - E[0] - Mu[0]) / n, s_h + (E[4] + Mu[4] + Ve[4] + Vm[4] + g[2]) / n - S['s']]
        if S['mode'] == 'trapped':
            r += [(E[0] + Ve[0]) / n - S['YLe'], (Mu[0] + Vm[0]) / n]
        return r
    best = None
    for g0 in guess:
        try:
            sol = root(res, g0, method='hybr', options=dict(xtol=1e-12))
        except Exception:
            continue
        y, l = sol.x[0], sol.x[1]
        if not (ye[0] <= y <= ye[-1] and lt[0] <= l <= lt[-1]):
            continue
        r_ = float(np.max(np.abs(res(sol.x))))
        if best is None or r_ < best[0]:
            best = (r_, sol.x)
        if r_ < 1e-10:
            break
    if best is None or best[0] > 1e-8:
        return None
    v = best[1]
    y, l = v[0], v[1]; mue, mnumu = (v[2], v[3]) if S['mode'] == 'trapped' else (None, 0.0)
    T, P_h, e_h, s_h, dmu = had(y, l)
    if mue is None:
        mue = dmu
    E, Mu, Ve, Vm, g = leptons(T, dmu, mue, mnumu)
    P = P_h + (E[3] + Mu[3] + Ve[3] + Vm[3] + g[1]) / HC3
    eps = e_h + (E[2] + Mu[2] + Ve[2] + Vm[2] + g[0]) / HC3
    i_y, i_t = int(np.argmin(abs(ye - y))), int(np.argmin(abs(lt - l)))
    return dict(nB=nb, T=T, Yq=y, Ye=E[0] / n, Ymu=Mu[0] / n, Ynu=Ve[0] / n, P=P, eps=eps, resid=best[0], x=v,
                Xh=float(A['Xh'][i_y, i_t, ir]), Xa=float(A['Xa'][i_y, i_t, ir]))


sel = np.flatnonzero((nb_nodes >= 1e-11) & (nb_nodes < 0.30))
rows, last = [], None
for ir in sel:
    starts = ([last] if last is not None else []) + ([np.array([y0, l0, 80.0, 0.0]) for y0 in (0.3, 0.4, 0.2, 0.1) for l0 in (-1.0, 0.0, -1.5, 0.5, 1.0)]
              if S['mode'] == 'trapped' else [np.array([y0, l0]) for y0 in (0.3, 0.2, 0.1, 0.05, 0.4) for l0 in (-1.0, 0.0, -1.5, 0.5, 1.0)])
    st = state_at(ir, starts)
    if st is None:
        rows.append(dict(nB=nb_nodes[ir], failed=True)); continue
    last = st['x']; st = {k: v for k, v in st.items() if k != 'x'}; rows.append(st)
ok = [r for r in rows if not r.get('failed')]
nfail = len(rows) - len(ok)
env_nb = np.array([r['nB'] for r in ok]); env_P = np.array([r['P'] for r in ok]); env_e = np.array([r['eps'] for r in ok])
nbc, ec, pc_ = core['nb_fm3'], core['eps_mev'], core['p_mev']
i0c = int(core['i_core_start'])
for target in (0.20, 0.22, 0.24, 0.26, 0.28):                  # lowest junction whose 4 interpolation nodes are free of nuclei
    ij = i0c + int(np.argmin(np.abs(nbc[i0c:] - target)))
    N_J = float(nbc[ij])
    kk = np.argsort(np.abs(np.log(env_nb / N_J)))[:4]; kk.sort()
    if all(ok[i]['Xh'] < 1e-4 and ok[i]['Xa'] < 1e-4 for i in kk):
        break
else:
    raise SystemExit('no nucleus-free junction below 0.28 fm^-3')
cP = np.polyfit(np.log(env_nb[kk]), np.log(env_P[kk]), 3); cE = np.polyfit(np.log(env_nb[kk]), env_e[kk] / env_nb[kk], 3)
Pj, ej = math.exp(np.polyval(cP, math.log(N_J))), N_J * np.polyval(cE, math.log(N_J))
fP = pc_[ij] / Pj; dE = ec[ij] / N_J - ej / N_J
below = env_nb < N_J
env_nb, env_P, env_e = env_nb[below], env_P[below] * fP, env_e[below] + env_nb[below] * dE
NB = np.r_[env_nb, nbc[ij:]]; EPS = np.r_[env_e, ec[ij:]]; PP = np.r_[env_P, pc_[ij:]]
cs2 = np.gradient(PP, EPS)
fl = np.gradient(EPS, NB) / ((EPS + PP) / NB) - 1
nenv = len(env_nb)
okb = [r for r in ok if r['nB'] < N_J]
checks = dict(envelope_nodes=nenv, failed_nodes=nfail, max_root_resid=max(r['resid'] for r in ok), junction_nB=N_J, junction_P_factor=fP,
              junction_eps_shift_MeV_per_baryon=dE, increasing=bool(np.all(np.diff(NB) > 0) and np.all(np.diff(EPS) > 0) and np.all(np.diff(PP) > 0)),
              min_cs2=float(cs2.min()), max_cs2=float(cs2.max()), causal=bool(cs2.max() <= 1),
              max_first_law_violation_envelope=float(np.max(np.abs(fl[2:nenv - 2]))),
              T_range_envelope_MeV=[float(min(r['T'] for r in okb)), float(max(r['T'] for r in okb))],
              Ye_range_envelope=[float(min(r['Ye'] for r in okb)), float(max(r['Ye'] for r in okb))],
              heavy_nuclei_up_to_nB=float(max((r['nB'] for r in okb if r['Xh'] > 1e-3), default=0.0)))
d = {}
d['join_species'] = np.array(['none']); d['join_direction'] = np.array(['dummy'])
d['join_nb_fm3'] = np.array([N_J]); d['join_p_mev'] = np.array([float(pc_[ij])]); d['join_eps_mev'] = np.array([float(ec[ij])])
# version-2 layout: 'crust' = envelope rows below 0.005728, 'bridge' = envelope rows to 0.04, 'core' = the rest; same dummy join
i_b = int(np.searchsorted(NB, 0.005728)); i_c = int(np.searchsorted(NB, 0.04))
name = f'DD2_{MODEL}_emu_{snap}_he'
meta = dict(name=name, version='2-hot-envelope', snapshot=dict(sname=snap, **S), envelope=dict(source='HS(DD2) stellarcollapse.org HDF5', h5_sha256=open(HERE / 'results' / 'hsdd2.h5.bz2.sha256').read().split()[0],
            junction_nB=N_J, rows=nenv), core_source=f'tables/DD2_{MODEL}_emu_{snap}_dj.npz', checks=checks,
            built_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
np.savez(HERE / 'tables' / f'{name}.npz', nb_fm3=NB, eps_mev=EPS, p_mev=PP, i_bridge_start=i_b, i_core_start=i_c, core_nb_fm3=NB[i_c:], meta_json=json.dumps(meta), **d,
         env_T_mev=np.array([r['T'] for r in ok]), env_Ye=np.array([r['Ye'] for r in ok]), env_Ynu=np.array([r['Ynu'] for r in ok]), env_Xh=np.array([r['Xh'] for r in ok]))
json.dump(dict(meta=meta, envelope=ok), open(HERE / 'results' / f'{name}.json', 'w'), indent=1)
print(name, json.dumps(checks), flush=True)
