#!/usr/bin/env python3
"""Gate R1 of the hot RMF-NL code (Opus 5.5, 2026-12-03): the RMF-NL equations of hot_rmfnl.py at T = 0 (ColdModel) must give
back the cold RMF-NL table of the paper, rmfnl_theta8fid_fg2r_corrected_crust.npz (12002 core rows, nB 0.0075-1.42975
fm^-3; Newton residual <= 1e-14; eps and P after the FG2-R inactive-lepton correction). Compared at every row: eps, P (Gibbs
P = mu_n nB - eps; the direct form is checked against it) and mu_e. Pass: max |relative difference| <= 1e-9 in eps and P.
Second part: the finite-T path (HotModel, neutrino-free isotherms) approaches ColdModel as T -> 0 (differences ~ T^2) at
five densities (the table rows nearest to 0.04, 0.16, 0.3, 0.6, 1.0 fm^-3).
usage: python3 check_cold_rmfnl.py > results/R1_cold_regression.txt"""
import json, math, pathlib, sys, time
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hot_rmfnl as H  # noqa: E402

t0 = time.time()
M = H.letter_rmfnl()
z = np.load(H.COLD_TABLE, allow_pickle=False)
nb, eps_t, p_t, mue_t = z['nb_fm3'], z['eps_mev'], z['p_mev'], z['mu_e_fm_inv'] * H.HBARC_FAST
C = H.ColdModel(M)
print(f'model {M.name}: m_N {M.mn:.10f} MeV, m_s {M.ms:.6f}, m_w {M.mw:.6f}, m_r {M.mr:.6f}, g {M.gs} {M.gw} {M.gr}, kappa {M.kappa:.8f} MeV, '
      f'lambda0 {M.lam0}, zeta {M.zeta}, Lambda_w {M.Lw}, m_e {M.m_e:.10f}, m_mu {M.m_mu:.10f}, hbar c {M.hbarc}')
st = C.start(float(nb[0]))
rows, keep = [], {}
targets = (0.04, 0.16, 0.3, 0.6, 1.0)
near = {int(np.argmin(np.abs(nb - t))) for t in targets}
for i, n in enumerate(nb):
    st = C.solve(float(n), st['y'])
    if st['resid'] > 1e-11:
        st2 = C.start(float(n))
        st = st2 if st2['resid'] < st['resid'] else st
    rows.append((st['eps'], st['P'], st['P_direct'], st['mu_e'], st['resid'], st['Y_mu']))
    if i in near:
        keep[i] = st
R = np.array(rows)
de = R[:, 0] / eps_t - 1; dp = R[:, 1] / p_t - 1; dpd = R[:, 2] / R[:, 1] - 1; dmu = R[:, 3] - mue_t
imu = int(np.argmax(R[:, 5] > 0))
out = dict(rows=int(len(nb)), nb_range=[float(nb[0]), float(nb[-1])], max_solver_residual=float(R[:, 4].max()),
           max_abs_rel_eps=float(np.max(np.abs(de))), max_abs_rel_P=float(np.max(np.abs(dp))), max_abs_dmu_e_MeV=float(np.max(np.abs(dmu))),
           max_abs_rel_direct_vs_gibbs=float(np.max(np.abs(dpd))), worst_P_row=dict(nB=float(nb[np.argmax(np.abs(dp))]), rel=float(dp[np.argmax(np.abs(dp))])),
           muon_onset_nB_ours=float(nb[imu]), muon_onset_nB_table=float(z['nb_muon']))
for k, v in out.items():
    print(f'{k}: {v}')
# finite-T path -> T = 0
print('\nHotModel (neutrino-free isotherm) minus ColdModel, relative, as T -> 0:')
tl = []
for i in sorted(keep):                     # table rows nearest to 0.04, 0.16, 0.3, 0.6, 1.0 fm^-3 (cold states from the chain)
    cs = keep[i]; n = cs['nB']
    line = [f'nB {n:4.2f}:']
    for T in (1.0, 0.3, 0.1):
        hm = H.HotModel(M, 'free', None, T_fixed=T)
        hs = hm.solve(n, hm.guess_from_cold(cs, T0=T))
        line.append(f'T {T:4.2f} MeV dP {hs["P"] / cs["P"] - 1:+.3e} deps {hs["eps"] / cs["eps"] - 1:+.3e} (resid {hs["resid"]:.1e}, '
                    f'Gibbs-direct {hs["P_gibbs"] / hs["P"] - 1:+.1e})')
        tl.append(dict(nB=n, T=T, dP=hs['P'] / cs['P'] - 1, deps=hs['eps'] / cs['eps'] - 1, resid=hs['resid'], gibbs=hs['P_gibbs'] / hs['P'] - 1))
    print('  '.join(line))
ok = out['max_abs_rel_eps'] <= 1e-9 and out['max_abs_rel_P'] <= 1e-9 and out['max_solver_residual'] < 1e-11
out['finite_T_limit'] = tl
out['PASS'] = bool(ok)
out['seconds'] = time.time() - t0
json.dump(out, open(HERE / 'results' / 'R1_cold_regression.json', 'w'), indent=1)
print(f'\nRESULT R1: {"PASS" if ok else "FAIL"} ({out["seconds"]:.0f} s)')
