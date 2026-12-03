#!/usr/bin/env python3
"""Gates A1-A3 of the hot APR code (Opus 5.5, 2026-12-03).
A1 (T = 0, published values): nuclear-matter properties of the APR Hamiltonian from hot_apr.nucleons against Schneider et al.
   (2019) Table II (their code, same Hamiltonian): n_sat 0.160, e_sat -16.00, K_sat 266.0, Q_sat -1054.1, e_sym 32.59,
   L_sym 58.47, K_sym -102.63, Q_sym 1216.8 MeV, P_SNM(4 n_sat) 133.2, P_PNM(4 n_sat) 167.43 MeV fm^-3, m*/m_n 0.698,
   Delta m*/m_n 0.211. Reported: how many equal the printed digits (difference below half a unit of the last digit); Q_sat is a third
   derivative that depends on the nucleon-mass convention at the 1 MeV level (qsat_probe.py).
   e_sym, L, K_sym, Q_sym from the delta^2 coefficient (1/2) d^2(E/A)/d delta^2 at delta = 0 (their Eq. 18); E_PNM - E_SNM
   is printed too.
A2 (thermodynamic consistency at finite T, uniform matter): P = n^2 d(F/n)/dn and s = -dF/dT by finite differences at fixed
   proton fraction, and the entropy formula (5 a tau/3 - nu n)/T against the Fermi-Dirac entropy integral, at T 5-50 MeV,
   n 0.05-1.0 fm^-3, y 0.1-0.5, in both phases.
A3 (cold beta-stable APR4): Maxwell construction between the LDP and HDP branches at T = 0 (equal P and mu_n, each phase
   charge neutral; APR 1998 found (0.204 fm^-3, x_p 0.073) and (0.237 fm^-3, x_p 0.057) with their own fits to the
   variational energies), and P(n), eps(n) against Read et al.'s piecewise-polytrope APR4 table used for the paper's cold
   APR4 stars (../paper_tables/APR4_PP.npz; n_B = rho/m_u there). Reported, not a pass/fail gate.
usage: python3 check_apr.py > results/A123_apr_checks.txt"""
import json, math, pathlib, sys, time
import numpy as np
from scipy.optimize import brentq
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hot_apr as A  # noqa: E402
t0 = time.time()
out = {}


# ------------------------------------------------------------------ A1
def EA(n, y):
    nn, npp = (1 - y) * n, y * n
    N = A.nucleons(nn, npp, 0.0, A.stable_phase(nn, npp))
    return N['H'] / n, N


def deriv(f, x, h, k):
    """k-th derivative by a 9-point central stencil."""
    c = {1: [3, -32, 168, -672, 0, 672, -168, 32, -3], 2: [-9, 128, -1008, 8064, -14350, 8064, -1008, 128, -9],
         3: [-7, 72, -338, 488, 0, -488, 338, -72, 7]}[k]
    d = {1: 840.0, 2: 5040.0, 3: 240.0}[k]
    return sum(ci * f(x + (j - 4) * h) for j, ci in enumerate(c)) / (d * h ** k)


nsat = brentq(lambda n: EA(n, 0.5)[1]['P'], 0.10, 0.20, xtol=1e-14)
esat = EA(nsat, 0.5)[0]
x = lambda n: n                                       # derivatives in n, then scaled
Ksat = 9 * nsat ** 2 * deriv(lambda n: EA(n, 0.5)[0], nsat, 2e-3, 2)
Qsat = 27 * nsat ** 3 * deriv(lambda n: EA(n, 0.5)[0], nsat, 2e-3, 3)


def Ssym(n):
    """(1/2) d^2 (E/A)/d delta^2 at delta = 0, delta = 1 - 2 y."""
    return 0.5 * deriv(lambda d: EA(n, (1 - d) / 2)[0], 0.0, 1e-2, 2)


esym = Ssym(nsat)
Lsym = 3 * nsat * deriv(Ssym, nsat, 2e-3, 1)
Ksym = 9 * nsat ** 2 * deriv(Ssym, nsat, 2e-3, 2)
Qsym = 27 * nsat ** 3 * deriv(Ssym, nsat, 2e-3, 3)
P4s = EA(4 * nsat, 0.5)[1]['P']; P4n = EA(4 * nsat, 0.0)[1]['P']
Ns = EA(nsat, 0.5)[1]; Np_ = EA(nsat, 0.0)[1]
mstar = (A.HBARC ** 2 / (2 * A.MN)) / Ns['a_n']
dmstar = ((A.HBARC ** 2 / 2) / Np_['a_n'] - (A.HBARC ** 2 / 2) / Np_['a_p']) / A.MN
diff = EA(nsat, 0.0)[0] - esat
ours = dict(nsat=nsat, esat=esat, Ksat=Ksat, Qsat=Qsat, esym=esym, Lsym=Lsym, Ksym=Ksym, Qsym=Qsym, P_SNM_4nsat=P4s, P_PNM_4nsat=P4n,
            mstar=mstar, dmstar=dmstar)
pub = dict(nsat=(0.160, 3), esat=(-16.00, 2), Ksat=(266.0, 1), Qsat=(-1054.1, 1), esym=(32.59, 2), Lsym=(58.47, 2), Ksym=(-102.63, 2),
           Qsym=(1216.8, 1), P_SNM_4nsat=(133.2, 1), P_PNM_4nsat=(167.43, 2), mstar=(0.698, 3), dmstar=(0.211, 3))
a1 = {}
print('A1  T = 0 nuclear-matter properties: ours vs Schneider et al. (2019) Table II')
for k, (v, dig) in pub.items():
    ok = abs(round(ours[k], dig) - v) < 0.5 * 10 ** (-dig) + 1e-12
    a1[k] = dict(ours=ours[k], published=v, ours_rounded=round(ours[k], dig), equal_to_printed_digits=bool(ok))
    print(f'   {k:12s} ours {ours[k]:+.6f}  rounded {round(ours[k], dig):+.{dig}f}  published {v:+.{dig}f}  {"OK" if ok else "DIFF"}')
print(f'   (E_PNM - E_SNM at n_sat = {diff:.4f} MeV; phase at 4 n_sat: SNM {A.stable_phase(2 * nsat, 2 * nsat)}, '
      f'PNM {A.stable_phase(4 * nsat, 0.0)})')
n_eq = sum(v['equal_to_printed_digits'] for v in a1.values())
out['A1'] = dict(values=a1, E_PNM_minus_E_SNM=diff, equal_to_printed_digits=f'{n_eq} of {len(a1)}')

# ------------------------------------------------------------------ A2
print('\nA2  thermodynamic consistency (uniform nucleon matter, fixed proton fraction)')
worst = dict(P_vs_dF=0.0, s_vs_dFdT=0.0, s_formula_vs_FD=0.0)
rows = []
for T in (5.0, 20.0, 50.0):
    for n in (0.05, 0.16, 0.4, 1.0):
        for y in (0.1, 0.3, 0.5):
            for ph in ('L', 'H'):
                def F(nn_, T_):
                    N = A.nucleons((1 - y) * nn_, y * nn_, T_, ph)
                    return N['eps'] - T_ * N['s']
                N = A.nucleons((1 - y) * n, y * n, T, ph)
                Pfd = n * n * deriv(lambda u: F(u, T) / u, n, 1e-3 * n, 1)
                sfd = -deriv(lambda u: F(n, u), T, 1e-2 * T, 1)
                r = dict(T=T, n=n, y=y, phase=ph, dP=Pfd / N['P'] - 1 if abs(N['P']) > 1e-3 else Pfd - N['P'], ds=sfd / N['s'] - 1,
                         ds_formula=N['s_fd'] / N['s'] - 1)
                rows.append(r)
                worst['P_vs_dF'] = max(worst['P_vs_dF'], abs(r['dP'])); worst['s_vs_dFdT'] = max(worst['s_vs_dFdT'], abs(r['ds']))
                worst['s_formula_vs_FD'] = max(worst['s_formula_vs_FD'], abs(r['ds_formula']))
print('   max |relative differences|:', json.dumps(worst))
out['A2'] = dict(worst=worst, rows=rows, PASS=bool(max(worst.values()) < 1e-7))

# ------------------------------------------------------------------ A3
print('\nA3  cold beta-stable APR4 (e, mu): LDP and HDP branches, Maxwell construction, Read et al. PP table')
grid = np.linspace(0.12, 0.34, 111)
br = {}
for ph in ('L', 'H'):
    g = (0.05, 100.0); lst = []
    for n in grid:
        st = A.cold_beta(float(n), ph, g); g = (st['y'], st['mu_e']); lst.append(st)
    br[ph] = lst
PL = np.array([s['P'] for s in br['L']]); PH = np.array([s['P'] for s in br['H']])
muL = np.array([s['mu_n'] for s in br['L']]); muH = np.array([s['mu_n'] for s in br['H']])
# coexistence: mu_n as a function of P on each branch (monotone parts), crossing
from scipy.interpolate import interp1d
okL = np.r_[True, np.diff(PL) > 0]; okH = np.r_[True, np.diff(PH) > 0]
fL = interp1d(PL[okL], muL[okL], kind='cubic'); fH = interp1d(PH[okH], muH[okH], kind='cubic')
lo, hi = max(PL[okL].min(), PH[okH].min()), min(PL[okL].max(), PH[okH].max())
Pt = brentq(lambda p: fL(p) - fH(p), lo + 1e-9, hi - 1e-9, xtol=1e-12)
nL = brentq(lambda n: A.cold_beta(n, 'L')['P'] - Pt, 0.12, 0.34, xtol=1e-12)
nH = brentq(lambda n: A.cold_beta(n, 'H', (0.05, 120.0))['P'] - Pt, 0.12, 0.34, xtol=1e-12)
sL, sH = A.cold_beta(nL, 'L'), A.cold_beta(nH, 'H', (0.05, 120.0))
print(f'   coexistence at P = {Pt:.5f} MeV fm^-3, mu_n = {float(fL(Pt)):.4f} MeV: LDP n = {nL:.4f} fm^-3 (x_p {sL["y"]:.4f}), '
      f'HDP n = {nH:.4f} fm^-3 (x_p {sH["y"]:.4f}); APR 1998: (0.204, 0.073) and (0.237, 0.057)')
z = np.load(HERE.parent / 'paper_tables' / 'APR4_PP.npz', allow_pickle=False)
nbr, epr, ppr = z['nb_fm3'], z['eps_mev'], z['p_mev']
comp = []
for n in (0.10, 0.15, 0.30, 0.40, 0.60, 0.80, 1.00, 1.20):
    ph = 'L' if n < nL else 'H'
    st = A.cold_beta(n, ph, (0.05, 100.0) if ph == 'L' else (0.05, 150.0))
    pr = float(np.interp(n, nbr, ppr)); er = float(np.interp(n, nbr, epr))
    comp.append(dict(n=n, phase=ph, P_ours=st['P'], P_read=pr, dP=st['P'] / pr - 1, eps_ours=st['eps'], eps_read=er, deps=st['eps'] / er - 1, x_p=st['y']))
    print(f'   n {n:4.2f} ({ph}DP): P ours {st["P"]:10.4f}  Read PP {pr:10.4f}  ({st["P"] / pr - 1:+.3%});  eps ours {st["eps"]:9.3f}  '
          f'Read {er:9.3f} ({st["eps"] / er - 1:+.3%});  x_p {st["y"]:.4f}')
out['A3'] = dict(P_transition=Pt, mu_n_transition=float(fL(Pt)), n_L=nL, x_p_L=sL['y'], n_H=nH, x_p_H=sH['y'], APR1998=dict(n_L=0.204, x_L=0.073, n_H=0.237, x_H=0.057),
                 vs_read_pp=comp, read_table='../paper_tables/APR4_PP.npz')
out['seconds'] = time.time() - t0
json.dump(out, open(HERE / 'results' / 'A123_apr_checks.json', 'w'), indent=1, default=float)
print(f'\nRESULT A1: {out["A1"]["equal_to_printed_digits"]} published values equal to the printed digits (Q_sat: qsat_probe.py);  '
      f'A2: {"PASS" if out["A2"]["PASS"] else "FAIL"};  A3 reported ({out["seconds"]:.0f} s)')
