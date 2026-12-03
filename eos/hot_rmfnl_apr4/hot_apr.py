#!/usr/bin/env python3
"""Hot APR equation of state (Opus 5.5, 2026-12-03). NEW file.

Model: the Hamiltonian density of Akmal, Pandharipande & Ravenhall, PRC 58, 1804 (1998) (A18 + dv + UIX*, the model behind
APR4), at finite temperature as in Constantinou, Muccioli, Prakash & Lattimer, PRC 89, 065802 (2014) and Schneider,
Constantinou, Muccioli & Prakash, PRC 100, 025803 (2019) (arXiv:1901.09652, Eqs. 3-15 and Table I, read 2026-12-03):
  H = sum_t a_t tau_t + U,     a_t = hbar^2/(2 m*_t) = hbar^2/(2 m_t) + M_t,   M_t = (p3 n + p5 n_t) exp(-p4 n)
  n_t = 1/pi^2 int k^2 f_t dk,  tau_t = 1/pi^2 int k^4 f_t dk,  f_t = 1/(1 + exp((a_t k^2 - nu_t)/T))   (spin 2)
  U = g1 (1 - d^2) + g2 d^2,  d = (n_n - n_p)/n
  LDP: -g1L/n^2 = p1 + p2 n + p6 n^2 + (p10 + p11 n) exp(-p9^2 n^2);  -g2L/n^2 = p12/n + p7 + p8 n + p13 exp(-p9^2 n^2)
  HDP: (g1L - g1H)/n^2 = [p17 (n - p19) + p21 (n - p19)^2] exp(p18 (n - p19));
       (g2L - g2H)/n^2 = [p15 (n - p20) + p14 (n - p20)^2] exp(p16 (n - p20))
  single-particle potential V_t = dU/dn_t + sum_t' tau_t' dM_t'/dn_t;  mu_t = m_t + nu_t + V_t
  s = sum_t (5 a_t tau_t / (3 T) - nu_t n_t / T) (equal to the Fermi-Dirac entropy integral; checked)
  P = sum_t (2/3 a_t tau_t + n_t V_t) - U  (+ leptons, photons);  eps = sum_t m_t n_t + H (+ leptons, photons)
Phases: the kinetic part is the same in the low-density phase (LDP) and the neutral-pion-condensed high-density phase (HDP),
so at fixed (n_n, n_p) the stable phase is the one with the lower U at any T. Across the transition the pressure falls with
density; APR (1998, Sec. IV) and Constantinou et al. (2014, Sec. VI) use a Maxwell construction. For the isentropic snapshots
(fixed s and lepton fractions per baryon, as for hot DD2) the stable phase at given P is the one with the lower enthalpy per
baryon h = (eps + P)/n_B (dh = dP/n_B at fixed s and Y_L), so the two phases coexist at the pressure where h_L = h_H; at T = 0
this is APR's condition of equal baryon chemical potential and pressure with each phase charge neutral (build_hot_nl_apr.py).
Leptons, neutrinos, photons, beta equilibrium and the snapshot constraints exactly as ../dd2_hot/hot_ddrmf.py (its fd imported read-only).
Nucleon masses and hbar c: CODATA 2014 values (m_n 939.5654133, m_p 938.2720813 MeV, hbar c 197.3269788 MeV fm), as in the
SROEOS code of Schneider et al.; nonrelativistic nucleon kinetic energy, as in APR and Schneider et al."""
from __future__ import annotations
import math
import sys
import pathlib
import numpy as np
from scipy.optimize import root, brentq

HOT_DIR = pathlib.Path(__file__).resolve().parents[1] / 'dd2_hot'
sys.path.insert(0, str(HOT_DIR))
from hot_ddrmf import fd, _S, _fermi, PI2  # noqa: E402  (read-only: accepted Fermi-Dirac integrals for leptons, photons)

HBARC = 197.3269788
MN, MP = 939.5654133, 938.2720813
ME, MMU = 0.5109989461, 105.6583745
# Schneider et al. (2019) Table I (APR 1998): p1..p21 in MeV and fm units (p15, p17 in MeV fm^6, as the equations require)
P = {1: 337.2, 2: -382.0, 3: 89.8, 4: 0.457, 5: -59.0, 6: -19.1, 7: 214.6, 8: -384.0, 9: 6.4, 10: 69.0, 11: -33.0, 12: 0.35,
     13: 0.0, 14: 0.0, 15: 287.0, 16: -1.54, 17: 175.0, 18: -1.45, 19: 0.32, 20: 0.195, 21: 0.0}
H3 = HBARC ** 3
_XG, _WG = np.polynomial.legendre.leggauss(64)
NWID = 40.0


# ---------------------------------------------------------------- potential part (complex-safe for complex-step derivatives)
def g12(n, phase):
    e9 = np.exp(-(P[9] * n) ** 2)
    g1 = -n * n * (P[1] + P[2] * n + P[6] * n * n + (P[10] + P[11] * n) * e9)
    g2 = -n * n * (P[12] / n + P[7] + P[8] * n + P[13] * e9)
    if phase == 'H':
        g1 = g1 - n * n * (P[17] * (n - P[19]) + P[21] * (n - P[19]) ** 2) * np.exp(P[18] * (n - P[19]))
        g2 = g2 - n * n * (P[15] * (n - P[20]) + P[14] * (n - P[20]) ** 2) * np.exp(P[16] * (n - P[20]))
    return g1, g2


def dg12(n, phase, h=1e-30):
    g1, g2 = g12(complex(n, h), phase)
    return g1.imag / h, g2.imag / h


def U_of(nn, npp, phase):
    n = nn + npp
    d = (nn - npp) / n
    g1, g2 = g12(n, phase)
    return g1 * (1 - d * d) + g2 * d * d


def dU(nn, npp, phase):
    """dU/dn_n, dU/dn_p (MeV) at fixed other density."""
    n = nn + npp
    d = (nn - npp) / n
    g1, g2 = g12(n, phase)
    d1, d2 = dg12(n, phase)
    base = d1 * (1 - d * d) + d2 * d * d
    return base + (g2 - g1) * 2 * d * (1 - d) / n, base - (g2 - g1) * 2 * d * (1 + d) / n


def Mt(nn, npp):
    n = nn + npp
    e = math.exp(-P[4] * n)
    return (P[3] * n + P[5] * nn) * e, (P[3] * n + P[5] * npp) * e


def dM(nn, npp):
    """dM_t'/dn_t as {(t', t): value} (MeV fm^5 per fm^-3 = MeV fm^2)."""
    n = nn + npp
    e = math.exp(-P[4] * n)
    Mn, Mp = (P[3] * n + P[5] * nn), (P[3] * n + P[5] * npp)
    return {('n', 'n'): (P[3] + P[5] - P[4] * Mn) * e, ('n', 'p'): (P[3] - P[4] * Mn) * e,
            ('p', 'p'): (P[3] + P[5] - P[4] * Mp) * e, ('p', 'n'): (P[3] - P[4] * Mp) * e}


def a_of(nn, npp):
    Mn, Mp = Mt(nn, npp)
    return HBARC ** 2 / (2 * MN) + Mn, HBARC ** 2 / (2 * MP) + Mp


# ---------------------------------------------------------------- nonrelativistic Fermi-Dirac gas, a k^2 dispersion, spin 2
def _seg(u, v):
    h = 0.5 * (v - u)
    return u + h * (_XG + 1.0), h * _WG


def fd_nr(a, nu, T):
    """n (fm^-3), tau (fm^-5), s (fm^-3) of quasi-particles with energy a k^2 (MeV) and effective chemical potential nu."""
    kof = lambda E: math.sqrt(max(E, 0.0) / a)
    Ea, Eb = max(nu - NWID * T, 0.0), max(nu + NWID * T, 0.0)
    pieces = []
    if Ea > 0:
        pieces.append((0.0, kof(Ea)))
    if Eb > Ea:
        es = [Ea + j * (Eb - Ea) / 4.0 for j in range(5)]
        pieces += [(kof(u), kof(v)) for u, v in zip(es[:-1], es[1:])]
    es = [Eb, Eb + 10.0 * T, Eb + NWID * T]
    pieces += [(kof(u), kof(v)) for u, v in zip(es[:-1], es[1:])]
    n = tau = s = 0.0
    for u, v in pieces:
        if v > u:
            k, w = _seg(u, v)
            x = (a * k * k - nu) / T
            f = _fermi(x)
            n += np.sum(w * k * k * f); tau += np.sum(w * k ** 4 * f); s += np.sum(w * k * k * _S(x))
    return n / PI2, tau / PI2, s / PI2


def nu_nr(a, target, T):
    """Effective chemical potential nu with n = target (fm^-3); bracketed and monotone."""
    kf = (3 * PI2 * target / 2 * 2) ** (1 / 3)              # (3 pi^2 n)^(1/3) for spin 2
    Ef = a * kf * kf
    lo, hi = -60 * T - 50.0, Ef + 60 * T + 50.0
    while fd_nr(a, lo, T)[0] > target:
        lo -= 100 * T + 100
    return brentq(lambda v: fd_nr(a, v, T)[0] - target, lo, hi, xtol=1e-13, rtol=1e-15)


# ---------------------------------------------------------------- nucleon thermodynamics at fixed (n_n, n_p, T)
def nucleons(nn, npp, T, phase):
    """Free nucleon matter at (n_n, n_p) in fm^-3 and T (MeV; T = 0 allowed): dict with eps (incl. rest mass), P, s (fm^-3),
    mu_n, mu_p (incl. rest mass), nu_t, a_t, U, tau_t; and the FD-integral entropy for the check."""
    an, ap = a_of(nn, npp)
    dm = dM(nn, npp)
    out = {}
    if T == 0.0:
        kn, kp = (3 * PI2 * nn) ** (1 / 3), (3 * PI2 * npp) ** (1 / 3)
        tn, tp = kn ** 5 / (5 * PI2), kp ** 5 / (5 * PI2)
        nun, nup = an * kn * kn, ap * kp * kp
        s = sfd = 0.0
    else:
        nun, nup = nu_nr(an, nn, T), nu_nr(ap, npp, T)
        Nn, Np = fd_nr(an, nun, T), fd_nr(ap, nup, T)
        tn, tp = Nn[1], Np[1]
        s = (5 * an * tn / 3 - nun * Nn[0]) / T + (5 * ap * tp / 3 - nup * Np[0]) / T
        sfd = Nn[2] + Np[2]
    U = U_of(nn, npp, phase)
    dUn, dUp = dU(nn, npp, phase)
    Vn = dUn + tn * dm[('n', 'n')] + tp * dm[('p', 'n')]
    Vp = dUp + tn * dm[('n', 'p')] + tp * dm[('p', 'p')]
    Hd = an * tn + ap * tp + U
    Pn = 2 / 3 * (an * tn + ap * tp) + nn * Vn + npp * Vp - U
    return dict(eps=MN * nn + MP * npp + Hd, H=Hd, P=Pn, s=s, s_fd=sfd, mu_n=MN + nun + Vn, mu_p=MP + nup + Vp, nu_n=nun, nu_p=nup,
                a_n=an, a_p=ap, U=U, tau_n=tn, tau_p=tp, V_n=Vn, V_p=Vp)


def stable_phase(nn, npp):
    return 'L' if U_of(nn, npp, 'L') <= U_of(nn, npp, 'H') else 'H'


# ---------------------------------------------------------------- beta-equilibrated, charge-neutral matter at fixed s (snapshots)
class HotAPR:
    """As hot_ddrmf.HotModel: modes 'trapped' (Y_Le, Y_Lmu fixed) or 'free' (no neutrinos); isentrope (s_target) or isotherm
    (T_fixed, checks); phase 'L' or 'H' forced (the Maxwell construction is made from the two branches)."""

    def __init__(self, mode, s_target, YLe=0.0, YLmu=0.0, T_fixed=None, phase='L'):
        assert mode in ('trapped', 'free') and ((s_target is None) != (T_fixed is None)) and phase in ('L', 'H')
        self.mode, self.YLe, self.YLmu, self.phase = mode, float(YLe), float(YLmu), phase
        self.s = None if s_target is None else float(s_target)
        self.T_fixed = T_fixed

    # unknowns: trapped (y, mu_e, mu_nue, mu_numu, lnT); free (y, mu_e, lnT); y = proton fraction
    def unpack(self, v):
        if self.mode == 'trapped':
            y, mue, mnue, mnumu, lT = v
        else:
            (y, mue, lT), mnue, mnumu = v, 0.0, 0.0
        return y, mue, mnue, mnumu, math.exp(lT)

    def thermo(self, v, nB):
        y, mue, mnue, mnumu, T = self.unpack(v)
        if not (0.0 < y < 1.0):
            return np.full(len(v), 1e3), None
        N = nucleons((1 - y) * nB, y * nB, T, self.phase)
        mumu = mue - mnue + mnumu if self.mode == 'trapped' else mue
        le = fd(ME, mue, T, 2) / H3; lm = fd(MMU, mumu, T, 2) / H3
        if self.mode == 'trapped':
            ve = fd(0.0, mnue, T, 1) / H3; vm = fd(0.0, mnumu, T, 1) / H3
        else:
            ve = vm = np.zeros(5)
        eg = PI2 / 15.0 * T ** 4 / H3; pg = eg / 3.0; sg = 4.0 * PI2 / 45.0 * T ** 3 / H3
        eps = N['eps'] + le[2] + lm[2] + ve[2] + vm[2] + eg
        pdir = N['P'] + le[3] + lm[3] + ve[3] + vm[3] + pg
        sden = N['s'] + le[4] + lm[4] + ve[4] + vm[4] + sg
        npp = y * nB
        res = [(N['mu_n'] - N['mu_p'] - (mue - mnue)) / MN, (npp - le[0] - lm[0]) / nB]
        if self.mode == 'trapped':
            res += [(le[0] + ve[0]) / nB - self.YLe, (lm[0] + vm[0]) / nB - self.YLmu]
        res += [sden / nB - self.s if self.s is not None else math.log(T) - math.log(self.T_fixed)]
        pgib = N['mu_n'] * nB + (mnue * (le[0] + ve[0]) + mnumu * (lm[0] + vm[0]) if self.mode == 'trapped' else 0.0) + T * sden - eps
        return np.array(res), dict(T=T, eps=eps, P=pdir, P_gibbs=pgib, s_per_b=sden / nB, mu_n=N['mu_n'], mu_p=N['mu_p'], mu_e=mue,
                                   mu_nue=mnue, mu_numu=mnumu, mu_mu=mumu, Y_p=y, Y_e=le[0] / nB, Y_mu=lm[0] / nB, Y_nue=ve[0] / nB,
                                   Y_numu=vm[0] / nB, s_fd_check=(N['s_fd'] - N['s']) / max(N['s'], 1e-300), mstar_n=MN * (HBARC ** 2 / (2 * MN)) / N['a_n'],
                                   U=N['U'], phase=self.phase)

    def solve(self, nB, guess):
        v = np.asarray(guess, float)
        best = None
        for method, opts in (('hybr', dict(xtol=1e-13)), ('lm', dict(xtol=1e-15, ftol=1e-15))):
            sol = root(lambda u: self.thermo(u, nB)[0], v, method=method, options=opts)
            r, st = self.thermo(sol.x, nB)
            res = float(np.max(np.abs(r)))
            if best is None or res < best[0]:
                best = (res, sol.x, st)
            if res < 1e-11:
                break
            v = sol.x
        res, v, st = best
        out = dict(nB=nB, resid=res, y=v)
        if st is not None:
            out |= st
            out['h'] = (st['eps'] + st['P']) / nB
        return out


# ---------------------------------------------------------------- cold beta-stable matter (T = 0) and uniform matter (checks)
def cold_beta(nB, phase, guess=(0.05, 100.0), muons=True):
    """T = 0, neutrino-free, charge-neutral beta equilibrium with e (and mu): unknowns y, mu_e."""
    def res(v):
        y, mue = v
        if not 0 < y < 1:
            return [1e3, 1e3]
        N = nucleons((1 - y) * nB, y * nB, 0.0, phase)
        ne = max(mue * mue - ME * ME, 0.0) ** 1.5 / (3 * PI2) / H3
        nmu = max(mue * mue - MMU * MMU, 0.0) ** 1.5 / (3 * PI2) / H3 if muons else 0.0
        return [(N['mu_n'] - N['mu_p'] - mue) / MN, (y * nB - ne - nmu) / nB]
    sol = root(res, guess, method='hybr', options=dict(xtol=1e-14))
    y, mue = sol.x
    N = nucleons((1 - y) * nB, y * nB, 0.0, phase)
    eps, Pp = N['eps'], N['P']
    for ml in ((ME, MMU) if muons else (ME,)):
        if mue > ml:
            k = math.sqrt(mue * mue - ml * ml)
            e = math.hypot(k, ml)
            eps += (k * e * (2 * k * k + ml * ml) - ml ** 4 * math.asinh(k / ml)) / (8 * PI2) / H3
            Pp += (k * e * (2 * k * k - 3 * ml * ml) + 3 * ml ** 4 * math.asinh(k / ml)) / (24 * PI2) / H3
    return dict(nB=nB, y=y, mu_e=mue, eps=eps, P=Pp, mu_n=N['mu_n'], h=(eps + Pp) / nB, resid=float(np.max(np.abs(res(sol.x)))),
                phase=phase)


def uniform(T, nB, yq, phase=None, electrons=True):
    """Nucleons at fixed T, n_B and proton fraction (stable phase unless given), electrons with n_e = n_p and photons (as the
    stellarcollapse.org / CompOSE tables): P (MeV fm^-3), s and e per baryon."""
    nn, npp = (1 - yq) * nB, yq * nB
    ph = phase or stable_phase(nn, npp)
    N = nucleons(nn, npp, T, ph)
    out = dict(phase=ph, P_b=N['P'], s_b=N['s'] / nB, e_b=N['eps'] / nB, mu_n=N['mu_n'], mu_p=N['mu_p'], s_fd_check=N['s_fd'] / max(N['s'], 1e-300) - 1)
    if electrons:
        mue = brentq(lambda mu: fd(ME, mu, T, 2)[0] / H3 - npp, -50.0, 3000.0, xtol=1e-12, rtol=1e-15)
        E = fd(ME, mue, T, 2) / H3
        eg, pg, sg = PI2 / 15 * T ** 4 / H3, PI2 / 45 * T ** 4 / H3, 4 * PI2 / 45 * T ** 3 / H3
        out |= dict(P=N['P'] + E[3] + pg, s=(N['s'] + E[4] + sg) / nB, e=(N['eps'] + E[2] + eg) / nB, mu_e=mue)
    return out
