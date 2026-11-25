#!/usr/bin/env python3
"""Finite-temperature extension of the cold DD2 solver ../dd2_cold/ddrmf.py (Opus 5.5, 2026-11-06). NEW file.

Same model, same couplings, same field equations and rearrangement term as ddrmf.Model (imported read-only); only the
Fermi seas are replaced by Fermi-Dirac distributions (particles and antiparticles) and leptons gain trapped neutrinos.

  n_i  = g/(2 pi^2) int k^2 [f(E-nu) - f(E+nu)] dk          ns_i = g/(2 pi^2) int k^2 (m*/E) [f(E-nu) + f(E+nu)] dk
  e_i  = g/(2 pi^2) int k^2 E [f(E-nu) + f(E+nu)] dk        p_i  = g/(6 pi^2) int k^4 / E [f(E-nu) + f(E+nu)] dk
  s_i  = g/(2 pi^2) int k^2 [S(f(E-nu)) + S(f(E+nu))] dk,   S(f) = -f ln f - (1 - f) ln(1 - f),   E = sqrt(k^2 + m*^2)
  baryons: m* = m - x_sigma Gamma_sigma sigma, nu_b = nu_n - q_b (mu_e - mu_nue) - (x_omega Gamma_omega omega
           + x_rho Gamma_rho tau rho + x_phi Gamma_omega phi),  nu_n = mu_n - Sigma_R  (as in ddrmf.Model._populations)
  leptons: e and mu with antiparticles (g = 2), nu_e and nu_mu with antineutrinos (g = 1, massless), photons (g = 2).
  beta equilibrium with trapped neutrinos: mu_b = mu_n - q_b (mu_e - mu_nue), mu_mu = mu_e - mu_nue + mu_numu.
  snapshot constraints: charge neutrality, baryon number, entropy per baryon s, and either
     'trapped': lepton fractions Y_Le = (n_e + n_nue) / nB and Y_Lmu = (n_mu + n_numu) / nB fixed, or
     'free'   : neutrino-free (mu_nue = mu_numu = 0, no neutrino gas), as in the cold table but at finite T.
  eps = sum e_b + (ms^2 s^2 + mw^2 w^2 + mr^2 r^2 + mphi^2 phi^2)/2 + leptons + photons
  P   = sum p_b + (-ms^2 s^2 + mw^2 w^2 + mr^2 r^2 + mphi^2 phi^2)/2 + nB Sigma_R + leptons + photons     (direct)
  P   = mu_n nB + mu_nue Y_Le nB + mu_numu Y_Lmu nB + T s - eps                                          (Gibbs; checked)
Units: MeV, densities MeV^3 inside, fm^-3 at the interface (hbar c from the model)."""
from __future__ import annotations
import math
import sys
import pathlib
import numpy as np
from scipy.optimize import root

EOS_DIR = pathlib.Path(__file__).resolve().parents[1] / 'dd2_cold'
sys.path.insert(0, str(EOS_DIR))
import ddrmf  # noqa: E402  (read-only import of the cold solver)
import specs  # noqa: E402

PI2 = math.pi ** 2
_XG, _WG = np.polynomial.legendre.leggauss(64)
NWID = 40.0          # integration reaches 40 T beyond the Fermi energy (f < 4e-18)


def _seg(a, b):
    h = 0.5 * (b - a)
    return a + h * (_XG + 1.0), h * _WG


def _kgrid(m, nu, T):
    """Gauss nodes and weights in k for f(E - nu): the degenerate interior, the Fermi surface (2 NWID T wide in energy, in 4
    segments) and the tail (NWID T beyond it); a non-degenerate distribution (nu + NWID T < m) gets only the tail from E = m."""
    def kof(E):
        return math.sqrt(max(E * E - m * m, 0.0))
    Ea, Eb = max(nu - NWID * T, m), max(nu + NWID * T, m)
    pieces = []
    if Ea > m:
        pieces.append((0.0, kof(Ea)))
    if Eb > Ea:
        es = [Ea + j * (Eb - Ea) / 4.0 for j in range(5)]
        pieces += [(kof(u), kof(v)) for u, v in zip(es[:-1], es[1:])]
    es = [Eb, Eb + 10.0 * T, Eb + NWID * T]
    pieces += [(kof(u), kof(v)) for u, v in zip(es[:-1], es[1:])]
    ks, ws = [], []
    for u, v in pieces:
        if v > u:
            x, w = _seg(u, v); ks.append(x); ws.append(w)
    return np.concatenate(ks), np.concatenate(ws)


def _S(x):
    ax = np.abs(x)
    ex = np.exp(-ax)
    return np.log1p(ex) + ax * ex / (1.0 + ex)


def _fermi(x):
    ex = np.exp(-np.abs(x))                 # full relative precision in both tails
    return np.where(x >= 0.0, ex / (1.0 + ex), 1.0 / (1.0 + ex))


def fd(m, nu, T, g):
    """Free Fermi gas with antiparticles: net number n, scalar density ns, energy e, pressure p, entropy s (MeV units)."""
    out = np.zeros(5)
    for sgn in (1.0, -1.0):                                  # particles (nu), antiparticles (-nu)
        k, w = _kgrid(m, sgn * nu, T)
        E = np.sqrt(k * k + m * m)
        x = (E - sgn * nu) / T
        f = _fermi(x)
        Es = np.where(E > 0.0, E, 1e-300)
        c = g / (2 * PI2)
        out[0] += sgn * c * np.sum(w * k * k * f)
        out[1] += c * np.sum(w * k * k * (m / Es) * f)
        out[2] += c * np.sum(w * k * k * E * f)
        out[3] += g / (6 * PI2) * np.sum(w * k ** 4 / Es * f)
        out[4] += c * np.sum(w * k * k * _S(x))
    return out


class HotModel:
    """Finite-T, charge-neutral, beta-equilibrated matter of a ddrmf.Model at fixed entropy per baryon."""

    def __init__(self, model: ddrmf.Model, mode: str, s_target: float | None, YLe: float = 0.0, YLmu: float = 0.0,
                 T_fixed: float | None = None):
        """s_target: entropy per baryon (isentrope); or s_target=None with T_fixed (MeV) for an isotherm (checks only)."""
        assert mode in ('trapped', 'free') and ((s_target is None) != (T_fixed is None))
        self.m, self.mode, self.YLe, self.YLmu = model, mode, float(YLe), float(YLmu)
        self.s = None if s_target is None else float(s_target)
        self.T_fixed = T_fixed

    # unknowns: trapped: (sigma, omega, rho, phi, nu_n, mu_e, mu_nue, mu_numu, lnT); free: (sigma, omega, rho, phi, nu_n, mu_e, lnT)
    def unpack(self, y):
        if self.mode == 'trapped':
            s, w, r, ph, nun, mue, mnue, mnumu, lT = y
        else:
            (s, w, r, ph, nun, mue, lT), mnue, mnumu = y, 0.0, 0.0
        return s, w, r, ph, nun, mue, mnue, mnumu, math.exp(lT)

    def thermo(self, y, n):
        M = self.m
        s, w, r, ph, nun, mue, mnue, mnumu, T = self.unpack(y)
        gs, gw, gr, dgs, dgw, dgr = M.couplings(n)
        mq = mue - mnue                                      # charge chemical potential (mu_n - mu_p)
        ss = sw = sr = sp = q = nb = eb = pb = sb = 0.0
        pops = {}
        for b in M.baryons:
            mst = b.mass - b.xs * gs * s
            nub = nun - b.q * mq - (b.xw * gw * w + b.xr * gr * b.tau * r + b.xphi * gw * ph)
            nd, nsd, ed, pd, sd = fd(mst, nub, T, b.g)
            pops[b.name] = nd
            ss += b.xs * nsd; sw += b.xw * nd; sr += b.xr * b.tau * nd; sp += b.xphi * nd
            q += b.q * nd; nb += nd; eb += ed; pb += pd; sb += sd
        mumu = mue - mnue + mnumu if self.mode == 'trapped' else mue
        le = fd(M.m_e, mue, T, 2); lm = fd(M.m_mu, mumu, T, 2) if M.muons else np.zeros(5)
        if self.mode == 'trapped':
            ve = fd(0.0, mnue, T, 1); vm = fd(0.0, mnumu, T, 1)
        else:
            ve = vm = np.zeros(5)
        eg = PI2 / 15.0 * T ** 4; pg = eg / 3.0; sg = 4.0 * PI2 / 45.0 * T ** 3
        SR = dgw * w * sw + dgr * r * sr + dgw * ph * sp - dgs * s * ss
        eps = eb + 0.5 * (M.ms ** 2 * s * s + M.mw ** 2 * w * w + M.mr ** 2 * r * r + M.mphi ** 2 * ph * ph) + le[2] + lm[2] + ve[2] + vm[2] + eg
        pdir = pb + 0.5 * (-M.ms ** 2 * s * s + M.mw ** 2 * w * w + M.mr ** 2 * r * r + M.mphi ** 2 * ph * ph) + n * SR + le[3] + lm[3] + ve[3] + vm[3] + pg
        sden = sb + le[4] + lm[4] + ve[4] + vm[4] + sg
        mun = nun + SR
        pgib = mun * n + (mnue * (le[0] + ve[0]) + mnumu * (lm[0] + vm[0]) if self.mode == 'trapped' else 0.0) + T * sden - eps
        mn = M.baryons[0].mass
        res = [(gs * ss / M.ms ** 2 - s) * M.gs0 / mn, (gw * sw / M.mw ** 2 - w) * M.gw0 / mn,
               (gr * sr / M.mr ** 2 - r) * M.gr0 / mn, (gw * sp / M.mphi ** 2 - ph) * M.gw0 / mn,
               (q - le[0] - lm[0]) / n, (nb - n) / n]
        if self.mode == 'trapped':
            res += [(le[0] + ve[0]) / n - self.YLe, (lm[0] + vm[0]) / n - self.YLmu]
        res += [sden / n - self.s if self.s is not None else math.log(T) - math.log(self.T_fixed)]
        return np.array(res), dict(T=T, eps=eps, P=pdir, P_gibbs=pgib, s_per_b=sden / n, mu_n=mun, mu_e=mue, mu_nue=mnue,
                                   mu_numu=mnumu, mu_mu=mumu, SR=SR, sigma=s, omega=w, rho=r, phi=ph,
                                   n_e=le[0], n_mu=lm[0], n_nue=ve[0], n_numu=vm[0], pops=pops, mstar_n=M.baryons[0].mass - gs * s)

    def solve(self, nB_fm3, guess):
        n = nB_fm3 * self.m.H3
        y = np.asarray(guess, float)
        best = None
        for method, opts in (('hybr', dict(xtol=1e-13)), ('lm', dict(xtol=1e-15, ftol=1e-15))):
            sol = root(lambda v: self.thermo(v, n)[0], y, method=method, options=opts)
            res = float(np.max(np.abs(self.thermo(sol.x, n)[0])))
            if best is None or res < best[0]:
                best = (res, sol.x)
            if res < 1e-11:
                break
            y = sol.x
        res, y = best
        _, st = self.thermo(y, n)
        H3 = self.m.H3
        out = dict(nB=nB_fm3, resid=res, y=y, T=st['T'], eps=st['eps'] / H3, P=st['P'] / H3, P_gibbs=st['P_gibbs'] / H3,
                   s_per_b=st['s_per_b'], mu_n=st['mu_n'], mu_e=st['mu_e'], mu_nue=st['mu_nue'], mu_numu=st['mu_numu'],
                   mu_mu=st['mu_mu'], SR=st['SR'], sigma=st['sigma'], omega=st['omega'], rho=st['rho'], phi=st['phi'],
                   mstar_n=st['mstar_n'])
        for k in ('n_e', 'n_mu', 'n_nue', 'n_numu'):
            out['Y_' + k[2:]] = st[k] / n
        for name, nd in st['pops'].items():
            out['Y_' + name] = nd / n
        return out

    def guess_from_cold(self, cold_state, T0=10.0):
        s, w, r, ph, nun, mue = cold_state['y']
        if self.mode == 'trapped':
            return np.array([s, w, r, ph, nun, mue, 0.5 * mue, 0.0, math.log(T0)])
        return np.array([s, w, r, ph, nun, mue, math.log(T0)])
