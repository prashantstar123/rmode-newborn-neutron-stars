#!/usr/bin/env python3
"""Cold, charge-neutral, beta-equilibrated matter in a relativistic mean-field model with density-dependent couplings
(Typel form): nucleons, the hyperon octet and the Delta(1232) quartet; sigma, omega, rho and phi mean fields; electrons
and, optionally, muons (Opus 5.5, 2026-10-13).

Model equations: Marques, Oertel, Hempel & Novak, PRC 96, 045806 (2017), Eqs. 3-13, and Raduta, EPJA 58, 115 (2022),
Eqs. 3-15 (the same model). Couplings of every baryon b to meson M: g_Mb(n) = x_Mb Gamma_M(n), n = total baryon density,
  Gamma_sigma,omega(n) = Gamma(nsat) a (1 + b (x + d)^2) / (1 + c (x + d)^2),  Gamma_rho(n) = Gamma(nsat) exp(-a (x - 1)),
  x = n / nsat (Typel et al., PRC 81, 015803 (2010), Eqs. 75-77); the phi coupling follows omega: g_phi,b = x_phi,b Gamma_omega(n).
Isospin convention: tau_b = 2 t3_b (n -1, p +1, Sigma-/+ -2/+2, Xi-/0 -1/+1, Delta-,0,+,++ -3,-1,+1,+3); the rho field
equation is m_rho^2 rho = Gamma_rho sum_b x_rho,b tau_b n_b, so Gamma_rho is Typel's (tau-normalised) coupling.

  m_sigma^2 sigma = Gamma_sigma sum_b x_sigma,b ns_b        m_omega^2 omega = Gamma_omega sum_b x_omega,b n_b
  m_rho^2 rho     = Gamma_rho sum_b x_rho,b tau_b n_b       m_phi^2 phi     = Gamma_omega sum_b x_phi,b n_b
  m*_b = m_b - x_sigma,b Gamma_sigma sigma
  mu_b = sqrt(kF_b^2 + m*_b^2) + x_omega,b Gamma_omega omega + x_rho,b Gamma_rho tau_b rho + x_phi,b Gamma_omega phi + Sigma_R
  Sigma_R = Gamma_omega' omega sum x_omega n + Gamma_rho' rho sum x_rho tau n + Gamma_omega' phi sum x_phi n
            - Gamma_sigma' sigma sum x_sigma ns                                            (' = d/dn)
  beta equilibrium: mu_b = mu_n - q_b mu_e; charge neutrality with electrons (and muons, mu_mu = mu_e).
  eps = sum_b eps_kin,b + (m_sigma^2 sigma^2 + m_omega^2 omega^2 + m_rho^2 rho^2 + m_phi^2 phi^2) / 2 + leptons
  P   = mu_n n - eps  (Gibbs);   checked at every density against the direct form
  P   = sum_b P_kin,b + (-m_sigma^2 sigma^2 + m_omega^2 omega^2 + m_rho^2 rho^2 + m_phi^2 phi^2) / 2 + n Sigma_R + leptons.

Sigma_R is the same for all baryons, so the equilibrium conditions are solved for nu_n = mu_n - Sigma_R; the unknowns
are (sigma, omega, rho, phi, nu_n, mu_e). The structure follows P. Thakur's earlier DD-ME2 solver (ddme2_bigapple.py), which
this module reproduces for DD-ME2 (specs.ddme2_check). Units: MeV; densities in MeV^3 inside,
fm^-3 at the interface; (hbar c) is part of the model definition."""
from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
from scipy.optimize import root, brentq

PI2 = math.pi ** 2


def fdd(x, a, b, c, d):
    return a * (1 + b * (x + d) ** 2) / (1 + c * (x + d) ** 2)


def dfdd(x, a, b, c, d):
    return 2 * a * (x + d) * (b - c) / (1 + c * (x + d) ** 2) ** 2


# degenerate Fermi gas with spin degeneracy 2 (multiply by g / 2): scalar density, energy density, pressure
def ns2(k, m):
    if k <= 0.0 or m <= 0.0:
        return 0.0
    e = math.hypot(k, m)
    return m / (2 * PI2) * (k * e - m * m * math.asinh(k / m))


def ek2(k, m):
    if k <= 0.0:
        return 0.0
    if m == 0.0:
        return k ** 4 / (4 * PI2)
    e = math.hypot(k, m)
    return (k * e * (2 * k * k + m * m) - m ** 4 * math.asinh(k / m)) / (8 * PI2)


def pk2(k, m):
    if k <= 0.0:
        return 0.0
    if m == 0.0:
        return k ** 4 / (12 * PI2)
    e = math.hypot(k, m)
    return (k * e * (2 * k * k - 3 * m * m) + 3 * m ** 4 * math.asinh(k / m)) / (24 * PI2)


@dataclass(frozen=True)
class Baryon:
    name: str
    mass: float      # MeV
    q: int           # electric charge
    tau: float       # 2 t3
    g: int           # spin degeneracy
    xs: float        # g_sigma,b / Gamma_sigma
    xw: float        # g_omega,b / Gamma_omega
    xr: float        # g_rho,b / Gamma_rho (multiplies tau)
    xphi: float      # g_phi,b / Gamma_omega


@dataclass(frozen=True)
class Model:
    name: str
    hbarc: float
    nsat: float                 # fm^-3, normalisation density of the couplings
    ms: float
    mw: float
    mr: float
    mphi: float
    gs0: float
    gw0: float
    gr0: float
    sig: tuple                  # (a, b, c, d) of the sigma coupling
    om: tuple                   # (a, b, c, d) of the omega coupling
    ar: float
    baryons: tuple
    m_e: float = 0.51099895
    m_mu: float = 105.6583755
    muons: bool = False

    @property
    def H3(self):
        return self.hbarc ** 3

    def couplings(self, n):
        """Gamma_sigma, Gamma_omega, Gamma_rho and their derivatives with respect to n (n in MeV^3)."""
        f = 1.0 / (self.nsat * self.H3)
        x = n * f
        gs = self.gs0 * fdd(x, *self.sig)
        gw = self.gw0 * fdd(x, *self.om)
        gr = self.gr0 * math.exp(-self.ar * (x - 1.0))
        return gs, gw, gr, self.gs0 * dfdd(x, *self.sig) * f, self.gw0 * dfdd(x, *self.om) * f, -self.ar * gr * f

    # ------------------------------------------------------------------ one density
    def _populations(self, y, cpl):
        s, w, r, ph, nun, mue = y
        gs, gw, gr = cpl[0], cpl[1], cpl[2]
        pop = []
        for b in self.baryons:
            mst = b.mass - b.xs * gs * s
            est = nun - b.q * mue - (b.xw * gw * w + b.xr * gr * b.tau * r + b.xphi * gw * ph)
            if mst > 0.0 and est > mst:
                k = math.sqrt(est * est - mst * mst)
                pop.append((b.g * k ** 3 / (6 * PI2), k, mst, est - mst))
            else:
                pop.append((0.0, 0.0, mst, est - mst))
        ne = (mue * mue - self.m_e ** 2) ** 1.5 / (3 * PI2) if mue > self.m_e else 0.0
        nmu = (mue * mue - self.m_mu ** 2) ** 1.5 / (3 * PI2) if (self.muons and mue > self.m_mu) else 0.0
        return pop, ne, nmu

    def _residual(self, y, n, cpl):
        s, w, r, ph = y[0], y[1], y[2], y[3]
        gs, gw, gr = cpl[0], cpl[1], cpl[2]
        pop, ne, nmu = self._populations(y, cpl)
        ss = sw = sr = sp = q = nb = 0.0
        for b, (nd, k, mst, _) in zip(self.baryons, pop):
            if nd <= 0.0:
                continue
            ss += b.xs * 0.5 * b.g * ns2(k, mst)
            sw += b.xw * nd
            sr += b.xr * b.tau * nd
            sp += b.xphi * nd
            q += b.q * nd
            nb += nd
        mn = self.baryons[0].mass
        return np.array([(gs * ss / self.ms ** 2 - s) * self.gs0 / mn, (gw * sw / self.mw ** 2 - w) * self.gw0 / mn,
                         (gr * sr / self.mr ** 2 - r) * self.gr0 / mn, (gw * sp / self.mphi ** 2 - ph) * self.gw0 / mn,
                         (q - ne - nmu) / n, (nb - n) / n])

    def start(self, nB_fm3):
        """Exact n-p-lepton solution at a density where no other baryon is present (root in the proton fraction)."""
        n = nB_fm3 * self.H3
        cpl = self.couplings(n)
        gs, gw, gr = cpl[0], cpl[1], cpl[2]
        bn = next(b for b in self.baryons if b.name == 'n')
        bp = next(b for b in self.baryons if b.name == 'p')

        def at(yp):
            npd, nnd = yp * n, (1.0 - yp) * n
            kn, kp = (3 * PI2 * nnd) ** (1 / 3), (3 * PI2 * npd) ** (1 / 3)
            s = brentq(lambda s_: gs * (ns2(kn, bn.mass - gs * s_) + ns2(kp, bp.mass - gs * s_)) / self.ms ** 2 - s_,
                       0.0, 0.999 * min(bn.mass, bp.mass) / gs, xtol=1e-14, rtol=1e-15)
            w = gw * n / self.mw ** 2
            r = gr * (bn.tau * nnd + bp.tau * npd) / self.mr ** 2
            nun = math.hypot(kn, bn.mass - gs * s) + gw * w + gr * bn.tau * r
            nup = math.hypot(kp, bp.mass - gs * s) + gw * w + gr * bp.tau * r
            mue = nun - nup
            ne = (mue * mue - self.m_e ** 2) ** 1.5 / (3 * PI2) if mue > self.m_e else 0.0
            nmu = (mue * mue - self.m_mu ** 2) ** 1.5 / (3 * PI2) if (self.muons and mue > self.m_mu) else 0.0
            return (ne + nmu - npd) / n, np.array([s, w, r, 0.0, nun, mue])
        yp = brentq(lambda v: at(v)[0], 1e-7, 0.4999, xtol=1e-15, rtol=1e-15)
        return at(yp)[1]

    def solve(self, nB_fm3, guess):
        """Equilibrium state at one baryon density. Returns a dict (densities in fm^-3, energies in MeV, eps and P in MeV fm^-3)."""
        n = nB_fm3 * self.H3
        cpl = self.couplings(n)
        y = np.asarray(guess, float)
        best = None
        for method, opts in (('hybr', dict(xtol=1e-14)), ('lm', dict(xtol=1e-15, ftol=1e-15))):
            sol = root(self._residual, y, args=(n, cpl), method=method, options=opts)
            res = float(np.max(np.abs(self._residual(sol.x, n, cpl))))
            if best is None or res < best[0]:
                best = (res, sol.x)
            if res < 1e-11:
                break
            y = sol.x
        res, y = best
        s, w, r, ph, nun, mue = y
        gs, gw, gr, dgs, dgw, dgr = cpl
        pop, ne, nmu = self._populations(y, cpl)
        ss = sw = sr = sp = 0.0
        eps = 0.5 * (self.ms ** 2 * s * s + self.mw ** 2 * w * w + self.mr ** 2 * r * r + self.mphi ** 2 * ph * ph)
        pdir = eps - self.ms ** 2 * s * s
        for b, (nd, k, mst, _) in zip(self.baryons, pop):
            if nd <= 0.0:
                continue
            ss += b.xs * 0.5 * b.g * ns2(k, mst)
            sw += b.xw * nd
            sr += b.xr * b.tau * nd
            sp += b.xphi * nd
            eps += 0.5 * b.g * ek2(k, mst)
            pdir += 0.5 * b.g * pk2(k, mst)
        SR = dgw * w * sw + dgr * r * sr + dgw * ph * sp - dgs * s * ss
        for nl, ml in ((ne, self.m_e), (nmu, self.m_mu)):
            if nl > 0.0:
                kl = (3 * PI2 * nl) ** (1 / 3)
                eps += ek2(kl, ml)
                pdir += pk2(kl, ml)
        pdir += n * SR
        mun = nun + SR
        P = mun * n - eps
        out = dict(nB=nB_fm3, eps=eps / self.H3, P=P / self.H3, P_direct=pdir / self.H3, mu_n=mun, mu_e=mue, sigma=s, omega=w, rho=r,
                   phi=ph, SR=SR, resid=res, y=y, n_e=ne / self.H3, n_mu=nmu / self.H3, mstar_n=self.baryons[0].mass - gs * s)
        for b, (nd, k, mst, thr) in zip(self.baryons, pop):
            out['n_' + b.name] = nd / self.H3
            out['thr_' + b.name] = thr                 # (E*_F - m*) in MeV: > 0 present, < 0 absent
        out['thr_mu'] = (mue - self.m_mu) if self.muons else -1.0      # muon threshold excess
        return out

    def sequence(self, densities, y0=None, max_halvings=12):
        """States on an ascending list of baryon densities (fm^-3); continuation in density with step halving when the
        solver does not reach the tolerance (species onsets)."""
        dens = list(map(float, densities))
        y = self.start(dens[0]) if y0 is None else np.asarray(y0, float)
        out, last = [], None
        for nb in dens:
            st = self.solve(nb, y)
            if st['resid'] > 1e-10 and last is not None:
                a, yy = last['nB'], last['y']
                for h in range(1, max_halvings + 1):          # walk from the last good density in 2^h substeps
                    ok = True
                    for j in range(1, 2 ** h + 1):
                        stj = self.solve(a + (nb - a) * j / 2 ** h, yy)
                        if stj['resid'] > 1e-10:
                            ok = False
                            break
                        yy = stj['y']
                    if ok:
                        st = stj
                        break
                    yy = last['y']
            if st['resid'] > 1e-10:
                raise RuntimeError(f"{self.name}: no solution at nB = {nb} fm^-3 (residual {st['resid']:.2e})")
            out.append(st)
            y, last = st['y'], st
        return out

    def onset(self, name, lo, hi):
        """Baryon density (fm^-3) at which species `name` appears, between two solved states lo (absent) and hi (present)."""
        key = 'thr_' + name
        assert lo[key] < 0.0 < hi[key], (name, lo[key], hi[key])

        def f(nb):
            return self.solve(nb, lo['y'] if nb < 0.5 * (lo['nB'] + hi['nB']) else hi['y'])[key]
        return brentq(f, lo['nB'], hi['nB'], xtol=1e-13, rtol=1e-13)

    # ------------------------------------------------------------------ nuclear matter (validation)
    def nuclear(self, nB_fm3, delta=0.0):
        """Nucleons only, no leptons: energy per baryon minus the mean nucleon rest mass (MeV), fields and Sigma_R.
        delta = (n_n - n_p) / n."""
        n = nB_fm3 * self.H3
        gs, gw, gr, dgs, dgw, dgr = self.couplings(n)
        bn = next(b for b in self.baryons if b.name == 'n')
        bp = next(b for b in self.baryons if b.name == 'p')
        nnd, npd = 0.5 * n * (1 + delta), 0.5 * n * (1 - delta)
        kn, kp = (3 * PI2 * nnd) ** (1 / 3), (3 * PI2 * npd) ** (1 / 3)
        s = brentq(lambda s_: gs * (ns2(kn, bn.mass - gs * s_) + ns2(kp, bp.mass - gs * s_)) / self.ms ** 2 - s_,
                   0.0, 0.999 * min(bn.mass, bp.mass) / gs, xtol=1e-14, rtol=1e-15)
        w = gw * n / self.mw ** 2
        r = gr * (bn.tau * nnd + bp.tau * npd) / self.mr ** 2
        eps = (ek2(kn, bn.mass - gs * s) + ek2(kp, bp.mass - gs * s)
               + 0.5 * (self.ms ** 2 * s * s + self.mw ** 2 * w * w + self.mr ** 2 * r * r))
        nsc = ns2(kn, bn.mass - gs * s) + ns2(kp, bp.mass - gs * s)
        SR = dgw * w * n + dgr * r * (bn.tau * nnd + bp.tau * npd) - dgs * s * nsc
        return dict(e=eps / n - (nnd * bn.mass + npd * bp.mass) / n, sigma=s, omega=w, rho=r, SR=SR, gs=gs, gw=gw, gr=gr,
                    mstar=0.5 * (bn.mass + bp.mass) - gs * s)

    def potential(self, name, nB_fm3, with_SR=True):
        """Single-particle potential of baryon `name` at rest in symmetric nuclear matter (MeV):
        U = -x_sigma Gamma_sigma sigma + x_omega Gamma_omega omega (+ Sigma_R), Marques et al. Eq. 17."""
        b = next(v for v in self.baryons if v.name == name)
        nm = self.nuclear(nB_fm3, 0.0)
        return -b.xs * nm['gs'] * nm['sigma'] + b.xw * nm['gw'] * nm['omega'] + (nm['SR'] if with_SR else 0.0)


def fractions(model, st):
    return {b.name: st['n_' + b.name] / st['nB'] for b in model.baryons} | {'e': st['n_e'] / st['nB'], 'mu': st['n_mu'] / st['nB']}
