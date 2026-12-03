#!/usr/bin/env python3
"""Hot RMF-NL equation of state (Opus 5.5, 2026-12-03). NEW file.

Model: the nonlinear relativistic mean-field model (RMF-NL) of Malik et al., PRD 107, 103018 (2023), exactly as coded in
Malik's public fastRMF_EoS.py (CompactObject), the code behind the cold RMF-NL table of the paper
(../paper_tables/rmfnl_theta8fid_fg2r_corrected_crust.npz; theta_eos = m_sigma, m_omega, m_rho [fm^-1], g_sigma, g_omega, g_rho,
kappa [fm^-1], lambda_0, zeta, Lambda_omega). Field equations (fastRMF myfunc) and energy density (Energy_density_Pressure):
  m_s^2 s = g_s [ns - kappa/2 (g_s s)^2 - lambda_0/6 (g_s s)^3]
  m_w^2 w = g_w [nB - zeta/6 (g_w w)^3 - 2 Lambda_w g_w w (g_r r)^2]
  m_r^2 r = g_r [n3 - 2 Lambda_w g_r r (g_w w)^2],         n3 = (n_p - n_n)/2  (rho couples to t3 = +1/2 p, -1/2 n)
  m* = m_N - g_s s,   nu_b = mu_b - g_w w - g_r t3_b r
  eps = sum_b e_b + m_s^2 s^2/2 + kappa (g_s s)^3/6 + lambda_0 (g_s s)^4/24 + m_w^2 w^2/2 + zeta (g_w w)^4/8
        + m_r^2 r^2/2 + 3 Lambda_w (g_r r g_w w)^2 + leptons + photons
  P   = sum_b p_b - m_s^2 s^2/2 - kappa (g_s s)^3/6 - lambda_0 (g_s s)^4/24 + m_w^2 w^2/2 + zeta (g_w w)^4/24
        + m_r^2 r^2/2 + Lambda_w (g_r r g_w w)^2 + leptons + photons                                   (direct)
  P   = mu_n nB + mu_nue Y_Le nB + mu_numu Y_Lmu nB + T s - eps                                      (Gibbs; checked)
The meson part of P is the mean-field Lagrangian; with the field equations, eps + P = sum_i mu_i n_i + T s holds identically.
Finite temperature exactly as ../dd2_hot/hot_ddrmf.py (the hot DD2 code of the paper, imported read-only for its Fermi-Dirac
integrals fd):
nucleons, e and mu with antiparticles, trapped nu_e and nu_mu (S1, S2) or none (S3), photons; beta equilibrium
mu_p = mu_n - (mu_e - mu_nue), mu_mu = mu_e - mu_nue + mu_numu; snapshot constraints as in hot_ddrmf.HotModel.
Constants as fastRMF: hbar c = 197.327053 MeV fm, m_N = 4.7583690772 fm^-1 for n and p, m_e = 2.5896041e-3 fm^-1,
m_mu = 0.5354479981 fm^-1 (converted with the same hbar c). ColdModel = the same equations at T = 0 (degenerate integrals
ns2, ek2, pk2 of the cold DD2 code ../dd2_cold/ddrmf.py, imported read-only), for the regression against the cold table of
the paper."""
from __future__ import annotations
import math
import sys
import pathlib
from dataclasses import dataclass
import numpy as np
from scipy.optimize import root, brentq

HOT_DIR = pathlib.Path(__file__).resolve().parents[1] / 'dd2_hot'
sys.path.insert(0, str(HOT_DIR))
from hot_ddrmf import fd, PI2, ddrmf  # noqa: E402  (read-only: accepted Fermi-Dirac integrals and degenerate integrals)

HBARC_FAST = 197.327053
COLD_TABLE = pathlib.Path(__file__).resolve().parents[1] / 'paper_tables' / 'rmfnl_theta8fid_fg2r_corrected_crust.npz'


@dataclass(frozen=True)
class NLModel:
    name: str
    hbarc: float
    mn: float            # MeV
    mp: float
    ms: float
    mw: float
    mr: float
    gs: float
    gw: float
    gr: float
    kappa: float         # MeV (fastRMF: fm^-1 times hbar c)
    lam0: float
    zeta: float
    Lw: float
    m_e: float
    m_mu: float
    muons: bool = True

    @property
    def H3(self):
        return self.hbarc ** 3

    # ---------------------------------------------------------------- meson sector (shared by the hot and cold models)
    def field_residuals(self, s, w, r, ns, nb, n3):
        gs, gw, gr = self.gs, self.gw, self.gr
        fs = (gs * (ns - 0.5 * self.kappa * (gs * s) ** 2 - self.lam0 / 6.0 * (gs * s) ** 3) / self.ms ** 2 - s) * gs / self.mn
        fw = (gw * (nb - self.zeta / 6.0 * (gw * w) ** 3 - 2.0 * self.Lw * gw * w * (gr * r) ** 2) / self.mw ** 2 - w) * gw / self.mn
        fr = (gr * (n3 - 2.0 * self.Lw * gr * r * (gw * w) ** 2) / self.mr ** 2 - r) * gr / self.mn
        return fs, fw, fr

    def meson_eps_p(self, s, w, r):
        gs, gw, gr = self.gs, self.gw, self.gr
        U = 0.5 * self.ms ** 2 * s * s + self.kappa * (gs * s) ** 3 / 6.0 + self.lam0 * (gs * s) ** 4 / 24.0
        cross = self.Lw * (gr * r * gw * w) ** 2
        eps = U + 0.5 * self.mw ** 2 * w * w + self.zeta * (gw * w) ** 4 / 8.0 + 0.5 * self.mr ** 2 * r * r + 3.0 * cross
        p = -U + 0.5 * self.mw ** 2 * w * w + self.zeta * (gw * w) ** 4 / 24.0 + 0.5 * self.mr ** 2 * r * r + cross
        return eps, p


def from_theta_eos(theta_eos, name='RMF-NL', hbarc=HBARC_FAST):
    """fastRMF parameter vector (m_sigma, m_omega, m_rho [fm^-1], g_sigma, g_omega, g_rho, kappa [fm^-1], lambda_0, zeta,
    Lambda_omega) with fastRMF's own nucleon and lepton masses."""
    t = [float(v) for v in theta_eos]
    return NLModel(name=name, hbarc=hbarc, mn=4.7583690772 * hbarc, mp=4.7583690772 * hbarc, ms=t[0] * hbarc, mw=t[1] * hbarc,
                   mr=t[2] * hbarc, gs=t[3], gw=t[4], gr=t[5], kappa=t[6] * hbarc, lam0=t[7], zeta=t[8], Lw=t[9],
                   m_e=2.5896041e-3 * hbarc, m_mu=0.5354479981 * hbarc)


def letter_rmfnl():
    """The RMF-NL model of the paper: theta_eos stored in the pinned cold table (posterior medians of Thakur & Malik 2026, m_sigma 500 MeV,
    m_omega 782.6 MeV, m_rho 769 MeV)."""
    z = np.load(COLD_TABLE, allow_pickle=False)
    return from_theta_eos(z['theta_eos'], name='RMF-NL(THETA8_FID)')


# ==================================================================== cold (T = 0) model: regression against the paper's table
class ColdModel:
    """T = 0, charge-neutral, beta-equilibrated n, p, e, mu matter; unknowns (sigma, omega, rho, mu_n, mu_e) in MeV."""

    def __init__(self, model: NLModel):
        self.m = model

    def _pops(self, y):
        M = self.m
        s, w, r, mun, mue = y
        mst = M.mn - M.gs * s
        out = []
        for q, t3, mb in ((0, -0.5, M.mn), (1, 0.5, M.mp)):
            mstb = mb - M.gs * s
            nu = mun - q * mue - M.gw * w - M.gr * t3 * r
            k = math.sqrt(nu * nu - mstb * mstb) if (mstb > 0 and nu > mstb) else 0.0
            out.append((k ** 3 / (3 * PI2), k, mstb))
        ne = (mue * mue - M.m_e ** 2) ** 1.5 / (3 * PI2) if mue > M.m_e else 0.0
        nmu = (mue * mue - M.m_mu ** 2) ** 1.5 / (3 * PI2) if (M.muons and mue > M.m_mu) else 0.0
        return out, ne, nmu, mst

    def residual(self, y, n):
        M = self.m
        s, w, r = y[0], y[1], y[2]
        (nn, kn, msn), (npp, kp, msp) = self._pops(y)[0]
        _, ne, nmu, _ = self._pops(y)
        ns = ddrmf.ns2(kn, msn) + ddrmf.ns2(kp, msp)
        fs, fw, fr = M.field_residuals(s, w, r, ns, nn + npp, 0.5 * (npp - nn))
        return np.array([fs, fw, fr, (npp - ne - nmu) / n, (nn + npp - n) / n])

    def solve(self, nB_fm3, guess):
        M = self.m
        n = nB_fm3 * M.H3
        y = np.asarray(guess, float)
        best = None
        for method, opts in (('hybr', dict(xtol=1e-14)), ('lm', dict(xtol=1e-15, ftol=1e-15))):
            sol = root(self.residual, y, args=(n,), method=method, options=opts)
            res = float(np.max(np.abs(self.residual(sol.x, n))))
            if best is None or res < best[0]:
                best = (res, sol.x)
            if res < 1e-12:
                break
            y = sol.x
        res, y = best
        s, w, r, mun, mue = y
        (nn, kn, msn), (npp, kp, msp) = self._pops(y)[0]
        _, ne, nmu, _ = self._pops(y)
        em, pm = M.meson_eps_p(s, w, r)
        eps = em + ddrmf.ek2(kn, msn) + ddrmf.ek2(kp, msp)
        pdir = pm + ddrmf.pk2(kn, msn) + ddrmf.pk2(kp, msp)
        for nl, ml in ((ne, M.m_e), (nmu, M.m_mu)):
            if nl > 0.0:
                kl = (3 * PI2 * nl) ** (1 / 3)
                eps += ddrmf.ek2(kl, ml)
                pdir += ddrmf.pk2(kl, ml)
        P = mun * n - eps
        H3 = M.H3
        return dict(nB=nB_fm3, resid=res, y=y, eps=eps / H3, P=P / H3, P_direct=pdir / H3, mu_n=mun, mu_e=mue, sigma=s, omega=w,
                    rho=r, Y_p=npp / n, Y_e=ne / n, Y_mu=nmu / n, mstar=M.mn - M.gs * s)

    def start(self, nB_fm3):
        """Guess at one density from n-p matter with proton fraction 0.03 (fields from their equations by fixed point)."""
        M = self.m
        n = nB_fm3 * M.H3
        best = None
        for yp in (0.01, 0.02, 0.04, 0.08):
            nn, npp = (1 - yp) * n, yp * n
            kn, kp = (3 * PI2 * nn) ** (1 / 3), (3 * PI2 * npp) ** (1 / 3)
            s = w = r = 0.0
            for _ in range(200):
                ns = ddrmf.ns2(kn, M.mn - M.gs * s) + ddrmf.ns2(kp, M.mp - M.gs * s)
                s = M.gs * (ns - 0.5 * M.kappa * (M.gs * s) ** 2 - M.lam0 / 6 * (M.gs * s) ** 3) / M.ms ** 2
                w = M.gw * (n - M.zeta / 6 * (M.gw * w) ** 3 - 2 * M.Lw * M.gw * w * (M.gr * r) ** 2) / M.mw ** 2
                r = M.gr * (0.5 * (npp - nn) - 2 * M.Lw * M.gr * r * (M.gw * w) ** 2) / M.mr ** 2
            mun = math.hypot(kn, M.mn - M.gs * s) + M.gw * w - 0.5 * M.gr * r
            mup = math.hypot(kp, M.mp - M.gs * s) + M.gw * w + 0.5 * M.gr * r
            st = self.solve(nB_fm3, [s, w, r, mun, mun - mup])
            if best is None or st['resid'] < best['resid']:
                best = st
            if st['resid'] < 1e-12:
                break
        return best


# ==================================================================== hot model (as hot_ddrmf.HotModel, RMF-NL meson sector)
class HotModel:
    """Finite-T, charge-neutral, beta-equilibrated RMF-NL matter at fixed entropy per baryon (or fixed T for checks)."""

    def __init__(self, model: NLModel, mode: str, s_target: float | None, YLe: float = 0.0, YLmu: float = 0.0,
                 T_fixed: float | None = None):
        assert mode in ('trapped', 'free') and ((s_target is None) != (T_fixed is None))
        self.m, self.mode, self.YLe, self.YLmu = model, mode, float(YLe), float(YLmu)
        self.s = None if s_target is None else float(s_target)
        self.T_fixed = T_fixed

    # unknowns: trapped: (sigma, omega, rho, mu_n, mu_e, mu_nue, mu_numu, lnT); free: (sigma, omega, rho, mu_n, mu_e, lnT)
    def unpack(self, y):
        if self.mode == 'trapped':
            s, w, r, mun, mue, mnue, mnumu, lT = y
        else:
            (s, w, r, mun, mue, lT), mnue, mnumu = y, 0.0, 0.0
        return s, w, r, mun, mue, mnue, mnumu, math.exp(lT)

    def thermo(self, y, n):
        M = self.m
        s, w, r, mun, mue, mnue, mnumu, T = self.unpack(y)
        mq = mue - mnue                                      # mu_n - mu_p
        N = {}
        for name, q, t3, mb in (('n', 0, -0.5, M.mn), ('p', 1, 0.5, M.mp)):
            nu = mun - q * mq - M.gw * w - M.gr * t3 * r
            N[name] = fd(mb - M.gs * s, nu, T, 2)
        nn, npp = N['n'][0], N['p'][0]
        ns = N['n'][1] + N['p'][1]
        mumu = mue - mnue + mnumu if self.mode == 'trapped' else mue
        le = fd(M.m_e, mue, T, 2); lm = fd(M.m_mu, mumu, T, 2) if M.muons else np.zeros(5)
        if self.mode == 'trapped':
            ve = fd(0.0, mnue, T, 1); vm = fd(0.0, mnumu, T, 1)
        else:
            ve = vm = np.zeros(5)
        eg = PI2 / 15.0 * T ** 4; pg = eg / 3.0; sg = 4.0 * PI2 / 45.0 * T ** 3
        em, pm = M.meson_eps_p(s, w, r)
        eps = N['n'][2] + N['p'][2] + em + le[2] + lm[2] + ve[2] + vm[2] + eg
        pdir = N['n'][3] + N['p'][3] + pm + le[3] + lm[3] + ve[3] + vm[3] + pg
        sden = N['n'][4] + N['p'][4] + le[4] + lm[4] + ve[4] + vm[4] + sg
        pgib = mun * n + (mnue * (le[0] + ve[0]) + mnumu * (lm[0] + vm[0]) if self.mode == 'trapped' else 0.0) + T * sden - eps
        fs, fw, fr = M.field_residuals(s, w, r, ns, nn + npp, 0.5 * (npp - nn))
        res = [fs, fw, fr, (npp - le[0] - lm[0]) / n, (nn + npp - n) / n]
        if self.mode == 'trapped':
            res += [(le[0] + ve[0]) / n - self.YLe, (lm[0] + vm[0]) / n - self.YLmu]
        res += [sden / n - self.s if self.s is not None else math.log(T) - math.log(self.T_fixed)]
        return np.array(res), dict(T=T, eps=eps, P=pdir, P_gibbs=pgib, s_per_b=sden / n, mu_n=mun, mu_e=mue, mu_nue=mnue,
                                   mu_numu=mnumu, mu_mu=mumu, sigma=s, omega=w, rho=r, n_n=nn, n_p=npp, n_e=le[0], n_mu=lm[0],
                                   n_nue=ve[0], n_numu=vm[0], mstar_n=M.mn - M.gs * s)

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
                   mu_mu=st['mu_mu'], SR=0.0, sigma=st['sigma'], omega=st['omega'], rho=st['rho'], phi=0.0, mstar_n=st['mstar_n'])
        for k in ('n_e', 'n_mu', 'n_nue', 'n_numu', 'n_n', 'n_p'):
            out['Y_' + k[2:]] = st[k] / n
        return out

    def guess_from_cold(self, cold_state, T0=10.0):
        s, w, r, mun, mue = cold_state['y']
        if self.mode == 'trapped':
            return np.array([s, w, r, mun, mue, 0.5 * mue, 0.0, math.log(T0)])
        return np.array([s, w, r, mun, mue, math.log(T0)])


# ==================================================================== uniform matter at fixed (T, nB, Y_p): external checks
def cold_fields(M: NLModel, nn, npp):
    """Mean fields (MeV) of cold n-p matter at fixed densities nn, npp (MeV^3), by bracketed one-dimensional solves (hybr from
    linear estimates failed for IUFSU at high density, 2026-12-03): omega from its monotone cubic on [0, g_w n / m_w^2] at fixed
    rho, rho = g_r n3 / (m_r^2 + 2 Lambda_w g_r^2 (g_w omega)^2) exactly, alternated to convergence; sigma by brentq on
    (0, m_N / g_s), where the sigma equation changes sign."""
    n, n3 = nn + npp, 0.5 * (npp - nn)
    kn, kp = (3 * PI2 * nn) ** (1 / 3), (3 * PI2 * npp) ** (1 / 3)
    r, w = 0.0, 0.0
    for _ in range(500):
        a = 2.0 * M.Lw * (M.gr * r) ** 2
        w = brentq(lambda u: M.gw * (n - M.zeta / 6.0 * (M.gw * u) ** 3 - a * M.gw * u) / M.mw ** 2 - u, 0.0, M.gw * n / M.mw ** 2,
                   xtol=1e-15, rtol=1e-15)
        r_new = M.gr * n3 / (M.mr ** 2 + 2.0 * M.Lw * M.gr ** 2 * (M.gw * w) ** 2)
        done = abs(r_new - r) <= 1e-15 * max(1.0, abs(r_new))
        r = r_new
        if done:
            break
    fs = lambda u: M.gs * (ddrmf.ns2(kn, M.mn - M.gs * u) + ddrmf.ns2(kp, M.mp - M.gs * u) - 0.5 * M.kappa * (M.gs * u) ** 2
                           - M.lam0 / 6.0 * (M.gs * u) ** 3) / M.ms ** 2 - u
    s = brentq(fs, 0.0, 0.999 * min(M.mn, M.mp) / M.gs, xtol=1e-15, rtol=1e-15)
    v = np.array([s, w, r])
    ns = ddrmf.ns2(kn, M.mn - M.gs * s) + ddrmf.ns2(kp, M.mp - M.gs * s)
    res = float(np.max(np.abs(M.field_residuals(s, w, r, ns, n, n3))))
    assert res < 1e-10, ('cold fields', res)
    return v


def nu_for(m, target, T, g):
    """Effective chemical potential giving net number density `target` (MeV^3); monotone, bracketed (as compare_hsdd2_h5)."""
    kf = (6 * PI2 * abs(target) / g) ** (1 / 3)
    lo, hi = -abs(m) - 60 * T - 50.0, math.hypot(kf, m) + 60 * T + 50.0
    return brentq(lambda nu: fd(m, nu, T, g)[0] - target, lo, hi, xtol=1e-12, rtol=1e-15)


def uniform(M: NLModel, T, nB_fm3, yq, electrons=True):
    """Nucleons at fixed T, nB and proton fraction yq (no beta equilibrium, no muons, no neutrinos); electrons with n_e = n_p
    and photons as in the stellarcollapse.org tables. Nested solve: the three field equations by root finding, the nucleon
    effective chemical potentials from their fixed densities."""
    n = nB_fm3 * M.H3
    nnt, npt = (1 - yq) * n, yq * n
    n3 = 0.5 * (npt - nnt)

    def fields(v):
        s, w, r = v
        msn, msp = M.mn - M.gs * s, M.mp - M.gs * s
        Nn = fd(msn, nu_for(msn, nnt, T, 2), T, 2); Np = fd(msp, nu_for(msp, npt, T, 2), T, 2)
        return np.array(M.field_residuals(s, w, r, Nn[1] + Np[1], n, n3))
    sol = root(fields, cold_fields(M, nnt, npt), method='hybr', options=dict(xtol=1e-14))   # start: cold fields, same densities
    s, w, r = sol.x
    resid = float(np.max(np.abs(fields(sol.x))))
    msn, msp = M.mn - M.gs * s, M.mp - M.gs * s
    nun, nup = nu_for(msn, nnt, T, 2), nu_for(msp, npt, T, 2)
    Nn = fd(msn, nun, T, 2); Np = fd(msp, nup, T, 2)
    em, pm = M.meson_eps_p(s, w, r)
    eb, pb, sb = Nn[2] + Np[2] + em, Nn[3] + Np[3] + pm, Nn[4] + Np[4]
    mun = nun + M.gw * w - 0.5 * M.gr * r
    mup = nup + M.gw * w + 0.5 * M.gr * r
    out = dict(resid=resid, P_b=pb / M.H3, s_b=sb / n, e_b=eb / n, mu_n=mun, mu_p=mup, gibbs_b=(mun * nnt + mup * npt + T * sb - eb - pb) / pb,
               sigma=s, omega=w, rho=r)
    if electrons:
        mue = nu_for(M.m_e, npt, T, 2)
        E = fd(M.m_e, mue, T, 2)
        eg, pg, sg = PI2 / 15 * T ** 4, PI2 / 45 * T ** 4, 4 * PI2 / 45 * T ** 3
        out |= dict(P=(pb + E[3] + pg) / M.H3, s=(sb + E[4] + sg) / n, e=(eb + E[2] + eg) / n, mu_e=mue)
    return out


# ==================================================================== external-check models (same functional form, published couplings)
def fattoyev2010(which, mn=939.0, mp=939.0, hbarc=197.3269804):
    """FSUgold ('FSU', Todd-Rutel & Piekarewicz 2005) and IUFSU ('IUFSU') with the couplings of Fattoyev, Horowitz, Piekarewicz
    & Shen, PRC 82, 055803 (2010), Table I (arXiv:1008.3030; read 2026-12-03): m_s, m_v, m_rho [MeV], g_s^2, g_v^2, g_rho^2,
    kappa [MeV], lambda, zeta, Lambda_v; nucleon mass 939 MeV. Their Eq. (1) is the Lagrangian of fastRMF term by term:
    -kappa/3! (g_s phi)^3 - lambda/4! (g_s phi)^4 + zeta/4! g_v^4 (V.V)^2 + Lambda_v g_rho^2 b.b g_v^2 V.V, rho coupling
    g_rho/2 tau."""
    P = dict(FSU=(491.500, 782.500, 763.000, 112.1996, 204.5469, 138.4701, 1.4203, 0.023762, 0.06, 0.030),
             IUFSU=(491.500, 782.500, 763.000, 99.4266, 169.8349, 184.6877, 3.3808, 0.000296, 0.03, 0.046))[which]
    return NLModel(name=which, hbarc=hbarc, mn=mn, mp=mp, ms=P[0], mw=P[1], mr=P[2], gs=math.sqrt(P[3]), gw=math.sqrt(P[4]),
                   gr=math.sqrt(P[5]), kappa=P[6], lam0=P[7], zeta=P[8], Lw=P[9], m_e=0.51099895, m_mu=105.6583755)
