#!/usr/bin/env python3
"""Model definitions for ddrmf.py, VERSION 2 (Opus 5.5, 2026-10-13). Numbers are identical to version 1; only the provenance
statements were corrected.

DD2 nucleonic sector: Typel, Roepke, Klaehn, Blaschke & Wolter, PRC 81, 015803 (2010), Tables II and III, Eqs. 75-77;
nsat = 0.149065 fm^-3.

Hyperon and Delta sector, scheme 'raduta' (the production family):
  scalar ratios  x_sigma: Lambda 0.6154, Xi 0.3259, Sigma 0.4740, Delta 1.2      (datasheet of CompOSE record 252)
  omega ratios   x_omega: Lambda 2/3, Sigma 2/3, Xi 1/3 (SU(6)), Delta 1.1       (same datasheet)
  phi ratios     x_phi, relative to Gamma_omega: Lambda -sqrt(2)/3, Sigma -sqrt(2)/3, Xi -2 sqrt(2)/3, Delta 0.
                 These are the SU(6) assignments of Marques et al. (2017), Eq. 16. They are NOT copied from the datasheet of
                 record 252: that datasheet prints the Xi and Sigma entries the other way round. The record's own data decide:
                 with the printed values its Xi chemical potentials are off by 206 MeV, with the SU(6) values by 0.001 MeV
                 (row-by-row check against the record). Sigma cannot be tested (no Sigma in that record).
  rho            universal coupling to isospin: Gamma_rho tau with tau = 2 t3 for every baryon (x_rho = 1). The datasheet's
                 0 / 1 / 2 for Lambda / Xi / Sigma refers to isospin operators normalised per multiplet; multiplying tau by
                 them again would double-count.
  masses         Lambda 1116, Xi 1318, phi 1020 MeV: CONDITIONAL INFERENCES from record 252 with its other model choices
                 fixed (row-by-row test); not stated by the authors, not a unique inverse identification.
                 Sigma 1193 MeV: a DECLARED ASSUMPTION (companion value), fixed in both the NY and the NY-Delta table.
                 Delta 1232 MeV: consistent with the same test.
Scheme 'marques' / 'marques_identified' (used ONLY to compare with CompOSE record 104, never in production):
  Marques, Oertel, Hempel & Novak, PRC 96, 045806 (2017), Table I prints 0.62 / 0.48 / 0.32 and gives the baryon masses.
  'marques_identified' uses 0.619049 / 0.475393 / 0.319876: TABLE-FITTED values (least squares on mu_n and mu_e of record
  104). They round to the printed values; they are a fit, not author-supplied constants.
DD-ME2 (Lalazissis et al., PRC 71, 024312 (2005)) is defined ONLY to check this engine against P. Thakur's own earlier DD-ME2
solver (ddme2_bigapple.py, written for g-mode work); DD-ME2 enters no table of the paper. In that check, x_sigma of the hyperons is from U_Lambda = -28, U_Sigma = +30, U_Xi = -14 MeV at
n0 = 0.152 fm^-3 through x_sigma = (x_omega g_omega omega0 - U) / (g_sigma sigma0); Delta ratios 1.09 / 1.05 / 2.5."""
import math
from dataclasses import replace
from ddrmf import Model, Baryon

S2 = math.sqrt(2.0)
DD2 = dict(nsat=0.149065, ms=546.212459, mw=783.0, mr=763.0, gs0=10.686681, gw0=13.342362, gr0=3.626940,
           sig=(1.357630, 0.634442, 1.005358, 0.575810), om=(1.369718, 0.496475, 0.817753, 0.638452), ar=0.518903)
DDME2 = dict(nsat=0.152, ms=550.1238, mw=783.0, mr=763.0, gs0=10.5396, gw0=13.0189, gr0=3.6836,
             sig=(1.3881, 1.0943, 1.7057, 0.4421), om=(1.3892, 0.9240, 1.4620, 0.4775), ar=0.5647)
MASS_PDG = dict(L=1115.683, Sm=1197.449, S0=1192.642, Sp=1189.37, Xm=1321.71, X0=1314.86, D=1232.0)
MASS_MARQUES = dict(L=1115.683, Sm=1190.0, S0=1190.0, Sp=1190.0, Xm=1321.68, X0=1314.83, D=1232.0)
# Masses behind CompOSE record 252 (not stated in its datasheet): identified by a row-by-row test
# against the record, which reproduces every tabulated chemical potential to 0.0014 MeV with these values
# (Lambda 1116, Xi 1318, phi meson 1020 MeV); Sigma hyperons never appear in that table, 1193 is the companion convention.
MASS_RADUTA = dict(L=1116.0, Sm=1193.0, S0=1193.0, Sp=1193.0, Xm=1318.0, X0=1318.0, D=1232.0)
# DD2Y (CompOSE record 104): the paper gives 0.62 / 0.48 / 0.32; these values reproduce the table (least-squares fit)
XS_MARQUES_IDENTIFIED = dict(L=0.619049, S=0.475393, X=0.319876)


def baryons(mn, mp, hyperons, delta, xs, xw_delta=1.0, xr_delta=1.0, mass=MASS_PDG):
    """xs: dict with keys L, S, X and (if delta) D."""
    out = [Baryon('n', mn, 0, -1.0, 2, 1.0, 1.0, 1.0, 0.0), Baryon('p', mp, 1, 1.0, 2, 1.0, 1.0, 1.0, 0.0)]
    if hyperons:
        out += [Baryon('L', mass['L'], 0, 0.0, 2, xs['L'], 2 / 3, 0.0, -S2 / 3),
                Baryon('Sm', mass['Sm'], -1, -2.0, 2, xs['S'], 2 / 3, 1.0, -S2 / 3),
                Baryon('S0', mass['S0'], 0, 0.0, 2, xs['S'], 2 / 3, 1.0, -S2 / 3),
                Baryon('Sp', mass['Sp'], 1, 2.0, 2, xs['S'], 2 / 3, 1.0, -S2 / 3),
                Baryon('Xm', mass['Xm'], -1, -1.0, 2, xs['X'], 1 / 3, 1.0, -2 * S2 / 3),
                Baryon('X0', mass['X0'], 0, 1.0, 2, xs['X'], 1 / 3, 1.0, -2 * S2 / 3)]
    if delta:
        out += [Baryon('Dm', mass['D'], -1, -3.0, 4, xs['D'], xw_delta, xr_delta, 0.0),
                Baryon('D0', mass['D'], 0, -1.0, 4, xs['D'], xw_delta, xr_delta, 0.0),
                Baryon('Dp', mass['D'], 1, 1.0, 4, xs['D'], xw_delta, xr_delta, 0.0),
                Baryon('Dpp', mass['D'], 2, 3.0, 4, xs['D'], xw_delta, xr_delta, 0.0)]
    return tuple(out)


def dd2(hyperons=False, delta=False, scheme='raduta', muons=False, hbarc=197.3269804, mphi=1020.0, mass=None, mn=939.56536,
        mp=938.27203, name=None):
    if scheme == 'raduta':
        xs = dict(L=0.6154, X=0.3259, S=0.4740, D=1.2)
        xwD, mass = 1.1, (mass or MASS_RADUTA)
    elif scheme in ('marques', 'marques_identified'):
        xs = dict(L=0.62, X=0.32, S=0.48, D=1.2) if scheme == 'marques' else XS_MARQUES_IDENTIFIED | dict(D=1.2)
        xwD, mass = 1.1, (mass or MASS_MARQUES)
    else:
        raise ValueError(scheme)
    tag = 'N' + ('Y' if hyperons else '') + ('Delta' if delta else '')
    return Model(name=name or f'DD2-{tag}-{scheme}-{"emu" if muons else "e"}', hbarc=hbarc, mphi=mphi, muons=muons,
                 baryons=baryons(mn, mp, hyperons, delta, xs, xw_delta=xwD, xr_delta=1.0, mass=mass), **DD2)


def ddme2_check(hyperons=False, delta=False):
    """DD-ME2 as in P. Thakur's earlier solver ddme2_bigapple.py (engine check only): one nucleon mass 939, hbar c = 197.33, electrons and muons."""
    kw = dict(hbarc=197.33, mphi=1019.461, muons=True, m_e=0.511, m_mu=105.658, **DDME2)
    nuc = Model(name='DDME2-N', baryons=baryons(939.0, 939.0, False, False, {}), **kw)
    sat = nuc.nuclear(0.152, 0.0)
    gs_s0, gw_w0 = sat['gs'] * sat['sigma'], sat['gw'] * sat['omega']
    U = dict(L=-28.0, S=30.0, X=-14.0)
    xw = dict(L=2 / 3, S=2 / 3, X=1 / 3)
    xs = {k: (xw[k] * gw_w0 - U[k]) / gs_s0 for k in U} | {'D': 1.09}
    tag = 'N' + ('Y' if hyperons else '') + ('Delta' if delta else '')
    return replace(nuc, name=f'DDME2-check-{tag}', baryons=baryons(939.0, 939.0, hyperons, delta, xs, xw_delta=1.05, xr_delta=2.5))
