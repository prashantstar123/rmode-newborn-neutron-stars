# Free Fermi gases (natural units, MeV): number densities MeV^3, energy densities and pressures MeV^4,
# entropy densities MeV^3 (k_B = 1). For a species of degeneracy g, mass m (> 0) and effective chemical potential nu,
# particles (f(E - nu)) and antiparticles (f(E + nu)) are summed:
#   n  = g/(2 pi^2) int k^2 [f(E-nu) - f(E+nu)] dk         ns = g/(2 pi^2) int k^2 (m/E) [f(E-nu) + f(E+nu)] dk
#   e  = g/(2 pi^2) int k^2 E [f(E-nu) + f(E+nu)] dk       p  = g/(2 pi^2) int k^4/(3E) [f(E-nu) + f(E+nu)] dk
#   s  = g/(2 pi^2) int k^2 [S(f(E-nu)) + S(f(E+nu))] dk,  S(f) = -f ln f - (1 - f) ln(1 - f),  E = sqrt(k^2 + m^2).
# The integrals are evaluated in the rapidity u (k = m sinh u, E = m cosh u, dk = E du), where every integrand is an
# entire function of u apart from the poles of f at E = nu + i pi T (2j + 1); the u axis is split at the energies
# nu -+ 40 T (degenerate interior, Fermi-surface window in 4 T wide pieces, tail to nu + 100 T), every piece is cut
# into sub-pieces no longer than 0.25 in u, and each is integrated with a 20- or 24-point Gauss-Legendre rule.
# Massless species use the exact closed forms. Accuracy (scripts/selftest.jl): <= 1.5e-14 relative against a
# brute-force momentum-space quadrature over degenerate, non-degenerate, near-threshold and very cold cases.

_val(x) = ForwardDiff.value(x)

"""Fermi function 1/(1 + e^x), with full relative precision in both tails."""
@inline function fermi_function(x)
    if x >= 0
        e = exp(-x)
        return e / (1 + e)
    else
        return 1 / (1 + exp(x))
    end
end

"""Entropy of one level, -f ln f - (1 - f) ln(1 - f) with f = 1/(1 + e^x), written in the stable form
ln(1 + e^-|x|) + |x| e^-|x| / (1 + e^-|x|) (an even, analytic function of x)."""
@inline function fermi_level_entropy(x)
    a = abs(x)
    e = exp(-a)
    return log1p(e) + a * e / (1 + e)
end

const FERMI_WINDOW = 40.0                          # half width of the Fermi-surface window in units of T
const WINDOW_PIECE = 4.0                           # width of one window piece in units of T
const TAIL_BREAKS = (3.0, 8.0, 16.0, 30.0, 60.0)    # tail pieces beyond the window, in units of T
const INTERIOR_PIECE = 1.5                         # maximal length in u of one piece of the T = 0 sea (entire integrand)
const U_PIECE = 0.25                               # maximal length in u of one finite-T piece: for light particles
                                                   # (m << T) an energy piece near the band bottom is long in u, and
                                                   # the poles of f at E = nu + i pi T (2j+1) lie close to it in u

"""Rapidity of a particle of mass m and energy E (u = 0 at E <= m; written to stay accurate for E close to m)."""
@inline _rapidity(E, m) = E <= m ? zero(E * m) : asinh(sqrt((E - m) * (E + m)) / m)

"""
One Fermi sea of mass m > 0 at chemical potential mu (antiparticles: mu -> -nu) and temperature T. Returns the five
integrals over u of sh^2 ch f, sh^2 f, sh^2 ch^2 f, sh^4 f / 3, sh^2 ch S (sh = sinh u, ch = cosh u); multiplied by
m^3, m^3, m^4, m^4, m^3 they are the k integrals of k^2 f, k^2 (m/E) f, k^2 E f, k^4/(3E) f and k^2 S.
"""
function _fermi_sea_integrals(m, mu, T)
    kernel = u -> begin
        sh = sinh(u)
        sh2 = sh * sh
        ch = sqrt(1 + sh2)
        x = (m * ch - mu) / T
        f = fermi_function(x)
        S = fermi_level_entropy(x)
        (sh2 * ch * f, sh2 * f, sh2 * ch * ch * f, sh2 * sh2 * f / 3, sh2 * ch * S)
    end
    Elo = max(m, mu - FERMI_WINDOW * T)
    Ehi = max(m, mu + FERMI_WINDOW * T)
    z = zero(m * mu * T)
    acc = (z, z, z, z, z)
    # integrate [ua, ub] in equal sub-pieces no longer than U_PIECE in u
    piece(acc, ua, ub, rule) = begin
        nsub = max(1, ceil(Int, _val(ub - ua) / U_PIECE))
        for j in 1:nsub
            a = j == 1 ? ua : ua + (ub - ua) * (j - 1) / nsub
            b = j == nsub ? ub : ua + (ub - ua) * j / nsub
            acc = _gl_accumulate(acc, kernel, a, b, rule)
        end
        acc
    end
    if Elo > m                                          # degenerate interior, f = 1 to within e^-40
        acc = piece(acc, zero(z), _rapidity(Elo, m), GL_SMOOTH)
    end
    if Ehi > Elo                                        # Fermi surface, 4 T wide energy pieces
        npiece = max(1, ceil(Int, _val((Ehi - Elo) / (WINDOW_PIECE * T))))
        ua = _rapidity(Elo, m)
        for j in 1:npiece
            ub = j == npiece ? _rapidity(Ehi, m) : _rapidity(Elo + (Ehi - Elo) * j / npiece, m)
            acc = piece(acc, ua, ub, GL_WINDOW)
            ua = ub
        end
    end
    ua = _rapidity(Ehi, m)                              # Boltzmann tail to nu + 100 T
    for t in TAIL_BREAKS
        ub = _rapidity(Ehi + t * T, m)
        acc = piece(acc, ua, ub, GL_WINDOW)
        ua = ub
    end
    return acc
end

"""
    fermi_gas(m, nu, T, g) -> (n, ns, e, p, s)

Free Fermi gas with antiparticles: net number density n, scalar density ns, energy density e (including rest mass),
pressure p and entropy density s, for mass m >= 0, effective chemical potential nu, temperature T > 0, degeneracy g.
"""
function fermi_gas(m, nu, T, g)
    iszero(m) && return massless_fermi_gas(nu, T, g)
    part = _fermi_sea_integrals(m, nu, T)
    anti = _fermi_sea_integrals(m, -nu, T)
    c = g / (2 * pi^2)
    m3 = m^3
    m4 = m3 * m
    return (n = c * m3 * (part[1] - anti[1]), ns = c * m3 * (part[2] + anti[2]), e = c * m4 * (part[3] + anti[3]),
            p = c * m4 * (part[4] + anti[4]), s = c * m3 * (part[5] + anti[5]))
end

"""Massless fermions with antiparticles (exact): n = g (nu^3 + pi^2 T^2 nu)/(6 pi^2),
p = g (nu^4/(24 pi^2) + nu^2 T^2/12 + 7 pi^2 T^4/360), e = 3p, s = g (nu^2 T/6 + 7 pi^2 T^3/90)."""
function massless_fermi_gas(nu, T, g)
    n = g * (nu^3 + pi^2 * T^2 * nu) / (6 * pi^2)
    p = g * (nu^4 / (24 * pi^2) + nu^2 * T^2 / 12 + 7 * pi^2 * T^4 / 360)
    s = g * (nu^2 * T / 6 + 7 * pi^2 * T^3 / 90)
    return (n = n, ns = zero(n), e = 3p, p = p, s = s)
end

"""Black-body photons (g = 2): energy density, pressure, entropy density."""
photon_gas(T) = (e = pi^2 / 15 * T^4, p = pi^2 / 45 * T^4, s = 4 * pi^2 / 45 * T^3)

"""
    fermi_sea_T0(m, k, g) -> (n, ns, e, p)

Degenerate (T = 0) Fermi sea with Fermi momentum k >= 0: n = g k^3/(6 pi^2) exactly; ns, e, p by Gauss-Legendre
quadrature in the rapidity on [0, asinh(k/m)] (entire integrands, no cancellation at small k/m)."""
function fermi_sea_T0(m, k, g)
    z = zero(m * k)
    k <= 0 && return (n = z, ns = z, e = z, p = z)
    c = g / (2 * pi^2)
    n = g * k^3 / (6 * pi^2)
    if iszero(m)
        e = c * k^4 / 4
        return (n = n, ns = z, e = e, p = e / 3)
    end
    U = asinh(k / m)
    kernel = u -> begin
        sh = sinh(u)
        sh2 = sh * sh
        ch2 = 1 + sh2
        (z, sh2, sh2 * ch2, sh2 * sh2 / 3, z)
    end
    acc = (z, z, z, z, z)
    npiece = max(1, ceil(Int, _val(U) / INTERIOR_PIECE))
    for j in 1:npiece
        acc = _gl_accumulate(acc, kernel, U * (j - 1) / npiece, U * j / npiece, GL_SMOOTH)
    end
    m3 = m^3
    return (n = n, ns = c * m3 * acc[2], e = c * m3 * m * acc[3], p = c * m3 * m * acc[4])
end

"""Effective chemical potential of a massive gas with net number density `target` [MeV^3] at temperature T
(bracketed root, monotone in nu)."""
function chemical_potential_for_density(m, target, T, g)
    kf = cbrt(6 * pi^2 * abs(target) / g)
    lo = -abs(m) - 60T - 60.0
    hi = hypot(kf, m) + 60T + 60.0
    return brent_root(nu -> fermi_gas(m, nu, T, g).n - target, lo, hi)
end
