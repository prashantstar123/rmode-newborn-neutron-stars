# Relativistic mean-field model with density-dependent meson-baryon couplings (Typel form).
#
# Every baryon b couples to meson M with g_Mb(n) = x_Mb Gamma_M(n), n the total baryon density; the phi coupling is
# x_phi,b Gamma_omega(n). Isospin enters as tau_b = 2 t3_b (n: -1, p: +1) and the rho field equation reads
# m_rho^2 rho = Gamma_rho sum_b x_rho,b tau_b n_b (Typel's tau-normalised Gamma_rho).

"""A baryon species: mass [MeV], electric charge, tau = 2 t3, spin degeneracy and the coupling ratios
x_sigma, x_omega, x_rho (multiplies tau), x_phi (relative to Gamma_omega)."""
struct Baryon
    name::String
    mass::Float64
    charge::Int
    tau::Float64
    g::Int
    xs::Float64
    xw::Float64
    xr::Float64
    xphi::Float64
end

"""Model definition: couplings at saturation, the Typel density dependence, meson masses, baryons and leptons."""
Base.@kwdef struct RMFModel
    name::String
    nsat::Float64
    m_sigma::Float64
    m_omega::Float64
    m_rho::Float64
    m_phi::Float64
    Gs0::Float64
    Gw0::Float64
    Gr0::Float64
    sigma_abcd::NTuple{4,Float64}
    omega_abcd::NTuple{4,Float64}
    a_rho::Float64
    baryons::Vector{Baryon}
    m_e::Float64 = M_ELECTRON
    m_mu::Float64 = M_MUON
    muons::Bool = true
end

"""Nucleonic DD2 (n, p) with electrons and, if `muons`, muons."""
function dd2_nucleonic(; muons::Bool = true)
    p = DD2
    nucleons = [Baryon("n", M_NEUTRON, 0, -1.0, 2, 1.0, 1.0, 1.0, 0.0),
                Baryon("p", M_PROTON, 1, +1.0, 2, 1.0, 1.0, 1.0, 0.0)]
    return RMFModel(name = "DD2-N-raduta-" * (muons ? "emu" : "e"), nsat = p.nsat,
                    m_sigma = p.m_sigma, m_omega = p.m_omega, m_rho = p.m_rho, m_phi = p.m_phi,
                    Gs0 = p.Gamma_sigma, Gw0 = p.Gamma_omega, Gr0 = p.Gamma_rho,
                    sigma_abcd = p.sigma_abcd, omega_abcd = p.omega_abcd, a_rho = p.a_rho,
                    baryons = nucleons, muons = muons)
end

# Typel's rational density dependence h(x) = a (1 + b (x + d)^2) / (1 + c (x + d)^2) and its derivative.
typel(x, (a, b, c, d)) = a * (1 + b * (x + d)^2) / (1 + c * (x + d)^2)
typel_derivative(x, (a, b, c, d)) = 2a * (x + d) * (b - c) / (1 + c * (x + d)^2)^2

"""
    couplings(M, n)

Gamma_sigma, Gamma_omega, Gamma_rho at baryon density `n` [MeV^3] and their derivatives with respect to n
(the derivatives enter the rearrangement self-energy Sigma_R)."""
function couplings(M::RMFModel, n::Real)
    inv_nsat = 1 / (M.nsat * HBARC3)
    x = n * inv_nsat
    Gs = M.Gs0 * typel(x, M.sigma_abcd)
    Gw = M.Gw0 * typel(x, M.omega_abcd)
    Gr = M.Gr0 * exp(-M.a_rho * (x - 1))
    return (Gs = Gs, Gw = Gw, Gr = Gr,
            dGs = M.Gs0 * typel_derivative(x, M.sigma_abcd) * inv_nsat,
            dGw = M.Gw0 * typel_derivative(x, M.omega_abcd) * inv_nsat,
            dGr = -M.a_rho * Gr * inv_nsat)
end

"""Effective mass and effective chemical potential nu_b of baryon `b` for meson fields (sigma, omega, rho, phi),
neutron effective chemical potential nu_n = mu_n - Sigma_R and charge chemical potential mu_Q = mu_n - mu_p."""
@inline function baryon_effective(b::Baryon, cp, sigma, omega, rho, phi, nu_n, mu_Q)
    mstar = b.mass - b.xs * cp.Gs * sigma
    nu = nu_n - b.charge * mu_Q - (b.xw * cp.Gw * omega + b.xr * cp.Gr * b.tau * rho + b.xphi * cp.Gw * phi)
    return mstar, nu
end
