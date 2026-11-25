# Finite-temperature, charge-neutral matter in beta equilibrium at fixed entropy per baryon (or fixed T).
#
# Same model as cold.jl; the Fermi seas become Fermi-Dirac gases with antiparticles (fermi_gas). Leptons: e and mu with
# antiparticles (g = 2); for trapped neutrinos nu_e and nu_mu with antineutrinos (g = 1, massless); photons (g = 2).
#   baryons: m* = m - x_sigma Gamma_sigma sigma, nu_b = nu_n - q_b (mu_e - mu_nue) - (vector potentials)
#   beta equilibrium: mu_b = mu_n - q_b (mu_e - mu_nue), mu_mu = mu_e - mu_nue + mu_numu
#   constraints: charge neutrality, baryon number, entropy per baryon s, and
#     trapped: Y_Le = (n_e + n_nue)/n and Y_Lmu = (n_mu + n_numu)/n fixed;  free: mu_nue = mu_numu = 0, no neutrino gas.
#   eps = sum e_b + (m_s^2 s^2 + m_w^2 w^2 + m_r^2 r^2 + m_phi^2 phi^2)/2 + leptons + photons
#   P   = sum p_b + (-m_s^2 s^2 + m_w^2 w^2 + m_r^2 r^2 + m_phi^2 phi^2)/2 + n Sigma_R + leptons + photons (table column)
#   P_gibbs = mu_n n + mu_nue Y_Le n + mu_numu Y_Lmu n + T s - eps (consistency check)
# Unknowns: trapped (sigma, omega, rho, phi, nu_n, mu_e, mu_nue, mu_numu, ln T); free (sigma, omega, rho, phi, nu_n, mu_e, ln T).

"""Snapshot definition: entropy per baryon and lepton content (standard proto-neutron-star stages)."""
struct Snapshot
    name::String
    mode::Symbol          # :trapped or :free
    s::Float64            # entropy per baryon (k_B)
    YLe::Float64
    YLmu::Float64
end

const SNAPSHOTS = Dict("S1" => Snapshot("S1", :trapped, 1.0, 0.4, 0.0),
                       "S2" => Snapshot("S2", :trapped, 2.0, 0.2, 0.0),
                       "S3" => Snapshot("S3", :free, 2.0, 0.0, 0.0))

"""A hot equilibrium problem: model, snapshot (mode and lepton fractions) and the thermal constraint, either the
snapshot's entropy per baryon (T_fixed = NaN) or a fixed temperature (isotherm)."""
struct HotProblem
    M::RMFModel
    snap::Snapshot
    T_fixed::Float64
end
HotProblem(M::RMFModel, snap::Snapshot) = HotProblem(M, snap, NaN)

isotherm(p::HotProblem) = !isnan(p.T_fixed)

function hot_unpack(p::HotProblem, y)
    if p.snap.mode === :trapped
        return y[1], y[2], y[3], y[4], y[5], y[6], y[7], y[8], exp(y[9])
    else
        z = zero(y[1])
        return y[1], y[2], y[3], y[4], y[5], y[6], z, z, exp(y[7])
    end
end

_zero_gas(z) = (n = z, ns = z, e = z, p = z, s = z)

"""All densities of hot matter for unknowns y at baryon density n [MeV^3] (generic in the element type of y)."""
function hot_matter(p::HotProblem, y, n)
    M = p.M
    sigma, omega, rho, phi, nu_n, mu_e, mu_nue, mu_numu, T = hot_unpack(p, y)
    cp = couplings(M, n)
    mu_Q = mu_e - mu_nue                                   # mu_n - mu_p
    z = zero(sigma * nu_n * T)
    Ss = Sw = Sr = Sphi = Q = NB = Eb = Pb = Sb = z
    nspecies = Vector{typeof(z)}(undef, length(M.baryons))
    for (i, b) in enumerate(M.baryons)
        mstar, nu = baryon_effective(b, cp, sigma, omega, rho, phi, nu_n, mu_Q)
        F = fermi_gas(mstar, nu, T, b.g)
        Ss += b.xs * F.ns
        Sw += b.xw * F.n
        Sr += b.xr * b.tau * F.n
        Sphi += b.xphi * F.n
        Q += b.charge * F.n
        NB += F.n
        Eb += F.e
        Pb += F.p
        Sb += F.s
        nspecies[i] = F.n
    end
    trapped = p.snap.mode === :trapped
    mu_mu = trapped ? mu_e - mu_nue + mu_numu : mu_e
    ele = fermi_gas(M.m_e, mu_e, T, 2)
    muo = M.muons ? fermi_gas(M.m_mu, mu_mu, T, 2) : _zero_gas(z)
    nue = trapped ? massless_fermi_gas(mu_nue, T, 1) : _zero_gas(z)
    numu = trapped ? massless_fermi_gas(mu_numu, T, 1) : _zero_gas(z)
    gam = photon_gas(T)
    return (cp = cp, T = T, Ss = Ss, Sw = Sw, Sr = Sr, Sphi = Sphi, Q = Q, NB = NB, Eb = Eb, Pb = Pb, Sb = Sb,
            nspecies = nspecies, mu_mu = mu_mu, ele = ele, muo = muo, nue = nue, numu = numu, gam = gam)
end

"""Residual vector of the hot equilibrium equations."""
function hot_residual(p::HotProblem, y, n)
    M = p.M
    sigma, omega, rho, phi = y[1], y[2], y[3], y[4]
    h = hot_matter(p, y, n)
    cp = h.cp
    mref = M_NEUTRON
    stot = h.Sb + h.ele.s + h.muo.s + h.nue.s + h.numu.s + h.gam.s
    r = [(cp.Gs * h.Ss / M.m_sigma^2 - sigma) / mref,
         (cp.Gw * h.Sw / M.m_omega^2 - omega) / mref,
         (cp.Gr * h.Sr / M.m_rho^2 - rho) / mref,
         (cp.Gw * h.Sphi / M.m_phi^2 - phi) / mref,
         (h.Q - h.ele.n - h.muo.n) / n,
         (h.NB - n) / n]
    if p.snap.mode === :trapped
        push!(r, (h.ele.n + h.nue.n) / n - p.snap.YLe)
        push!(r, (h.muo.n + h.numu.n) / n - p.snap.YLmu)
    end
    push!(r, isotherm(p) ? y[end] - log(p.T_fixed) : stot / n - p.snap.s)
    return r
end

"""Equilibrium state (nB in fm^-3; T, chemical potentials, fields in MeV; eps, P in MeV fm^-3; Y = n_i / nB)."""
struct HotState
    nB::Float64
    y::Vector{Float64}
    resid::Float64
    T::Float64
    eps::Float64
    P::Float64
    P_gibbs::Float64
    s_per_b::Float64
    mu_n::Float64
    mu_e::Float64
    mu_nue::Float64
    mu_numu::Float64
    mu_mu::Float64
    SR::Float64
    sigma::Float64
    omega::Float64
    rho::Float64
    phi::Float64
    Y_e::Float64
    Y_mu::Float64
    Y_nue::Float64
    Y_numu::Float64
    Y_baryon::Vector{Float64}       # model order (n, p)
end

function hot_state(p::HotProblem, nB::Float64, y::Vector{Float64}, resid::Float64)
    M = p.M
    n = nB * HBARC3
    sigma, omega, rho, phi, nu_n, mu_e, mu_nue, mu_numu, T = hot_unpack(p, y)
    h = hot_matter(p, y, n)
    cp = h.cp
    SR = cp.dGw * omega * h.Sw + cp.dGr * rho * h.Sr + cp.dGw * phi * h.Sphi - cp.dGs * sigma * h.Ss
    fields = M.m_omega^2 * omega^2 + M.m_rho^2 * rho^2 + M.m_phi^2 * phi^2
    lep_e = h.ele.e + h.muo.e + h.nue.e + h.numu.e + h.gam.e
    lep_p = h.ele.p + h.muo.p + h.nue.p + h.numu.p + h.gam.p
    stot = h.Sb + h.ele.s + h.muo.s + h.nue.s + h.numu.s + h.gam.s
    eps = h.Eb + (M.m_sigma^2 * sigma^2 + fields) / 2 + lep_e
    P = h.Pb + (fields - M.m_sigma^2 * sigma^2) / 2 + n * SR + lep_p
    mu_n = nu_n + SR
    Pg = mu_n * n + (p.snap.mode === :trapped ? mu_nue * (h.ele.n + h.nue.n) + mu_numu * (h.muo.n + h.numu.n) : 0.0) +
         T * stot - eps
    return HotState(nB, copy(y), resid, T, eps / HBARC3, P / HBARC3, Pg / HBARC3, stot / n, mu_n, mu_e, mu_nue, mu_numu,
                    h.mu_mu, SR, sigma, omega, rho, phi, h.ele.n / n, h.muo.n / n, h.nue.n / n, h.numu.n / n,
                    h.nspecies ./ n)
end

function hot_solve(p::HotProblem, nB::Float64, y0::AbstractVector; tol = 1e-13)
    n = nB * HBARC3
    y, res, ok = solve_system(v -> hot_residual(p, v, n), y0; tol = tol)
    return hot_state(p, nB, y, res), ok
end

"""Starting values at one density from nucleonic matter with proton fraction yp (T = 0 fields), electrons with
n_e = yp n_B, the neutrino chemical potential from beta equilibrium, and temperature T0."""
function hot_guess(p::HotProblem, nB::Float64, yp::Float64, T0::Float64)
    y0, g = nucleonic_guess(p.M, nB, yp)
    mu_Q = g.nu_n - g.nu_p
    if p.snap.mode === :trapped
        mu_e = hypot(cbrt(3 * pi^2 * yp * nB * HBARC3), p.M.m_e)
        return [y0[1], y0[2], y0[3], 0.0, y0[5], mu_e, mu_e - mu_Q, 0.0, log(T0)]
    end
    return [y0[1], y0[2], y0[3], 0.0, y0[5], mu_Q, log(T0)]
end

"""First state of an isentrope: the isotherm T = 10 MeV from physical starting values, then the isentrope from it."""
function hot_first_state(M::RMFModel, snap::Snapshot, nB::Float64)
    iso = HotProblem(M, snap, 10.0)
    yps = snap.mode === :trapped ? (0.30, 0.25, 0.35, 0.20, 0.15) : (0.05, 0.08, 0.03, 0.10)
    best = nothing
    for yp in yps
        st, ok = hot_solve(iso, nB, hot_guess(iso, nB, yp, 10.0))
        if best === nothing || st.resid < best.resid
            best = st
        end
        ok && break
    end
    best.resid < 1e-12 || error("isotherm start failed: residual $(best.resid)")
    prob = HotProblem(M, snap)
    st, ok = hot_solve(prob, nB, best.y)
    ok || error("isentrope start failed: residual $(st.resid)")
    return prob, st
end

"""Log-uniform hot core grid N_CORE_FIRST (N_CORE_LAST/N_CORE_FIRST)^(i/npts), i = 0 ... npts, last node exact."""
function hot_core_grid(npts::Int = HOT_GRID_POINTS)
    ratio = N_CORE_LAST / N_CORE_FIRST
    g = [N_CORE_FIRST * ratio^(i / npts) for i in 0:npts]
    g[end] = N_CORE_LAST
    return g
end

"""Isentrope on the hot core grid by continuation in density (linear predictor in ln n_B; sub-steps on failure).
Returns the problem, the states and how often the predictor or the direct solve failed."""
function hot_sequence(M::RMFModel, snap::Snapshot; grid = hot_core_grid())
    prob, st = hot_first_state(M, snap, grid[1])
    states = [st]
    npredictor_failed = nsubstep = 0
    for k in 2:length(grid)
        nb = grid[k]
        last = states[end]
        guess = last.y
        if length(states) >= 2
            prev = states[end-1]
            w = log(nb / last.nB) / log(last.nB / prev.nB)
            guess = last.y .+ w .* (last.y .- prev.y)
        end
        st, ok = hot_solve(prob, nb, guess)
        if !ok
            npredictor_failed += 1
            st, ok = hot_solve(prob, nb, last.y)
        end
        nsubstep += !ok
        for nsub in (8, 64)                    # fallback: approach nb in sub-steps, then solve at exactly nb
            ok && break
            yy = last.y
            good = true
            for j in 1:nsub-1
                stj, okj = hot_solve(prob, last.nB + (nb - last.nB) * j / nsub, yy)
                if !okj
                    good = false
                    break
                end
                yy = stj.y
            end
            if good
                st, ok = hot_solve(prob, nb, yy)
            end
        end
        ok || error("hot_sequence $(snap.name): no equilibrium at nB = $nb (residual $(st.resid))")
        push!(states, st)
    end
    return prob, states, (predictor_failed = npredictor_failed, substep_fallback = nsubstep)
end
