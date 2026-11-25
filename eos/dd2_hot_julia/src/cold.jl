# Cold (T = 0), neutrino-free, charge-neutral matter in beta equilibrium.
#
#   m_sigma^2 sigma = Gamma_sigma sum_b x_sigma,b ns_b       m_omega^2 omega = Gamma_omega sum_b x_omega,b n_b
#   m_rho^2 rho     = Gamma_rho sum_b x_rho,b tau_b n_b      m_phi^2 phi     = Gamma_omega sum_b x_phi,b n_b
#   m*_b = m_b - x_sigma,b Gamma_sigma sigma
#   mu_b = sqrt(kF_b^2 + m*_b^2) + x_omega,b Gamma_omega omega + x_rho,b Gamma_rho tau_b rho + x_phi,b Gamma_omega phi + Sigma_R
#   Sigma_R = Gamma_omega' omega sum x_omega n + Gamma_rho' rho sum x_rho tau n + Gamma_omega' phi sum x_phi n
#             - Gamma_sigma' sigma sum x_sigma ns                                     (' = d/dn)
#   mu_b = mu_n - q_b mu_e, mu_mu = mu_e; sum_b q_b n_b = n_e + n_mu; sum_b n_b = n.
# Sigma_R is common to all baryons, so the unknowns are y = (sigma, omega, rho, phi, nu_n = mu_n - Sigma_R, mu_e).
# eps = sum_b eps_b + (m_s^2 s^2 + m_w^2 w^2 + m_r^2 r^2 + m_phi^2 phi^2)/2 + leptons; P = mu_n n - eps (Gibbs), checked
# against P = sum_b p_b + (-m_s^2 s^2 + m_w^2 w^2 + m_r^2 r^2 + m_phi^2 phi^2)/2 + n Sigma_R + leptons.

"""All densities of cold matter for unknowns y at baryon density n [MeV^3] (generic in the element type of y)."""
function cold_matter(M::RMFModel, y, n)
    sigma, omega, rho, phi, nu_n, mu_e = y
    cp = couplings(M, n)
    z = zero(sigma * nu_n * mu_e)
    Ss = Sw = Sr = Sphi = Q = NB = Eb = Pb = z
    nspecies = Vector{typeof(z)}(undef, length(M.baryons))
    thr = Vector{typeof(z)}(undef, length(M.baryons) + 1)
    for (i, b) in enumerate(M.baryons)
        mstar, nu = baryon_effective(b, cp, sigma, omega, rho, phi, nu_n, mu_e)
        sea = (mstar > 0 && nu > mstar) ? fermi_sea_T0(mstar, sqrt((nu - mstar) * (nu + mstar)), b.g) :
              (n = z, ns = z, e = z, p = z)
        Ss += b.xs * sea.ns
        Sw += b.xw * sea.n
        Sr += b.xr * b.tau * sea.n
        Sphi += b.xphi * sea.n
        Q += b.charge * sea.n
        NB += sea.n
        Eb += sea.e
        Pb += sea.p
        nspecies[i] = sea.n
        thr[i] = nu - mstar                  # Fermi energy above the effective mass: > 0 present, < 0 absent
    end
    lepton(mass) = mu_e > mass ? fermi_sea_T0(mass, sqrt((mu_e - mass) * (mu_e + mass)), 2) : (n = z, ns = z, e = z, p = z)
    ele = lepton(M.m_e)
    muo = M.muons ? lepton(M.m_mu) : (n = z, ns = z, e = z, p = z)
    thr[end] = M.muons ? mu_e - M.m_mu : -one(z)
    return (cp = cp, Ss = Ss, Sw = Sw, Sr = Sr, Sphi = Sphi, Q = Q, NB = NB, Eb = Eb, Pb = Pb,
            nspecies = nspecies, thr = thr, ele = ele, muo = muo)
end

"""Residual of the cold equilibrium equations (field equations in units of the neutron mass; charge and baryon
number relative to n)."""
function cold_residual(M::RMFModel, y, n)
    sigma, omega, rho, phi = y[1], y[2], y[3], y[4]
    c = cold_matter(M, y, n)
    cp = c.cp
    mref = M_NEUTRON
    return [(cp.Gs * c.Ss / M.m_sigma^2 - sigma) / mref,
            (cp.Gw * c.Sw / M.m_omega^2 - omega) / mref,
            (cp.Gr * c.Sr / M.m_rho^2 - rho) / mref,
            (cp.Gw * c.Sphi / M.m_phi^2 - phi) / mref,
            (c.Q - c.ele.n - c.muo.n) / n,
            (c.NB - n) / n]
end

"""Equilibrium state at one density (all densities in fm^-3, energies in MeV, eps and P in MeV fm^-3)."""
struct ColdState
    nB::Float64
    y::Vector{Float64}
    resid::Float64
    eps::Float64
    P::Float64             # Gibbs form mu_n n - eps (the table column)
    P_direct::Float64
    mu_n::Float64
    mu_e::Float64
    SR::Float64
    nspecies::Vector{Float64}
    n_e::Float64
    n_mu::Float64
    thr::Vector{Float64}   # baryons in model order, then the muon (mu_e - m_mu)
end

function cold_state(M::RMFModel, nB::Float64, y::Vector{Float64}, resid::Float64)
    n = nB * HBARC3
    sigma, omega, rho, phi, nu_n, mu_e = y
    c = cold_matter(M, y, n)
    cp = c.cp
    SR = cp.dGw * omega * c.Sw + cp.dGr * rho * c.Sr + cp.dGw * phi * c.Sphi - cp.dGs * sigma * c.Ss
    fields = M.m_omega^2 * omega^2 + M.m_rho^2 * rho^2 + M.m_phi^2 * phi^2
    eps = c.Eb + (M.m_sigma^2 * sigma^2 + fields) / 2 + c.ele.e + c.muo.e
    Pdir = c.Pb + (fields - M.m_sigma^2 * sigma^2) / 2 + n * SR + c.ele.p + c.muo.p
    mu_n = nu_n + SR
    P = mu_n * n - eps
    return ColdState(nB, copy(y), resid, eps / HBARC3, P / HBARC3, Pdir / HBARC3, mu_n, mu_e, SR,
                     c.nspecies ./ HBARC3, c.ele.n / HBARC3, c.muo.n / HBARC3, copy(c.thr))
end

"""Solve the cold equilibrium at nB [fm^-3] from the guess y0."""
function cold_solve(M::RMFModel, nB::Float64, y0::AbstractVector)
    n = nB * HBARC3
    y, res, ok = solve_system(v -> cold_residual(M, v, n), y0; tol = 1e-14)
    return cold_state(M, nB, y, res), ok
end

"""Starting values from nucleonic matter with proton fraction yp at T = 0 (no equilibrium imposed): sigma from its
field equation (bracketed), omega and rho from their sources, nu_n from the neutron Fermi energy, mu_e = mu_n - mu_p."""
function nucleonic_guess(M::RMFModel, nB::Float64, yp::Float64)
    n = nB * HBARC3
    cp = couplings(M, n)
    bn, bp = M.baryons[1], M.baryons[2]
    nn, np = (1 - yp) * n, yp * n
    kn, kp = cbrt(3 * pi^2 * nn), cbrt(3 * pi^2 * np)
    scalar(s) = cp.Gs * (fermi_sea_T0(bn.mass - cp.Gs * s, kn, 2).ns + fermi_sea_T0(bp.mass - cp.Gs * s, kp, 2).ns) /
                M.m_sigma^2 - s
    sigma = brent_root(scalar, 0.0, 0.999 * min(bn.mass, bp.mass) / cp.Gs)
    omega = cp.Gw * n / M.m_omega^2
    rho = cp.Gr * (bn.tau * nn + bp.tau * np) / M.m_rho^2
    nu_n = hypot(kn, bn.mass - cp.Gs * sigma) + cp.Gw * omega + cp.Gr * bn.tau * rho
    nu_p = hypot(kp, bp.mass - cp.Gs * sigma) + cp.Gw * omega + cp.Gr * bp.tau * rho
    return [sigma, omega, rho, 0.0, nu_n, nu_n - nu_p], (sigma = sigma, omega = omega, rho = rho, nu_n = nu_n, nu_p = nu_p)
end

"""First equilibrium state of a sequence: Newton from nucleonic starting values with a few proton fractions."""
function cold_first_state(M::RMFModel, nB::Float64)
    best = nothing
    for yp in (0.02, 0.05, 0.1, 0.01, 0.2)
        y0, _ = nucleonic_guess(M, nB, yp)
        st, ok = cold_solve(M, nB, y0)
        if ok && all(>(0), st.nspecies) && st.n_e > 0
            return st
        end
        if best === nothing || st.resid < best.resid
            best = st
        end
    end
    error("cold_first_state: no equilibrium at nB = $nB (best residual $(best.resid))")
end

"""States on an ascending density list by continuation; if a density fails, it is approached from the last
converged density in 2^h - 1 equal sub-steps (h = 1 ... 12) and then solved at exactly that density. Returns the
states and the number of densities that needed this fallback."""
function cold_sequence(M::RMFModel, densities::AbstractVector{Float64})
    states = ColdState[]
    st = cold_first_state(M, densities[1])
    push!(states, st)
    nfallback = 0
    for nb in densities[2:end]
        last = states[end]
        st, ok = cold_solve(M, nb, last.y)
        nfallback += !ok
        h = 0
        while !ok && h < 12
            h += 1
            yy = last.y
            good = true
            for j in 1:2^h-1
                stj, okj = cold_solve(M, last.nB + (nb - last.nB) * j / 2^h, yy)
                if !okj
                    good = false
                    break
                end
                yy = stj.y
            end
            if good
                st, ok = cold_solve(M, nb, yy)
            end
        end
        ok || error("cold_sequence: no equilibrium at nB = $nb (residual $(st.resid))")
        push!(states, st)
    end
    return states, nfallback
end

species_names(M::RMFModel) = [[b.name for b in M.baryons]; M.muons ? ["mu"] : String[]]

"""Density where species `isp` (index into species_names) changes between absent and present, between the solved
states a and b (Brent's method on its threshold excess, solved from the nearer state)."""
function cold_event_density(M::RMFModel, isp::Int, a::ColdState, b::ColdState)
    mid = (a.nB + b.nB) / 2
    f(x) = cold_solve(M, x, x < mid ? a.y : b.y)[1].thr[isp]
    return brent_root(f, a.nB, b.nB)
end

present(st::ColdState, isp::Int, nbaryons::Int) = isp <= nbaryons ? st.nspecies[isp] > 0 : st.n_mu > 0

"""Every species event (appearance or disappearance) between consecutive rows, sorted by density."""
function cold_events(M::RMFModel, states::Vector{ColdState})
    nbar = length(M.baryons)
    names = species_names(M)
    events = NamedTuple[]
    for (a, b) in zip(states[1:end-1], states[2:end])
        for isp in eachindex(names)
            pa, pb = present(a, isp, nbar), present(b, isp, nbar)
            if pa != pb
                ne = cold_event_density(M, isp, a, b)
                se, ok = cold_solve(M, ne, ne < (a.nB + b.nB) / 2 ? a.y : b.y)
                ok || error("event state not converged")
                push!(events, (species = names[isp], direction = pb ? "appears" : "disappears", state = se))
            end
        end
    end
    sort!(events, by = e -> e.state.nB)
    return events
end

"""The uniform cold core grid 0.04, 0.0401, ..., 1.25 fm^-3 (nodes k 1e-4 rounded to 10 decimals, as in the
reference builder: numpy arange followed by round(., 10))."""
function cold_uniform_grid()
    K = round(Int, (N_CORE_LAST - N_CORE_FIRST) / COLD_GRID_STEP)
    return [round((N_CORE_FIRST + i * COLD_GRID_STEP) * 1e10) / 1e10 for i in 0:K]
end

"""Cold core rows: uniform grid plus one row at every species event."""
function cold_core(M::RMFModel)
    grid = cold_uniform_grid()
    states, nfallback = cold_sequence(M, grid)
    events = cold_events(M, states)
    core = copy(states)
    for e in events
        if minimum(abs(s.nB - e.state.nB) for s in core) > 1e-11
            push!(core, e.state)
        end
    end
    sort!(core, by = s -> s.nB)
    return core, events, grid, nfallback
end

"""Event refinement (build_refined.py recipe): around each event n_e the uniform rows closer than DNEAR are replaced by
native rows at n_e -+ D q^-k (k = 1, 2, ...) down to DMIN, D the distance of the first uniform row beyond DNEAR."""
function cold_refine(M::RMFModel, core::Vector{ColdState}, events)
    nbc = [s.nB for s in core]
    N = length(nbc)
    drop = falses(N)
    new_n = Float64[]
    for ne in sort([e.state.nB for e in events])
        ie = argmin(abs.(nbc .- ne))
        abs(nbc[ie] - ne) < 1e-11 || error("event row missing")
        for sgn in (-1, 1)
            j = ie + sgn
            while 1 < j < N && abs(nbc[j] - ne) < REFINE_DNEAR
                drop[j] = true
                j += sgn
            end
            D = abs(nbc[j] - ne)
            k = 1
            while D * REFINE_Q^Float64(-k) > REFINE_DMIN
                push!(new_n, ne + sgn * D * REFINE_Q^Float64(-k))
                k += 1
            end
        end
    end
    added = ColdState[]
    for n in sort(new_n)
        i = clamp(searchsortedfirst(nbc, n) - 1, 1, N)
        st, ok = cold_solve(M, n, core[i].y)
        ok || error("refined row not converged at $n")
        push!(added, st)
    end
    refined = sort([core[.!drop]; added], by = s -> s.nB)
    return refined, (rows_added = length(added), uniform_rows_replaced = count(drop))
end
