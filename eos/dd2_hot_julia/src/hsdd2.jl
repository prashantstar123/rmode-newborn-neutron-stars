# The public HS(DD2) table (stellarcollapse.org, Hempel_DD2EOS_rho234_temp180_ye60_version_1.1_20120817.h5) and the
# comparison of our uniform DD2 matter with it at fixed (T, n_B, Y_p = Y_e).
#
# Table conventions (O'Connor & Ott 2010 layout): logrho = log10(rho [g cm^-3]), logtemp = log10(T [MeV]), ye;
# logpress = log10(P [dyn cm^-2]), logenergy = log10(e_int [erg g^-1] + energy_shift), entropy [k_B per baryon],
# mu_e (with rest mass) and munu = mu_e - mu_n + mu_p [MeV]; Xh, Xa mass fractions of heavy nuclei and alphas.
# n_B = rho / m_u. Electrons, positrons and photons are included in P, e and s.

const HSDD2_FILE = "Hempel_DD2EOS_rho234_temp180_ye60_version_1.1_20120817.h5.bz2"

"""Needed datasets of the HS(DD2) table; 3D arrays indexed [i_rho, i_T, i_ye] (HDF5.jl returns the C-ordered
datasets with reversed dimensions)."""
struct HSTable
    logrho::Vector{Float64}
    logtemp::Vector{Float64}
    ye::Vector{Float64}
    logpress::Array{Float64,3}
    logenergy::Array{Float64,3}
    entropy::Array{Float64,3}
    munu::Array{Float64,3}
    mu_e::Array{Float64,3}
    Xh::Array{Float64,3}
    Xa::Array{Float64,3}
    energy_shift::Float64
    path::String
end

function read_hsdd2(path::AbstractString)
    HDF5.h5open(path, "r") do f
        lr, lt, ye = vec(read(f["logrho"])), vec(read(f["logtemp"])), vec(read(f["ye"]))
        get3(k) = begin
            a = read(f[k])
            size(a) == (length(lr), length(lt), length(ye)) || error("unexpected shape of $k: $(size(a))")
            Array{Float64,3}(a)
        end
        shift = Float64(read(f["energy_shift"])[1])
        HSTable(Float64.(lr), Float64.(lt), Float64.(ye), get3("logpress"), get3("logenergy"), get3("entropy"),
                get3("munu"), get3("mu_e"), get3("Xh"), get3("Xa"), shift, String(path))
    end
end

"""Baryon density [fm^-3] of every logrho node with the atomic-mass-unit convention."""
hs_nb_nodes(t::HSTable; mass_g = ATOMIC_MASS_G) = [10.0^l / mass_g / 1e39 for l in t.logrho]

"""
    fixed_composition_matter(M, T, nB, Yp)

Uniform nucleonic DD2 matter at temperature T [MeV], baryon density nB [fm^-3] and proton fraction Yp, with
electrons and positrons (n_e - n_e+ = Yp n_B) and photons; no beta equilibrium, no muons, no neutrinos. Unknowns
(sigma, nu_n, nu_p, mu_e); omega and rho follow from the fixed densities. Returns P [MeV fm^-3], s per baryon,
e per baryon [MeV] (including rest masses), mu_e [MeV] and the residual."""
function fixed_composition_matter(M::RMFModel, T::Float64, nB::Float64, Yp::Float64)
    n = nB * HBARC3
    cp = couplings(M, n)
    bn, bp = M.baryons[1], M.baryons[2]
    nn, np = (1 - Yp) * n, Yp * n
    omega = cp.Gw * n / M.m_omega^2
    rho = cp.Gr * (bn.tau * nn + bp.tau * np) / M.m_rho^2
    gases(v) = (fermi_gas(bn.mass - cp.Gs * v[1], v[2], T, 2), fermi_gas(bp.mass - cp.Gs * v[1], v[3], T, 2),
                fermi_gas(M.m_e, v[4], T, 2))
    F(v) = begin
        Fn, Fp, Fe = gases(v)
        [(cp.Gs * (Fn.ns + Fp.ns) / M.m_sigma^2 - v[1]) / M_NEUTRON, (Fn.n - nn) / n, (Fp.n - np) / n, (Fe.n - np) / n]
    end
    _, g = nucleonic_guess(M, nB, Yp)
    kn, kp = cbrt(3 * pi^2 * nn), cbrt(3 * pi^2 * np)
    v0 = [g.sigma, hypot(kn, bn.mass - cp.Gs * g.sigma), hypot(kp, bp.mass - cp.Gs * g.sigma), hypot(kp, M.m_e)]
    v, res, ok = solve_system(F, v0; tol = 1e-14)
    ok || error("fixed_composition_matter: no convergence at T = $T, nB = $nB, Yp = $Yp (residual $res)")
    Fn, Fp, Fe = gases(v)
    sigma = v[1]
    SR = cp.dGw * omega * n + cp.dGr * rho * (bn.tau * nn + bp.tau * np) - cp.dGs * sigma * (Fn.ns + Fp.ns)
    gam = photon_gas(T)
    eb = Fn.e + Fp.e + (M.m_sigma^2 * sigma^2 + M.m_omega^2 * omega^2 + M.m_rho^2 * rho^2) / 2
    pb = Fn.p + Fp.p + (-M.m_sigma^2 * sigma^2 + M.m_omega^2 * omega^2 + M.m_rho^2 * rho^2) / 2 + n * SR
    return (P = (pb + Fe.p + gam.p) / HBARC3, s = (Fn.s + Fp.s + Fe.s + gam.s) / n, e = (eb + Fe.e + gam.e) / n,
            mu_e = v[4], resid = res, sigma = sigma, nu_n = v[2], nu_p = v[3])
end

"""The comparison points of compare_hsdd2_h5.py: table nodes nearest T = 5, 10, 20, 30, 50 MeV, Y_e = 0.1, 0.2, 0.3
and n_B = 0.1, 0.2, 0.4, 0.8 fm^-3 (n_B from rho with m_u, or with m_n as the alternative convention), keeping the
nodes free of heavy nuclei and alphas (Xh, Xa <= 1e-8). Each point: our P, s, e, mu_e against the table's."""
function hsdd2_comparison(t::HSTable; M::RMFModel = dd2_nucleonic(muons = false))
    rows = NamedTuple[]
    for Tt in (5.0, 10.0, 20.0, 30.0, 50.0)
        it = argmin(abs.(t.logtemp .- log10(Tt)))
        for yy in (0.1, 0.2, 0.3)
            iy = argmin(abs.(t.ye .- yy))
            for nbt in (0.1, 0.2, 0.4, 0.8)
                for (conv, mg) in (("m_u", ATOMIC_MASS_G), ("m_n", NEUTRON_MASS_G))
                    ir = argmin(abs.(t.logrho .- log10(nbt * 1e39 * mg)))
                    (t.Xh[ir, it, iy] > 1e-8 || t.Xa[ir, it, iy] > 1e-8) && continue
                    T = 10.0^t.logtemp[it]
                    Y = t.ye[iy]
                    nB = 10.0^t.logrho[ir] / mg / 1e39
                    P_hs = 10.0^t.logpress[ir, it, iy] / MEVFM3_IN_DYNCM2
                    s_hs = t.entropy[ir, it, iy]
                    e_hs = (10.0^t.logenergy[ir, it, iy] - t.energy_shift) * ATOMIC_MASS_G / MEV_IN_ERG
                    o = fixed_composition_matter(M, T, nB, Y)
                    push!(rows, (conv = conv, T = T, Ye = Y, nB = nB, i_rho = ir, i_T = it, i_ye = iy,
                                 P_hs = P_hs, P_ours = o.P, dP = o.P / P_hs - 1, s_hs = s_hs, s_ours = o.s,
                                 ds = o.s / s_hs - 1, e_offset = o.e - e_hs, mu_e_hs = t.mu_e[ir, it, iy],
                                 mu_e_ours = o.mu_e, resid = o.resid))
                end
            end
        end
    end
    return rows
end
