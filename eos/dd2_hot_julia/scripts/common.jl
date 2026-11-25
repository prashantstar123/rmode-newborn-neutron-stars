# Shared helpers of the table builders (included by the scripts; run with julia --project=<this folder>).
using HotDD2EOS
using Printf
const H = HotDD2EOS
const ROOT = dirname(@__DIR__)
const OUT = joinpath(ROOT, "output")
isdir(OUT) || mkpath(OUT)

"""Header fields common to every table."""
function provenance(; extra...)
    d = Dict{String,Any}("built_utc" => H.utc_now(), "code" => "HotDD2EOS (Julia $(VERSION))",
                         "source_sha256" => H.source_hashes(),
                         "script_sha256" => Dict(f => H.file_sha256(joinpath(@__DIR__, f))
                                                 for f in sort(readdir(@__DIR__)) if endswith(f, ".jl")))
    for (k, v) in extra
        d[String(k)] = v
    end
    return d
end

function model_header(M)
    return Dict{String,Any}("model" => M.name, "hbarc" => H.HBARC, "nsat" => M.nsat, "m_sigma" => M.m_sigma,
        "m_omega" => M.m_omega, "m_rho" => M.m_rho, "m_phi" => M.m_phi, "Gamma_sigma" => M.Gs0,
        "Gamma_omega" => M.Gw0, "Gamma_rho" => M.Gr0, "sigma_abcd" => collect(M.sigma_abcd),
        "omega_abcd" => collect(M.omega_abcd), "a_rho" => M.a_rho, "m_e" => M.m_e, "m_mu" => M.m_mu,
        "muons" => M.muons,
        "baryons" => [Dict("name" => b.name, "mass" => b.mass, "charge" => b.charge, "tau" => b.tau,
                           "spin_degeneracy" => b.g, "x_sigma" => b.xs, "x_omega" => b.xw, "x_rho" => b.xr,
                           "x_phi" => b.xphi) for b in M.baryons])
end

joins_header(joins) = Dict("join_species" => [j.species for j in joins], "join_direction" => [j.direction for j in joins],
                           "join_nb_fm3" => [j.nB for j in joins], "join_p_mev" => [j.P for j in joins],
                           "join_eps_mev" => [j.eps for j in joins])

"""Index (0-based, as numpy) of the row of nb[i0+1:end] nearest the density `target`."""
nearest_row(nb, i0, target) = i0 + argmin(abs.(nb[i0+1:end] .- target)) - 1

finite_or_nothing(x) = isfinite(x) ? x : nothing

"""numpy.gradient(f, x) (second-order central differences inside, first-order one-sided at the ends)."""
function np_gradient(f, x)
    n = length(f)
    g = similar(f)
    g[1] = (f[2] - f[1]) / (x[2] - x[1])
    g[n] = (f[n] - f[n-1]) / (x[n] - x[n-1])
    for i in 2:n-1
        a, b = x[i] - x[i-1], x[i+1] - x[i]
        g[i] = (a^2 * f[i+1] - b^2 * f[i-1] + (b^2 - a^2) * f[i]) / (a * b * (a + b))
    end
    return g
end
