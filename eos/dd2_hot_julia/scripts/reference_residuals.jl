# Diagnostic: the Julia equilibrium equations evaluated at the stored Python reference states (read-only .npz) and at
# the Julia states. A residual here measures how well a stored row solves the model equations, independent of either
# solver's path; differences between the two tables can then be traced to the reference's root tolerance.
# Reference unknowns: sigma, omega, rho, phi, nu_n = mu_n - Sigma_R, mu_e (cold); plus mu_nue, ln T (hot) and, for
# trapped snapshots, mu_numu recovered from the stored Y_numu with the exact massless relation (not stored).
# usage: julia --project=. scripts/reference_residuals.jl        (writes output/reference_residuals.json)
include(joinpath(@__DIR__, "common.jl"))
import JSON3

const RREF = dirname(dirname(ROOT))     # repository root
M = H.dd2_nucleonic(muons = true)

function summarize(res::Matrix{Float64}, names, nb)
    d = Dict{String,Any}()
    for (j, nm) in enumerate(names)
        i = argmax(res[:, j])
        d[nm] = Dict("max_abs" => res[i, j], "row" => i - 1, "nB" => nb[i])
    end
    return d
end

function cold_residuals(nb, sigma, omega, rho, phi, nu_n, mu_e)
    res = zeros(length(nb), 6)
    for i in eachindex(nb)
        r = H.cold_residual(M, [sigma[i], omega[i], rho[i], phi[i], nu_n[i], mu_e[i]], nb[i] * H.HBARC3)
        res[i, :] .= abs.(r)
    end
    return res
end

function hot_residuals(snap, nb, T, sigma, omega, rho, phi, nu_n, mu_e, mu_nue, Y_numu)
    prob = H.HotProblem(M, snap)
    k = snap.mode === :trapped ? 9 : 7
    res = zeros(length(nb), k)
    for i in eachindex(nb)
        n = nb[i] * H.HBARC3
        y = if snap.mode === :trapped
            target = Y_numu[i] * n                    # n_numu = (mu^3 + pi^2 T^2 mu)/(6 pi^2), g = 1
            L = cbrt(6pi^2 * abs(target)) + 10T[i] + 1
            mnumu = target == 0 ? 0.0 : H.brent_root(m -> H.massless_fermi_gas(m, T[i], 1).n - target, -L, L)
            [sigma[i], omega[i], rho[i], phi[i], nu_n[i], mu_e[i], mu_nue[i], mnumu, log(T[i])]
        else
            [sigma[i], omega[i], rho[i], phi[i], nu_n[i], mu_e[i], log(T[i])]
        end
        res[i, :] .= abs.(H.hot_residual(prob, y, n))
    end
    return res
end

out = Dict{String,Any}()
coldnames = ["sigma", "omega", "rho", "phi", "charge", "baryon_number"]
for (label, path, jname) in (("cold", "eos/dd2_cold/tables/DD2_N_emu.npz", "DD2_N_emu_cold"),
                             ("cold_refined", "eos/dd2_cold/tables_refined/DD2_N_emu.npz", "DD2_N_emu_cold_refined"))
    z = H.read_npz(joinpath(RREF, path))
    nb = z["core_nb_fm3"]
    rref = cold_residuals(nb, z["core_sigma_mev"], z["core_omega_mev"], z["core_rho_mev"], z["core_phi_mev"],
                          z["core_mu_n_mev"] .- z["core_SigmaR_mev"], z["core_mu_e_mev"])
    hdr, c = H.read_table(OUT, jname)
    rj = cold_residuals(c["core_nb_fm3"], c["core_sigma_mev"], c["core_omega_mev"], c["core_rho_mev"], c["core_phi_mev"],
                        c["core_mu_n_mev"] .- c["core_SigmaR_mev"], c["core_mu_e_mev"])
    out[label] = Dict("reference" => path, "reference_states" => summarize(rref, coldnames, nb),
                      "julia_states" => summarize(rj, coldnames, c["core_nb_fm3"]))
    @printf("%-13s reference max residual %.2e, julia %.2e\n", label, maximum(rref), maximum(rj))
end
for s in ("S1", "S2", "S3")
    snap = H.SNAPSHOTS[s]
    names = snap.mode === :trapped ? [coldnames; "Y_Le"; "Y_Lmu"; "entropy"] : [coldnames; "entropy"]
    path = "eos/dd2_hot/tables/DD2_N_emu_$(s).npz"
    z = H.read_npz(joinpath(RREF, path))
    nb = z["core_nb_fm3"]
    rref = hot_residuals(snap, nb, z["core_T_mev"], z["core_sigma_mev"], z["core_omega_mev"], z["core_rho_mev"],
                         z["core_phi_mev"], z["core_mu_n_mev"] .- z["core_SigmaR_mev"], z["core_mu_e_mev"],
                         z["core_mu_nue_mev"], z["Y_numu"])
    hdr, c = H.read_table(OUT, "DD2_N_emu_$(s)")
    rj = hot_residuals(snap, c["core_nb_fm3"], c["core_T_mev"], c["core_sigma_mev"], c["core_omega_mev"], c["core_rho_mev"],
                       c["core_phi_mev"], c["core_mu_n_mev"] .- c["core_SigmaR_mev"], c["core_mu_e_mev"],
                       c["core_mu_nue_mev"], c["Y_numu"])
    out[s] = Dict("reference" => path, "reference_states" => summarize(rref, names, nb),
                  "julia_states" => summarize(rj, names, c["core_nb_fm3"]))
    @printf("%-13s reference max residual %.2e, julia %.2e\n", s, maximum(rref), maximum(rj))
end
open(joinpath(OUT, "reference_residuals.json"), "w") do io
    JSON3.pretty(io, merge(provenance(), Dict("note" => "max |residual| per equation of the Julia equations; rows 0-based",
                                              "results" => out)))
    println(io)
end
