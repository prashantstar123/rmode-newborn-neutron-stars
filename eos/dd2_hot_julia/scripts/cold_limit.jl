# Cold limit of the finite-temperature solver: neutrino-free isotherms (the S3 mode with T fixed) at T = 0.1, 0.05 and
# 0.025 MeV on cold-grid densities away from the muon onset, extrapolated to T = 0 with X(T) = X0 + a T^2 + b T^4 (the
# Sommerfeld form at fixed n_B; the extrapolation error is O(T^6)), and compared with the cold reference table
# eos/dd2_cold/tables/DD2_N_emu.npz (read-only) and with this package's cold table at the same rows.
# usage: julia --project=. scripts/cold_limit.jl        (writes output/cold_limit.json)
include(joinpath(@__DIR__, "common.jl"))
import JSON3

const RREF = dirname(dirname(ROOT))
M = H.dd2_nucleonic(muons = true)
ref = H.read_npz(joinpath(RREF, "eos/dd2_cold/tables/DD2_N_emu.npz"))
jh, jc = H.read_table(OUT, "DD2_N_emu_cold")
const IC_REF = Int(ref["i_core_start"][])
const IC_JUL = Int(jh.i_core_start)
iso(T) = H.HotProblem(M, H.SNAPSHOTS["S3"], T)
temps = (0.1, 0.05, 0.025)
quantities = ("P", "eps", "mu_n", "mu_e", "sigma", "omega", "rho", "Y_p", "Y_e", "Y_mu")
rows = Dict{String,Any}[]
for nb in (0.05, 0.08, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2)
    i = findfirst(==(nb), ref["core_nb_fm3"])            # exact grid node (rounded to 10 decimals in both tables)
    j = findfirst(==(nb), jc["core_nb_fm3"])
    y = [ref["core_sigma_mev"][i], ref["core_omega_mev"][i], ref["core_rho_mev"][i], 0.0,
         ref["core_mu_n_mev"][i] - ref["core_SigmaR_mev"][i], ref["core_mu_e_mev"][i], log(temps[1])]
    vals = Dict(q => Float64[] for q in quantities)
    for T in temps
        st, ok = H.hot_solve(iso(T), nb, [y[1:end-1]; log(T)])
        ok || error("isotherm failed at nB = $nb, T = $T")
        y = st.y
        for (q, v) in zip(quantities, (st.P, st.eps, st.mu_n, st.mu_e, st.sigma, st.omega, st.rho, st.Y_baryon[2], st.Y_e, st.Y_mu))
            push!(vals[q], v)
        end
    end
    A = [T^k for T in temps, k in (0, 2, 4)]
    refv = Dict("P" => ref["p_mev"][i+IC_REF], "eps" => ref["eps_mev"][i+IC_REF],
                "mu_n" => ref["core_mu_n_mev"][i], "mu_e" => ref["core_mu_e_mev"][i], "sigma" => ref["core_sigma_mev"][i],
                "omega" => ref["core_omega_mev"][i], "rho" => ref["core_rho_mev"][i], "Y_p" => ref["Y_p"][i], "Y_e" => ref["Y_e"][i],
                "Y_mu" => ref["Y_mu"][i])
    jv = Dict("P" => jc["p_mev"][j+IC_JUL], "eps" => jc["eps_mev"][j+IC_JUL], "mu_n" => jc["core_mu_n_mev"][j],
              "mu_e" => jc["core_mu_e_mev"][j], "sigma" => jc["core_sigma_mev"][j], "omega" => jc["core_omega_mev"][j],
              "rho" => jc["core_rho_mev"][j], "Y_p" => jc["Y_p"][j], "Y_e" => jc["Y_e"][j], "Y_mu" => jc["Y_mu"][j])
    row = Dict{String,Any}("nB" => nb)
    for q in quantities
        x0 = (A \ vals[q])[1]
        r = refv[q]
        row[q] = Dict("T0_extrapolated" => x0, "reference_cold" => r, "julia_cold" => jv[q], "at_lowest_T" => vals[q][end],
                      "rel_diff_extrapolated_vs_reference" => r == 0 ? nothing : x0 / r - 1,
                      "abs_diff_extrapolated_vs_reference" => x0 - r,
                      "rel_diff_lowest_T_vs_reference" => r == 0 ? nothing : vals[q][end] / r - 1)
    end
    push!(rows, row)
end
maxrel = Dict(q => maximum(abs(r[q]["rel_diff_extrapolated_vs_reference"]) for r in rows
                           if r[q]["rel_diff_extrapolated_vs_reference"] !== nothing) for q in quantities if q != "Y_mu")
open(joinpath(OUT, "cold_limit.json"), "w") do io
    JSON3.pretty(io, merge(provenance(), Dict("temperatures_MeV" => collect(temps), "fit" => "X0 + a T^2 + b T^4",
                                              "max_rel_extrapolated_vs_reference" => maxrel, "rows" => rows)))
    println(io)
end
for q in quantities
    q == "Y_mu" && continue
    @printf("%-6s max |T->0 extrapolation / cold reference - 1| = %.2e   (at T = %.3f MeV: %.2e)\n", q, maxrel[q], temps[end],
            maximum(abs(r[q]["rel_diff_lowest_T_vs_reference"]) for r in rows))
end
@printf("Y_mu   max |T->0 extrapolation - cold reference| = %.2e (absolute)\n", maximum(abs(r["Y_mu"]["abs_diff_extrapolated_vs_reference"]) for r in rows))
