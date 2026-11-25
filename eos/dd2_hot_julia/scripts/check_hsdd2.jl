# Check of the Julia hot DD2 matter against the public HS(DD2) table at the points of eos/dd2_hot/compare_hsdd2_h5.py:
# uniform-matter table nodes near T = 5, 10, 20, 30, 50 MeV, Y_e = 0.1, 0.2, 0.3, n_B = 0.1, 0.2, 0.4, 0.8 fm^-3, with
# n_B from rho by the atomic mass unit (48 points; the neutron-mass convention is evaluated as well). Our matter is
# evaluated at the same T, n_B and Y_p = Y_e without beta equilibrium (nucleons, e+-, photons, as in the table).
# usage: julia --project=. scripts/check_hsdd2.jl /path/to/hsdd2.h5     (writes output/hsdd2_check.json)
include(joinpath(@__DIR__, "common.jl"))
import JSON3

h5 = ARGS[1]
t0 = time()
tab = H.read_hsdd2(h5)
rows = H.hsdd2_comparison(tab)
summary = Dict{String,Any}()
for conv in ("m_u", "m_n")
    R = [r for r in rows if r.conv == conv]
    eo = [r.e_offset for r in R]
    summary[conv] = Dict("points" => length(R), "max_abs_dP" => maximum(abs(r.dP) for r in R),
                         "max_abs_ds" => maximum(abs(r.ds) for r in R), "e_offset_mean" => sum(eo) / length(eo),
                         "e_offset_spread" => maximum(eo) - minimum(eo),
                         "max_abs_dmu_e" => maximum(abs(r.mu_e_ours - r.mu_e_hs) for r in R),
                         "max_solver_residual" => maximum(r.resid for r in R))
end
out = merge(provenance(), Dict("source" => "stellarcollapse.org " * H.HSDD2_FILE, "h5_sha256" => H.file_sha256(h5),
           "conventions" => summary, "rows" => [Dict(String(k) => v for (k, v) in pairs(r)) for r in rows],
           "seconds" => time() - t0))
open(joinpath(OUT, "hsdd2_check.json"), "w") do io
    JSON3.pretty(io, out)
    println(io)
end
for conv in ("m_u", "m_n")
    s = summary[conv]
    @printf("%s: %d points; max |dP| %.3e, max |ds| %.3e, e offset mean %.6f spread %.6f MeV, max |dmu_e| %.3e MeV, max residual %.2e\n",
            conv, s["points"], s["max_abs_dP"], s["max_abs_ds"], s["e_offset_mean"], s["e_offset_spread"], s["max_abs_dmu_e"],
            s["max_solver_residual"])
end
