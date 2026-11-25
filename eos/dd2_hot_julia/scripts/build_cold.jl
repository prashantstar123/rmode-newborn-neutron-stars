# Cold DD2_N_emu (T = 0, neutrino free; n, p, e, mu): the uniform-grid table with one row at every species event
# (recipe of eos/dd2_cold/build_tables.py) and its event-refined version (build_refined.py).
# Writes output/DD2_N_emu_cold.* and output/DD2_N_emu_cold_refined.*.
# usage: julia --project=. scripts/build_cold.jl
include(joinpath(@__DIR__, "common.jl"))

function cold_groups(M, core, crust)
    nb = [s.nB for s in core]
    eps = [s.eps for s in core]
    P = [s.P for s in core]
    br = H.first_law_bridge(crust.nb[end], crust.eps[end], crust.P[end], nb[1], eps[1], P[1]; convex_fallback = false)
    nbr, ebr, pbr = H.bridge_rows(br)
    NB, EPS, PP = [crust.nb; nbr; nb], [crust.eps; ebr; eps], [crust.P; pbr; P]
    Y(i) = [s.nspecies[i] / s.nB for s in core]
    groups = [("table", ["nb_fm3", "eps_mev", "p_mev"], [NB, EPS, PP]),
              ("core", ["core_nb_fm3", "core_mu_n_mev", "core_mu_e_mev", "core_sigma_mev", "core_omega_mev",
                        "core_rho_mev", "core_phi_mev", "core_SigmaR_mev", "Y_n", "Y_p", "Y_e", "Y_mu"],
               [nb, [s.mu_n for s in core], [s.mu_e for s in core], [s.y[1] for s in core], [s.y[2] for s in core],
                [s.y[3] for s in core], [s.y[4] for s in core], [s.SR for s in core], Y(1), Y(2),
                [s.n_e / s.nB for s in core], [s.n_mu / s.nB for s in core]]),
              ("diag", ["core_P_direct_mev", "core_resid"], [[s.P_direct for s in core], [s.resid for s in core]])]
    sec = diff(PP[length(crust.nb)+length(nbr)+1:end]) ./ diff(eps)
    bc = H.bridge_checks(br)
    checks = Dict{String,Any}("max_solver_residual" => maximum(s.resid for s in core),
        "max_gibbs_vs_direct_pressure" => maximum(abs(s.P / s.P_direct - 1) for s in core),
        "eps_increasing" => all(diff(eps) .> 0), "P_increasing" => all(diff(P) .> 0),
        "max_dP_deps" => maximum(sec), "min_dP_deps" => minimum(sec),
        "mu_n_equals_enthalpy_per_baryon" => maximum(abs((s.eps + s.P) / s.nB / s.mu_n - 1) for s in core),
        "min_mu_e_mev" => minimum(s.mu_e for s in core),
        "full_table_increasing" => all(diff(NB) .> 0) && all(diff(EPS) .> 0) && all(diff(PP) .> 0))
    for (k, v) in pairs(bc)
        checks[String(k)] = v
    end
    return groups, Dict{String,Any}("i_bridge_start" => length(crust.nb), "i_core_start" => length(crust.nb) + length(nbr),
        "crust" => Dict("source" => crust.source, "source_sha256" => crust.source_sha256, "bps_rows" => length(crust.nb),
                        "bridge_rows" => length(nbr), "n_bps_last" => crust.nb[end], "n_core_first" => nb[1],
                        "bridge_form" => String(br.kind)),
        "checks" => checks)
end

t0 = time()
M = H.dd2_nucleonic(muons = true)
core, events, grid, nfallback = H.cold_core(M)
crust = H.bps_crust()
joins = [(species = e.species, direction = e.direction, nB = e.state.nB, P = e.state.P, eps = e.state.eps) for e in events]
groups, extra = cold_groups(M, core, crust)
hdr = merge(provenance(), extra, joins_header(joins), Dict("kind" => "cold", "parameters" => model_header(M),
            "core_grid" => Dict("n_first" => grid[1], "n_last" => grid[end], "step" => H.COLD_GRID_STEP, "uniform_rows" => length(grid),
                                "rows" => length(core), "rows_needing_substep_fallback" => nfallback),
            "reference_counterpart" => "eos/dd2_cold/tables/DD2_N_emu.npz"))
H.write_table(OUT, "DD2_N_emu_cold", groups, hdr)
@printf("DD2_N_emu_cold: %d core rows (%d uniform + %d event rows); events: %s; %.1f s\n", length(core), length(grid),
        length(core) - length(grid), join(["$(j.species) $(j.direction) $(j.nB)" for j in joins], ", "), time() - t0)

refined, info = H.cold_refine(M, core, events)
groups_r, extra_r = cold_groups(M, refined, crust)
hdr_r = merge(provenance(), extra_r, joins_header(joins), Dict("kind" => "cold_refined", "parameters" => model_header(M),
              "refined" => Dict("q" => H.REFINE_Q, "smallest_distance" => H.REFINE_DMIN, "near" => H.REFINE_DNEAR,
                                "rows_added" => info.rows_added, "uniform_rows_replaced" => info.uniform_rows_replaced),
              "core_grid" => Dict("rows" => length(refined)),
              "reference_counterpart" => "eos/dd2_cold/tables_refined/DD2_N_emu.npz"))
H.write_table(OUT, "DD2_N_emu_cold_refined", groups_r, hdr_r)
@printf("DD2_N_emu_cold_refined: %d core rows (%d added, %d replaced); max residual %.2e; %.1f s total\n", length(refined),
        info.rows_added, info.uniform_rows_replaced, maximum(s.resid for s in refined), time() - t0)
