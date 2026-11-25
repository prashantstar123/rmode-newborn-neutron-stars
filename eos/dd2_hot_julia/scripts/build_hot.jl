# Hot isentropic snapshot tables DD2_N_emu_S1, S2, S3 (recipe of eos/dd2_hot/build_hot.py: core rows on the
# log-uniform grid 0.04 ... 1.25 fm^-3 with 1501 nodes, prescribed cold BPS crust, first-law bridge) and their
# bookkeeping joins DD2_N_emu_S*_dj (make_dummyjoin_hot.py: rows unchanged; the core row nearest the cold muon onset is
# declared a join of species 'none', direction 'dummy'; the onset is this package's own, output/DD2_N_emu_cold.json).
# usage: julia --project=. scripts/build_hot.jl [S1 S2 S3]
include(joinpath(@__DIR__, "common.jl"))
import JSON3

M = H.dd2_nucleonic(muons = true)
crust = H.bps_crust()
coldhdr = JSON3.read(read(joinpath(OUT, "DD2_N_emu_cold.json"), String))
imu = findfirst(==("mu"), coldhdr.join_species)
n_dummy = Float64(coldhdr.join_nb_fm3[imu])

for name in (isempty(ARGS) ? ["S1", "S2", "S3"] : ARGS)
    snap = H.SNAPSHOTS[name]
    t0 = time()
    prob, states, seqinfo = H.hot_sequence(M, snap)
    nb = [s.nB for s in states]
    eps = [s.eps for s in states]
    P = [s.P for s in states]
    br = H.first_law_bridge(crust.nb[end], crust.eps[end], crust.P[end], nb[1], eps[1], P[1]; convex_fallback = true)
    nbr, ebr, pbr = H.bridge_rows(br)
    NB, EPS, PP = [crust.nb; nbr; nb], [crust.eps; ebr; eps], [crust.P; pbr; P]
    column(f) = [f(s) for s in states]
    groups = [("table", ["nb_fm3", "eps_mev", "p_mev"], [NB, EPS, PP]),
              ("core", ["core_nb_fm3", "core_T_mev", "core_mu_n_mev", "core_mu_e_mev", "core_mu_nue_mev", "core_sigma_mev",
                        "core_omega_mev", "core_rho_mev", "core_phi_mev", "core_SigmaR_mev", "Y_e", "Y_mu", "Y_n", "Y_nue",
                        "Y_numu", "Y_p"],
               [nb, column(s -> s.T), column(s -> s.mu_n), column(s -> s.mu_e), column(s -> s.mu_nue), column(s -> s.sigma),
                column(s -> s.omega), column(s -> s.rho), column(s -> s.phi), column(s -> s.SR), column(s -> s.Y_e), column(s -> s.Y_mu),
                column(s -> s.Y_baryon[1]), column(s -> s.Y_nue), column(s -> s.Y_numu), column(s -> s.Y_baryon[2])]),
              ("diag", ["core_s_per_baryon", "core_P_gibbs_mev", "core_mu_numu_mev", "core_mu_mu_mev", "core_resid"],
               [column(s -> s.s_per_b), column(s -> s.P_gibbs), column(s -> s.mu_numu), column(s -> s.mu_mu), column(s -> s.resid)])]
    fl = np_gradient(eps, nb) ./ ((eps .+ P) ./ nb) .- 1
    cs2 = np_gradient(P, eps)
    checks = Dict{String,Any}("max_solver_residual" => maximum(s.resid for s in states),
        "max_gibbs_vs_direct" => maximum(abs(s.P_gibbs / s.P - 1) for s in states),
        "max_first_law_violation_interior" => maximum(abs.(fl[3:end-2])),
        "eps_increasing" => all(diff(eps) .> 0), "P_increasing" => all(diff(P) .> 0),
        "max_cs2" => maximum(cs2), "min_cs2" => minimum(cs2), "causal" => maximum(cs2) <= 1,
        "max_entropy_dev" => maximum(abs(s.s_per_b - snap.s) for s in states),
        "full_table_increasing" => all(diff(NB) .> 0) && all(diff(EPS) .> 0) && all(diff(PP) .> 0))
    for (k, v) in pairs(H.bridge_checks(br))
        checks[String(k)] = v
    end
    bridge = Dict{String,Any}("form" => String(br.kind))
    if br.kind === :exponential
        bridge["C"], bridge["lam_fm3"], bridge["R"] = br.C, br.lam, br.R
    end
    base = merge(provenance(), Dict("kind" => "hot", "parameters" => model_header(M),
        "snapshot" => Dict("sname" => snap.name, "mode" => String(snap.mode), "s" => snap.s, "YLe" => snap.YLe, "YLmu" => snap.YLmu),
        "i_bridge_start" => length(crust.nb), "i_core_start" => length(crust.nb) + length(nbr),
        "crust" => Dict("source" => crust.source, "source_sha256" => crust.source_sha256, "bps_rows" => length(crust.nb),
                        "bridge_rows" => length(nbr), "n_bps_last" => crust.nb[end], "n_core_first" => nb[1], "bridge" => bridge),
        "core_grid" => Dict("n_first" => nb[1], "n_last" => nb[end], "rows" => length(nb), "grid" => "log-uniform",
                            "intervals" => H.HOT_GRID_POINTS, "rows_predictor_failed" => seqinfo.predictor_failed,
                            "rows_needing_substep_fallback" => seqinfo.substep_fallback),
        "checks" => checks, "seconds" => time() - t0))
    tname = "DD2_N_emu_$(name)"
    H.write_table(OUT, tname, groups, merge(base, joins_header(NamedTuple[]),
                  Dict("reference_counterpart" => "eos/dd2_hot/tables/$(tname).npz")))
    i0 = length(crust.nb) + length(nbr)
    ij = nearest_row(NB, i0, n_dummy)
    dj = (species = "none", direction = "dummy", nB = NB[ij+1], P = PP[ij+1], eps = EPS[ij+1])
    H.write_table(OUT, tname * "_dj", groups, merge(base, joins_header([dj]),
                  Dict("note" => "hot snapshot rows unchanged; one bookkeeping join at a table row (no physical event)",
                       "dummy_join_target_nB" => n_dummy, "dummy_join_row" => ij,
                       "reference_counterpart" => "eos/dd2_hot/tables/$(tname)_dj.npz")))
    isat = argmin(abs.(nb .- 0.149065))
    @printf("%s: %d core rows in %.1f s; T(0.04) %.6f  T(nsat) %.6f  T(1.25) %.6f MeV; max residual %.2e; Gibbs %.2e; bridge %s; dummy join row %d (nB %.9f)\n",
            tname, length(nb), time() - t0, states[1].T, states[isat].T, states[end].T, checks["max_solver_residual"],
            checks["max_gibbs_vs_direct"], br.kind, ij, dj.nB)
end
