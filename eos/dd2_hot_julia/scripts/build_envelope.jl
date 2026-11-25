# Hot envelope tables DD2_N_emu_S*_he (recipe of eos/dd2_hot/build_hot_env.py, version 2: hadronic part of HS(DD2)
# below the junction, leptons and photons as in the core, junction row and continuity factors) and their bookkeeping
# joins DD2_N_emu_S*_he_dj (make_dummyjoin_hot.py: rows unchanged, join at the row nearest the cold muon onset).
# The hot core rows are this package's own DD2_N_emu_S*_dj tables (output/).
# usage: julia --project=. scripts/build_envelope.jl /path/to/hsdd2.h5 [S1 S2 S3]
include(joinpath(@__DIR__, "common.jl"))
import JSON3

h5 = ARGS[1]
snaps = length(ARGS) > 1 ? ARGS[2:end] : ["S1", "S2", "S3"]
t0all = time()
tab = H.read_hsdd2(h5)
h5sha = H.file_sha256(h5)
bz2ref = joinpath(dirname(ROOT), "dd2_hot", "results", "hsdd2.h5.bz2.sha256")
bz2sha = split(read(bz2ref, String))[1]
coldhdr = JSON3.read(read(joinpath(OUT, "DD2_N_emu_cold.json"), String))
n_dummy = Float64(coldhdr.join_nb_fm3[findfirst(==("mu"), coldhdr.join_species)])
@printf("HS(DD2): %d x %d x %d (rho, T, ye); energy_shift %.6e; T range %.4f ... %.2f MeV (%.1f s)\n", length(tab.logrho),
        length(tab.logtemp), length(tab.ye), tab.energy_shift, 10^tab.logtemp[1], 10^tab.logtemp[end], time() - t0all)

for name in snaps
    snap = H.SNAPSHOTS[name]
    t0 = time()
    rows, failed, sel = H.envelope_rows(tab, snap)
    corehdr, cols = H.read_table(OUT, "DD2_N_emu_$(name)_dj")
    A = H.assemble_envelope(rows, cols["nb_fm3"], cols["eps_mev"], cols["p_mev"], Int(corehdr.i_core_start))
    ic = A.i_core_start
    ok_below = [r for r in rows if r.nB < A.NJ]
    rcol(f) = [f(r) for r in rows]
    groups = [("table", ["nb_fm3", "eps_mev", "p_mev"], [A.NB, A.EPS, A.PP]),
              ("core", ["core_nb_fm3"], [A.NB[ic+1:end]]),
              ("env", ["env_T_mev", "env_Ye", "env_Ynu", "env_Xh"], [rcol(r -> r.T), rcol(r -> r.Ye), rcol(r -> r.Ynu), rcol(r -> r.Xh)]),
              ("envd", ["envd_nb_fm3", "envd_T_mev", "envd_Yq", "envd_Ye", "envd_Ymu", "envd_Ynu", "envd_P_unscaled_mev",
                        "envd_eps_unscaled_mev", "envd_Xh", "envd_Xa", "envd_resid"],
               [rcol(r -> r.nB), rcol(r -> r.T), rcol(r -> r.Yq), rcol(r -> r.Ye), rcol(r -> r.Ymu), rcol(r -> r.Ynu),
                rcol(r -> r.P), rcol(r -> r.eps), rcol(r -> r.Xh), rcol(r -> r.Xa), rcol(r -> r.resid)])]
    cs2 = np_gradient(A.PP, A.EPS)
    fl = np_gradient(A.EPS, A.NB) ./ ((A.EPS .+ A.PP) ./ A.NB) .- 1
    heavy = [r.nB for r in ok_below if r.Xh > 1e-3]
    checks = Dict{String,Any}("envelope_nodes" => A.nenv, "failed_nodes" => length(failed),
        "max_root_resid" => maximum(r.resid for r in rows), "junction_nB" => A.NJ, "junction_P_factor" => A.fP,
        "junction_eps_shift_MeV_per_baryon" => A.dE,
        "increasing" => all(diff(A.NB) .> 0) && all(diff(A.EPS) .> 0) && all(diff(A.PP) .> 0),
        "min_cs2" => minimum(cs2), "max_cs2" => maximum(cs2), "causal" => maximum(cs2) <= 1,
        "max_first_law_violation_envelope" => maximum(abs.(fl[3:A.nenv-2])),
        "T_range_envelope_MeV" => [minimum(r.T for r in ok_below), maximum(r.T for r in ok_below)],
        "Ye_range_envelope" => [minimum(r.Ye for r in ok_below), maximum(r.Ye for r in ok_below)],
        "heavy_nuclei_up_to_nB" => isempty(heavy) ? 0.0 : maximum(heavy))
    junction = (species = "none", direction = "dummy", nB = A.NJ, P = cols["p_mev"][A.ij], eps = cols["eps_mev"][A.ij])
    base = merge(provenance(), Dict("kind" => "hot_envelope",
        "snapshot" => Dict("sname" => snap.name, "mode" => String(snap.mode), "s" => snap.s, "YLe" => snap.YLe, "YLmu" => snap.YLmu),
        "envelope" => Dict("source" => "HS(DD2) stellarcollapse.org HDF5 " * H.HSDD2_FILE, "h5_bz2_sha256_verified" => bz2sha,
                           "h5_sha256" => h5sha, "junction_nB" => A.NJ, "rows" => A.nenv,
                           "junction_core_row" => A.ij - 1, "junction_interpolation_nodes_nB" => [rows[i].nB for i in A.kk],
                           "node_range_fm3" => [1e-11, 0.30], "nodes_tried" => length(sel),
                           "failed_nodes" => [Dict("nB" => f.nB, "i_rho" => f.ir - 1, "best_residual" => finite_or_nothing(f.best_residual))
                                              for f in failed]),
        "core_source" => "output/DD2_N_emu_$(name)_dj (this package)",
        "i_bridge_start" => A.i_bridge_start, "i_core_start" => ic, "checks" => checks, "seconds" => time() - t0))
    tname = "DD2_N_emu_$(name)_he"
    H.write_table(OUT, tname, groups, merge(base, joins_header([junction]),
                  Dict("reference_counterpart" => "eos/dd2_hot/tables/$(tname).npz")))
    ij = nearest_row(A.NB, ic, n_dummy)
    dj = (species = "none", direction = "dummy", nB = A.NB[ij+1], P = A.PP[ij+1], eps = A.EPS[ij+1])
    H.write_table(OUT, tname * "_dj", groups, merge(base, joins_header([dj]),
                  Dict("note" => "envelope rows unchanged; one bookkeeping join at a table row (no physical event)",
                       "dummy_join_target_nB" => n_dummy, "dummy_join_row" => ij,
                       "reference_counterpart" => "eos/dd2_hot/tables/$(tname)_dj.npz")))
    @printf("%s: %d envelope nodes (%d failed of %d), junction nB %.9f (P factor %.10f, eps shift %.6e MeV), max root residual %.2e, %d rows; dj row %d (nB %.6f); %.1f s\n",
            tname, A.nenv, length(failed), length(sel), A.NJ, A.fP, A.dE, checks["max_root_resid"], length(A.NB), ij, dj.nB, time() - t0)
end
