# Hot envelope below the junction (recipe of build_hot_env.py, version 2).
#
# Only the hadronic part (nucleons + nuclei) is taken from HS(DD2). At every table node n_B (1e-11 <= n_B < 0.30 fm^-3)
# the table quantities are bicubic not-a-knot splines in (Y_q, log10 T) of that node, and
#   P_h = P_table - P_e+-(T, Y_q n_B) - P_gamma,  e_h = n_B (m_u + m_e Y_q + e_int,table) - e_e+- - e_gamma,
#   s_h = s_table - (s_e+- + s_gamma)/n_B,          mu_n - mu_p = mu_e,table - munu_table,
# where the table's own e+- have net density Y_q n_B. Leptons are then added as in the core model: e+- and mu+- with
# charge neutrality Y_q = Y_e + Y_mu; trapped snapshots also nu_e (Y_Le fixed, mu_nue = mu_e - (mu_n - mu_p)) and nu_mu
# (Y_Lmu = 0, mu_mu = mu_n - mu_p + mu_numu); free snapshots mu_e = mu_n - mu_p, mu_mu = mu_e; photons. The isentrope
# fixes the total entropy per baryon. Unknowns here: (Y_q, log10 T, mu_e,table-electrons, mu_e, mu_numu) [trapped] or
# (Y_q, log10 T, mu_e,table-electrons) [free]; a node counts only if its root lies inside the table's (Y_e, T) box.
# Junction: the hot core row nearest 0.20 (0.22, ... 0.28) fm^-3 whose four nearest envelope nodes are free of nuclei
# (Xh, Xa < 1e-4); there the envelope is the cubic through those four nodes (ln P and e/n_B against ln n_B), the envelope
# pressure is multiplied by a constant factor and its energy per baryon shifted by a constant to meet the core row.

struct EnvelopeRow
    nB::Float64
    T::Float64
    Yq::Float64
    Ye::Float64
    Ymu::Float64
    Ynu::Float64
    P::Float64
    eps::Float64
    resid::Float64
    Xh::Float64
    Xa::Float64
    x::Vector{Float64}
end

struct EnvelopeNode
    ir::Int
    nB::Float64
    spl::NamedTuple
end

function envelope_node(t::HSTable, ir::Int, nB::Float64, gy::NotAKnotGrid, gt::NotAKnotGrid)
    mk(A) = BicubicSpline(gy, gt, permutedims(A[ir, :, :]))        # Z[i_ye, i_T]
    spl = (logpress = mk(t.logpress), logenergy = mk(t.logenergy), entropy = mk(t.entropy), munu = mk(t.munu),
           mu_e = mk(t.mu_e))
    return EnvelopeNode(ir, nB, spl)
end

"""Hadronic part of HS(DD2) and the added leptons at node `node` for unknowns v; returns residuals and quantities."""
function envelope_eval(t::HSTable, node::EnvelopeNode, snap::Snapshot, v)
    trapped = snap.mode === :trapped
    Yq, l, mu_et = v[1], v[2], v[3]
    nb = node.nB
    n = nb * HBARC3
    T = 10^l
    sp = node.spl
    P_tab = 10^sp.logpress(Yq, l) / MEVFM3_IN_DYNCM2
    e_tab = nb * (ATOMIC_MASS_MEV + M_ELECTRON * Yq + (10^sp.logenergy(Yq, l) - t.energy_shift) * ATOMIC_MASS_G / MEV_IN_ERG)
    s_tab = sp.entropy(Yq, l)
    dmu = sp.mu_e(Yq, l) - sp.munu(Yq, l)                           # mu_n - mu_p
    Et = fermi_gas(M_ELECTRON, mu_et, T, 2)                        # the table's own e+-, net density Yq n_B
    gam = photon_gas(T)
    P_h = P_tab - (Et.p + gam.p) / HBARC3
    e_h = e_tab - (Et.e + gam.e) / HBARC3
    s_h = s_tab - (Et.s + gam.s) / n
    if trapped
        mu_e, mu_numu = v[4], v[5]
        mu_nue = mu_e - dmu
        mu_mu = dmu + mu_numu
    else
        mu_e = dmu
        mu_numu = mu_nue = zero(dmu)
        mu_mu = mu_e
    end
    E = fermi_gas(M_ELECTRON, mu_e, T, 2)
    Mu = fermi_gas(M_MUON, mu_mu, T, 2)
    z = zero(E.n)
    Ve = trapped ? massless_fermi_gas(mu_nue, T, 1) : _zero_gas(z)
    Vm = trapped ? massless_fermi_gas(mu_numu, T, 1) : _zero_gas(z)
    r = [(Et.n - Yq * n) / n, (Yq * n - E.n - Mu.n) / n, s_h + (E.s + Mu.s + Ve.s + Vm.s + gam.s) / n - snap.s]
    if trapped
        push!(r, (E.n + Ve.n) / n - snap.YLe)
        push!(r, (Mu.n + Vm.n) / n - snap.YLmu)
    end
    P = P_h + (E.p + Mu.p + Ve.p + Vm.p + gam.p) / HBARC3
    eps = e_h + (E.e + Mu.e + Ve.e + Vm.e + gam.e) / HBARC3
    return r, (T = T, Ye = E.n / n, Ymu = Mu.n / n, Ynu = Ve.n / n, P = P, eps = eps)
end

"""Starting values at (Y_q, log10 T): electrons of both kinds at the density Y_q n_B, mu_numu = 0."""
function envelope_start(node::EnvelopeNode, snap::Snapshot, Yq::Float64, l::Float64)
    T = 10.0^l
    mu = chemical_potential_for_density(M_ELECTRON, Yq * node.nB * HBARC3, T, 2)
    return snap.mode === :trapped ? [Yq, l, mu, mu, 0.0] : [Yq, l, mu]
end

inside_box(t::HSTable, x) = t.ye[1] <= x[1] <= t.ye[end] && t.logtemp[1] <= x[2] <= t.logtemp[end]

"""Root at one node: continuation from the previous node's root first, then a grid of starting points; the best
in-box root with max-norm residual <= 1e-10 is kept (nothing if there is none)."""
function envelope_solve(t::HSTable, node::EnvelopeNode, snap::Snapshot, previous)
    F(v) = envelope_eval(t, node, snap, v)[1]
    starts = Vector{Vector{Float64}}()
    previous === nothing || push!(starts, previous)
    for Yq in (0.3, 0.4, 0.2, 0.1, 0.05), l in (-1.0, 0.0, -1.5, 0.5, 1.0)
        push!(starts, envelope_start(node, snap, Yq, l))
    end
    best = nothing
    tried = 0
    for x0 in starts
        tried += 1
        x, res, ok = try
            solve_system(F, x0; tol = 1e-13, maxiter = 200)
        catch
            (x0, Inf, false)
        end
        inside_box(t, x) || continue
        if best === nothing || res < best[2]
            best = (x, res)
        end
        res < 1e-13 && break
    end
    (best === nothing || best[2] > 1e-10) && return nothing, (tried = tried, best = best === nothing ? Inf : best[2])
    x, res = best
    _, q = envelope_eval(t, node, snap, x)
    iy = argmin(abs.(t.ye .- x[1]))
    it = argmin(abs.(t.logtemp .- x[2]))
    row = EnvelopeRow(node.nB, q.T, x[1], q.Ye, q.Ymu, q.Ynu, q.P, q.eps, res, t.Xh[node.ir, it, iy],
                      t.Xa[node.ir, it, iy], x)
    return row, (tried = tried, best = res)
end

"""Envelope rows on every HS(DD2) node with 1e-11 <= n_B < nmax fm^-3 (ascending); failed nodes are recorded."""
function envelope_rows(t::HSTable, snap::Snapshot; nmin = 1e-11, nmax = 0.30)
    nb_nodes = hs_nb_nodes(t)
    gy, gt = NotAKnotGrid(t.ye), NotAKnotGrid(t.logtemp)
    sel = [ir for ir in eachindex(nb_nodes) if nmin <= nb_nodes[ir] < nmax]
    sort!(sel, by = ir -> nb_nodes[ir])
    rows = EnvelopeRow[]
    failed = NamedTuple[]
    previous = nothing
    for ir in sel
        node = envelope_node(t, ir, nb_nodes[ir], gy, gt)
        row, info = envelope_solve(t, node, snap, previous)
        if row === nothing
            push!(failed, (ir = ir, nB = nb_nodes[ir], best_residual = info.best))
            continue
        end
        push!(rows, row)
        previous = row.x
    end
    return rows, failed, sel
end

"""Value at x of the cubic through four points (Lagrange form)."""
function cubic_through(xs, ys, x)
    s = 0.0
    for i in 1:4
        L = 1.0
        for j in 1:4
            j == i && continue
            L *= (x - xs[j]) / (xs[i] - xs[j])
        end
        s += ys[i] * L
    end
    return s
end

"""
    assemble_envelope(rows, core_nb, core_eps, core_P, i_core_start)

Junction and continuity factors (build_hot_env.py recipe) and the joined table: envelope rows below the junction,
then the hot core rows from the junction row on. `i_core_start` is the 0-based index of the first core row."""
function assemble_envelope(rows::Vector{EnvelopeRow}, core_nb, core_eps, core_P, i_core_start::Int)
    env_nb = [r.nB for r in rows]
    env_P = [r.P for r in rows]
    env_e = [r.eps for r in rows]
    i0 = i_core_start + 1
    ij, NJ, kk = 0, NaN, Int[]
    found = false
    for target in (0.20, 0.22, 0.24, 0.26, 0.28)
        ij = i0 - 1 + argmin(abs.(core_nb[i0:end] .- target))
        NJ = core_nb[ij]
        kk = sort(sortperm(abs.(log.(env_nb ./ NJ)))[1:4])
        if all(rows[i].Xh < 1e-4 && rows[i].Xa < 1e-4 for i in kk)
            found = true
            break
        end
    end
    found || error("no nucleus-free junction below 0.28 fm^-3")
    lx = log.(env_nb[kk])
    Pj = exp(cubic_through(lx, log.(env_P[kk]), log(NJ)))
    ej = NJ * cubic_through(lx, env_e[kk] ./ env_nb[kk], log(NJ))
    fP = core_P[ij] / Pj
    dE = core_eps[ij] / NJ - ej / NJ
    below = env_nb .< NJ
    NB = [env_nb[below]; core_nb[ij:end]]
    EPS = [env_e[below] .+ env_nb[below] .* dE; core_eps[ij:end]]
    PP = [env_P[below] .* fP; core_P[ij:end]]
    return (NB = NB, EPS = EPS, PP = PP, ij = ij, NJ = NJ, kk = kk, fP = fP, dE = dE, nenv = count(below),
            i_bridge_start = count(NB .< N_BPS_MAX), i_core_start = count(NB .< N_CORE_FIRST))
end
