# Prescribed common crust and first-law bridge (the recipe of build_tables.py and build_hot.py).
#
# Crust: the BPS rows of the present RMF-NL table (n_B <= 0.005728 fm^-3), read from the input file below.
# Bridge between the last BPS row (n0, e0, P0) and the first core row (n1, e1, P1): an energy density eps(n_B) with
# eps(n_i) = e_i and d eps/d n_B = (e_i + P_i)/n_i at both ends, P = n_B d eps/d n_B - eps, sampled at N_BRIDGE_ROWS
# interior points of an even grid. Cold tables: the cubic Hermite polynomial. Hot tables: the cubic if it is convex and
# causal (P increasing, 0 < c_s^2 <= 1 on a 10001-point check grid), otherwise the convex exponential
# eps = e0 + mu0 x + C (exp(lam x) - 1 - lam x), x = n_B - n0, with C, lam fixed by eps(n1) = e1, eps'(n1) = mu1.

const CRUST_INPUT = normpath(joinpath(@__DIR__, "..", "..", "paper_tables", "rmfnl_theta8fid_fg2r_corrected_crust.npz"))

file_sha256(path) = bytes2hex(open(sha256, path))

"""BPS rows (n_B [fm^-3], eps, P [MeV fm^-3]) of the prescribed crust with n_B <= min(table's BPS end, nmax)."""
function bps_crust(path::AbstractString = CRUST_INPUT; nmax::Float64 = N_BPS_MAX)
    z = read_npz(path)
    nlast = min(z["bridge_bps_last_nb_fm3"][], nmax)
    nb = z["nb_table_fm3"]
    keep = nb .<= nlast * (1 + 1e-12)
    n, e, p = nb[keep], z["eps_table_mev"][keep], z["p_table_mev"][keep]
    (abs(n[end] - nlast) < 1e-15 && all(diff(p) .> 0)) || error("unexpected crust rows")
    return (nb = n, eps = e, P = p, source = path, source_sha256 = file_sha256(path))
end

"""Node i (0-based) of numpy.linspace(a, b, num): i (b - a)/(num - 1) + a, the last node exactly b."""
linspace_node(a::Float64, b::Float64, num::Int, i::Int) = i == num - 1 ? b : i * ((b - a) / (num - 1)) + a

struct FirstLawBridge
    kind::Symbol                 # :hermite or :exponential
    n0::Float64; e0::Float64; mu0::Float64
    n1::Float64; e1::Float64; mu1::Float64
    C::Float64; lam::Float64; R::Float64  # exponential form only
end

"""eps(n), d eps/dn, d^2 eps/dn^2 of the bridge."""
function bridge_eval(b::FirstLawBridge, n::Float64)
    if b.kind === :hermite
        h = b.n1 - b.n0
        t = (n - b.n0) / h
        h00, h10, h01, h11 = (1 + 2t) * (1 - t)^2, t * (1 - t)^2, t^2 * (3 - 2t), t^2 * (t - 1)
        d00, d10, d01, d11 = 6t * (t - 1), (1 - t) * (1 - 3t), 6t * (1 - t), t * (3t - 2)
        s00, s10, s01, s11 = 12t - 6, 6t - 4, 6 - 12t, 6t - 2
        e = h00 * b.e0 + h * h10 * b.mu0 + h01 * b.e1 + h * h11 * b.mu1
        de = (d00 * b.e0 + d01 * b.e1) / h + d10 * b.mu0 + d11 * b.mu1
        d2e = (s00 * b.e0 + s01 * b.e1) / h^2 + (s10 * b.mu0 + s11 * b.mu1) / h
        return e, de, d2e
    else
        x = n - b.n0
        e = b.e0 + b.mu0 * x + b.C * (expm1(b.lam * x) - b.lam * x)
        de = b.mu0 + b.C * b.lam * expm1(b.lam * x)
        d2e = b.C * b.lam^2 * exp(b.lam * x)
        return e, de, d2e
    end
end

"""Convexity / causality test of a bridge on the 10001-node check grid."""
function bridge_checks(b::FirstLawBridge)
    na = [linspace_node(b.n0, b.n1, 10001, i) for i in 0:10000]
    v = [bridge_eval(b, n) for n in na]
    e = first.(v)
    P = [n * d[2] - d[1] for (n, d) in zip(na, v)]
    c2 = [n * d[3] / d[2] for (n, d) in zip(na, v)]
    return (bridge_eps_increasing = all(diff(e) .> 0), bridge_P_increasing = all(diff(P) .> 0),
            bridge_min_cs2 = minimum(c2), bridge_max_cs2 = maximum(c2),
            bridge_causal = minimum(c2) > 0 && maximum(c2) <= 1)
end

"""
    first_law_bridge(n0, e0, P0, n1, e1, P1; convex_fallback)

Cubic Hermite bridge; with `convex_fallback` (hot tables) replaced by the convex exponential when the cubic is not
convex and causal."""
function first_law_bridge(n0, e0, P0, n1, e1, P1; convex_fallback::Bool)
    mu0, mu1 = (e0 + P0) / n0, (e1 + P1) / n1
    cubic = FirstLawBridge(:hermite, n0, e0, mu0, n1, e1, mu1, NaN, NaN, NaN)
    convex_fallback || return cubic
    ck = bridge_checks(cubic)
    (ck.bridge_P_increasing && ck.bridge_min_cs2 > 0 && ck.bridge_max_cs2 <= 1) && return cubic
    D = n1 - n0
    R = (e1 - e0 - mu0 * D) / ((mu1 - mu0) * D)
    0 < R < 1 || error("no convex first-law bridge (R = $R)")
    g(u) = (expm1(u) - u) / (u * expm1(u)) - R
    u = abs(R - 0.5) < 1e-12 ? 0.0 : R < 0.5 ? brent_root(g, 1e-9, 200.0) : brent_root(g, -200.0, -1e-9)
    lam = u / D
    C = (mu1 - mu0) / (lam * expm1(u))
    b = FirstLawBridge(:exponential, n0, e0, mu0, n1, e1, mu1, C, lam, R)
    e_end, de_end, _ = bridge_eval(b, n1)
    (abs(e_end / e1 - 1) < 1e-12 && abs(de_end / mu1 - 1) < 1e-12) || error("bridge end conditions violated")
    return b
end

"""Interior bridge rows: n_B on the (N_BRIDGE_ROWS + 2)-node even grid without its end nodes, eps, P."""
function bridge_rows(b::FirstLawBridge)
    num = N_BRIDGE_ROWS + 2
    nbr = [linspace_node(b.n0, b.n1, num, i) for i in 1:num-2]
    v = [bridge_eval(b, n) for n in nbr]
    ebr = first.(v)
    pbr = [n * d[2] - d[1] for (n, d) in zip(nbr, v)]
    return nbr, ebr, pbr
end
