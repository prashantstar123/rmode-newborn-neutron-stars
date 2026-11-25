# Self-tests of the numerical building blocks (independent of the Python reference). Writes output/selftest.json.
#  1. Gauss-Legendre rules: weight sum and exactness for x^k, k <= 2n - 1.
#  2. Finite-T Fermi integrals (rapidity quadrature) against a brute-force reference: composite 16-point Gauss-Legendre
#     in the momentum k on 0.25 T wide energy pieces from max(m, nu - 60 T) to nu + 120 T (plus the degenerate interior
#     in 64 pieces), over degenerate, non-degenerate, near-threshold, relativistic and very cold cases.
#  3. Thermodynamic identity T s = e + p - nu n of every gas (exact for the integrals).
#  4. T = 0 Fermi sea (rapidity quadrature) against the closed forms where they have no cancellation (k/m >= 0.3).
#  5. Massive gas at tiny mass against the massless closed forms.
#  6. Not-a-knot spline: exact for cubic polynomials on a non-uniform grid; bicubic exact for bicubic polynomials.
# usage: julia --project=. scripts/selftest.jl
include(joinpath(@__DIR__, "common.jl"))
import JSON3

results = Dict{String,Any}()

# 1 ------------------------------------------------------------------------------------------------------------------
gl = Dict{String,Any}()
for (name, rule) in (("GL20", H.GL_WINDOW), ("GL24", H.GL_SMOOTH))
    x, w = rule
    n = length(x)
    err = maximum(abs(sum(w .* x .^ k) - (iseven(k) ? 2 / (k + 1) : 0.0)) for k in 0:2n-1)
    gl[name] = Dict("weight_sum_minus_2" => sum(w) - 2, "max_moment_error_k_le_2n_minus_1" => err)
end
results["gauss_legendre"] = gl

# 2, 3 -----------------------------------------------------------------------------------------------------------------
function brute_force(m, nu, T, g)
    tot = zeros(5)
    for sgn in (1.0, -1.0)
        mu = sgn * nu
        kof(E) = sqrt(max(E * E - m * m, 0.0))
        Ea = max(m, mu - 60T)
        pieces = Tuple{Float64,Float64}[]
        if Ea > m
            K = kof(Ea)
            for j in 1:64
                push!(pieces, (K * (j - 1) / 64, K * j / 64))
            end
        end
        Eb = max(m, mu + 120T)
        np = max(1, ceil(Int, (Eb - Ea) / (0.25T)))
        for j in 1:np
            push!(pieces, (kof(Ea + (Eb - Ea) * (j - 1) / np), kof(Ea + (Eb - Ea) * j / np)))
        end
        # resolve the scale k ~ m near k = 0 (branch points of E(k) at k = +- i m): geometric pieces m 2^j
        if !isempty(pieces) && pieces[1][1] == 0.0
            a, b = popfirst!(pieces)
            br = [0.0; [m * 2.0^j for j in -8:30 if m * 2.0^j < b]; b]
            for j in length(br)-1:-1:1
                pushfirst!(pieces, (br[j], br[j+1]))
            end
        end
        x, w = H.gauss_legendre(16)
        for (a, b) in pieces
            b > a || continue
            h, c = (b - a) / 2, (b + a) / 2
            for i in eachindex(x)
                k = c + h * x[i]
                E = sqrt(k * k + m * m)
                xx = (E - mu) / T
                f = H.fermi_function(xx)
                S = H.fermi_level_entropy(xx)
                wk = h * w[i] * g / (2pi^2)
                tot[1] += sgn * wk * k^2 * f
                tot[2] += wk * k^2 * (m / E) * f
                tot[3] += wk * k^2 * E * f
                tot[4] += wk * k^4 / (3E) * f
                tot[5] += wk * k^2 * S
            end
        end
    end
    return tot
end

cases = [("nucleon degenerate T=3", 750.0, 790.0, 3.0, 2), ("nucleon T=30", 700.0, 760.0, 30.0, 2),
         ("nucleon non-degenerate", 900.0, 850.0, 5.0, 2), ("nucleon near threshold", 800.0, 801.0, 2.0, 2),
         ("electron hot", H.M_ELECTRON, 140.0, 3.35, 2), ("electron T=35", H.M_ELECTRON, 200.0, 35.0, 2),
         ("electron cold envelope", H.M_ELECTRON, 1.2, 0.0106, 2), ("electron nearly non-relativistic", H.M_ELECTRON, 0.52, 0.01, 2),
         ("muon thermal", H.M_MUON, 22.0, 3.35, 2), ("muon degenerate", H.M_MUON, 160.0, 20.0, 2),
         ("muon near threshold", H.M_MUON, 106.0, 1.0, 2), ("electron mu=0", H.M_ELECTRON, 0.0, 10.0, 2)]
quad = Dict{String,Any}()
maxrel = 0.0
maxid = 0.0
for (name, m, nu, T, g) in cases
    F = H.fermi_gas(m, nu, T, g)
    B = brute_force(m, nu, T, g)
    ours = [F.n, F.ns, F.e, F.p, F.s]
    rel = [abs(ours[i] - B[i]) / max(abs(B[i]), 1e-300) for i in 1:5]
    # T s = e + p - nu n holds exactly for the integrals (particles and antiparticles summed)
    ident = abs(T * F.s - (F.e + F.p - nu * F.n)) / max(abs(F.e + F.p), abs(nu * F.n))
    quad[name] = Dict("m" => m, "nu" => nu, "T" => T, "rel_diff_n_ns_e_p_s" => (nu == 0 ? rel[2:5] : rel),
                      "abs_n_ours_bruteforce" => [F.n, B[1]], "identity_Ts_e_p_nun" => ident)
    global maxrel = max(maxrel, maximum(rel[2:5]), nu == 0 ? 0.0 : rel[1])   # n = 0 by symmetry when nu = 0
    global maxid = max(maxid, ident)
end
results["fermi_integrals_vs_brute_force"] = quad
results["fermi_integrals_max_rel_diff"] = maxrel
results["thermodynamic_identity_max_rel"] = maxid

# 4 ------------------------------------------------------------------------------------------------------------------
closed_ns(k, m) = m / (2pi^2) * (k * hypot(k, m) - m^2 * asinh(k / m))
closed_e(k, m) = (k * hypot(k, m) * (2k^2 + m^2) - m^4 * asinh(k / m)) / (8pi^2)
closed_p(k, m) = (k * hypot(k, m) * (2k^2 - 3m^2) + 3m^4 * asinh(k / m)) / (24pi^2)
t0rel = 0.0
for (m, k) in ((939.0, 300.0), (600.0, 450.0), (H.M_ELECTRON, 100.0), (H.M_MUON, 60.0), (H.M_MUON, 300.0), (500.0, 150.0))
    S = H.fermi_sea_T0(m, k, 2)
    global t0rel = max(t0rel, abs(S.ns / closed_ns(k, m) - 1), abs(S.e / closed_e(k, m) - 1), abs(S.p / closed_p(k, m) - 1))
end
results["T0_sea_vs_closed_forms_max_rel"] = t0rel

# 5 ------------------------------------------------------------------------------------------------------------------
mm = 1e-4
A = H.fermi_gas(mm, 100.0, 10.0, 1)
B = H.massless_fermi_gas(100.0, 10.0, 1)
results["tiny_mass_vs_massless_rel"] = Dict("n" => A.n / B.n - 1, "e" => A.e / B.e - 1, "p" => A.p / B.p - 1, "s" => A.s / B.s - 1,
                                            "expected_order_m2_over_nu2" => mm^2 / 100.0^2)

# 6 ------------------------------------------------------------------------------------------------------------------
xg = [0.0, 0.3, 0.45, 1.0, 1.7, 2.0, 2.9, 3.1, 4.0]
cubic(x) = 1.5 - 2x + 0.7x^2 - 0.13x^3
g1 = H.NotAKnotGrid(xg)
yv = cubic.(xg)
Mv = H.second_derivatives(g1, yv)
splerr = maximum(abs(H.spline_value(g1, yv, Mv, x) - cubic(x)) for x in range(0, 4, length = 401))
yg = [0.0, 0.5, 0.9, 1.6, 2.0, 2.2, 3.0]
bic(x, y) = cubic(x) * (0.3 + y - 0.2y^2 + 0.05y^3)
g2 = H.NotAKnotGrid(yg)
Z = [bic(x, y) for x in xg, y in yg]
bs = H.BicubicSpline(g1, g2, Z)
biclerr = maximum(abs(bs(x, y) - bic(x, y)) for x in range(0, 4, length = 41), y in range(0, 3, length = 31))
results["notaknot_cubic_exactness_max_abs"] = splerr
results["bicubic_exactness_max_abs"] = biclerr

open(joinpath(OUT, "selftest.json"), "w") do io
    JSON3.pretty(io, results)
    println(io)
end
@printf("selftest: GL ok; Fermi integrals max rel diff %.2e; identity %.2e; T=0 sea %.2e; spline %.2e, bicubic %.2e\n",
        maxrel, maxid, t0rel, splerr, biclerr)

# timing of the hot solver at one density (first state of S1) --------------------------------------------------------
M = H.dd2_nucleonic(muons = true)
t1 = time()
prob, st = H.hot_first_state(M, H.SNAPSHOTS["S1"], 0.04)
@printf("S1 first state: T %.10f MeV, Y_e %.10f, mu_n %.10f MeV, residual %.2e (%.1f s incl. compilation)\n",
        st.T, st.Y_e, st.mu_n, st.resid, time() - t1)
t1 = time()
st2, ok = H.hot_solve(prob, 0.05, st.y)
@printf("S1 at 0.05: T %.10f residual %.2e ok %s (%.3f s)\n", st2.T, st2.resid, ok, time() - t1)
