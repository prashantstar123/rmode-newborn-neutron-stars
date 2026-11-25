# Gauss-Legendre rules, computed once in 256-bit arithmetic (Newton iteration on the Legendre three-term recurrence)
# and rounded to Float64, so nodes and weights are correctly rounded.

"""
    gauss_legendre(n) -> (x, w)

Nodes and weights of the n-point Gauss-Legendre rule on [-1, 1], ascending nodes."""
function gauss_legendre(n::Int)
    n >= 2 || throw(ArgumentError("n >= 2 required"))
    setprecision(BigFloat, 256) do
        x = zeros(BigFloat, n)
        w = zeros(BigFloat, n)
        legendre(z) = begin                        # (P_n(z), P_n'(z))
            p0, p1 = one(z), z
            for j in 2:n
                p0, p1 = p1, ((2j - 1) * z * p1 - (j - 1) * p0) / j
            end
            (p1, n * (z * p1 - p0) / (z^2 - 1))
        end
        for i in 1:n
            z = cos(big(pi) * (i - big(1) / 4) / (n + big(1) / 2))
            for _ in 1:200
                p, dp = legendre(z)
                dz = p / dp
                z -= dz
                abs(dz) < big(10)^-75 && break
            end
            _, dp = legendre(z)
            x[i] = z
            w[i] = 2 / ((1 - z^2) * dp^2)
        end
        perm = sortperm(x)
        return Float64.(x[perm]), Float64.(w[perm])
    end
end

const GL_WINDOW = gauss_legendre(20)     # Fermi-surface and tail segments
const GL_SMOOTH = gauss_legendre(24)     # degenerate interior (entire integrand in the rapidity variable)

"""Integrate the five Fermi-gas integrands over [ua, ub] in the rapidity u with rule (x, w); adds to acc."""
@inline function _gl_accumulate(acc, kernel, ua, ub, rule)
    xs, ws = rule
    h = (ub - ua) / 2
    c = (ub + ua) / 2
    a1, a2, a3, a4, a5 = acc
    @inbounds for i in eachindex(xs)
        f1, f2, f3, f4, f5 = kernel(c + h * xs[i])
        wi = h * ws[i]
        a1 += wi * f1
        a2 += wi * f2
        a3 += wi * f3
        a4 += wi * f4
        a5 += wi * f5
    end
    return (a1, a2, a3, a4, a5)
end
