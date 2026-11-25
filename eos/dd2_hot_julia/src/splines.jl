# Interpolating cubic splines with not-a-knot end conditions and their tensor products.
#
# For s = 0, FITPACK's regrid (scipy RectBivariateSpline, kx = ky = 3) builds the tensor-product cubic spline whose
# interior knots are all data abscissae except the second and the second-to-last in each direction, i.e. the not-a-knot
# interpolant; that interpolant is unique, so it is computed here independently from second derivatives. Like FITPACK's
# evaluator (fpbisp), arguments outside the data box are clamped to its edge.

"""Grid of a not-a-knot cubic spline with the factorised (Thomas) system for the interior second derivatives."""
struct NotAKnotGrid
    x::Vector{Float64}
    h::Vector{Float64}
    sub::Vector{Float64}       # reduced system for M_2 ... M_{n-1}: sub-diagonal
    cprime::Vector{Float64}    # modified super-diagonal of the forward elimination
    den::Vector{Float64}       # pivots of the forward elimination
end

function NotAKnotGrid(x::AbstractVector{<:Real})
    x = Vector{Float64}(x)
    n = length(x)
    n >= 4 || throw(ArgumentError("not-a-knot spline needs >= 4 points"))
    all(diff(x) .> 0) || throw(ArgumentError("abscissae must increase"))
    h = diff(x)
    m = n - 2
    sub, dia, sup = zeros(m), zeros(m), zeros(m)
    for k in 1:m                       # row k <-> node i = k + 1
        i = k + 1
        sub[k] = h[i-1]
        dia[k] = 2 * (h[i-1] + h[i])
        sup[k] = h[i]
    end
    # eliminate M_1 = M_2 (1 + h1/h2) - (h1/h2) M_3 and M_n = M_{n-1} (1 + h_{n-1}/h_{n-2}) - (h_{n-1}/h_{n-2}) M_{n-2}
    dia[1] = (h[1] + h[2]) * (h[1] + 2h[2]) / h[2]
    sup[1] = (h[2]^2 - h[1]^2) / h[2]
    sub[1] = 0.0
    a, b = h[n-2], h[n-1]
    dia[m] = (a + b) * (2a + b) / a
    sub[m] = (a^2 - b^2) / a
    sup[m] = 0.0
    cprime, den = zeros(m), zeros(m)
    den[1] = dia[1]
    cprime[1] = sup[1] / den[1]
    for k in 2:m
        den[k] = dia[k] - sub[k] * cprime[k-1]
        cprime[k] = sup[k] / den[k]
    end
    return NotAKnotGrid(x, h, sub, cprime, den)
end

"""Second derivatives M_1 ... M_n of the not-a-knot interpolant of values y on grid g (generic element type)."""
function second_derivatives(g::NotAKnotGrid, y::AbstractVector)
    n = length(g.x)
    m = n - 2
    h = g.h
    T = eltype(y)
    d = Vector{T}(undef, m)
    for k in 1:m
        i = k + 1
        d[k] = 6 * ((y[i+1] - y[i]) / h[i] - (y[i] - y[i-1]) / h[i-1])
    end
    d[1] = d[1] / g.den[1]
    for k in 2:m
        d[k] = (d[k] - g.sub[k] * d[k-1]) / g.den[k]
    end
    for k in m-1:-1:1
        d[k] = d[k] - g.cprime[k] * d[k+1]
    end
    M = Vector{T}(undef, n)
    M[2:n-1] .= d
    M[1] = M[2] * (1 + h[1] / h[2]) - (h[1] / h[2]) * M[3]
    M[n] = M[n-1] * (1 + h[n-1] / h[n-2]) - (h[n-1] / h[n-2]) * M[n-2]
    return M
end

"""Value of the spline (values y, second derivatives M on grid g) at xq, clamped to the grid range."""
function spline_value(g::NotAKnotGrid, y::AbstractVector, M::AbstractVector, xq)
    x = g.x
    n = length(x)
    xc = clamp(xq, x[1], x[n])
    i = clamp(searchsortedlast(x, _val(xc)), 1, n - 1)
    h = g.h[i]
    A = x[i+1] - xc
    B = xc - x[i]
    return (M[i] * A^3 + M[i+1] * B^3) / (6h) + (y[i] - M[i] * h^2 / 6) * (A / h) + (y[i+1] - M[i+1] * h^2 / 6) * (B / h)
end

"""Tensor-product not-a-knot bicubic interpolant of Z[ix, iy] on grids (gx, gy)."""
struct BicubicSpline
    gx::NotAKnotGrid
    gy::NotAKnotGrid
    Z::Matrix{Float64}
    My::Matrix{Float64}         # second derivatives along y of every x row
end

function BicubicSpline(gx::NotAKnotGrid, gy::NotAKnotGrid, Z::AbstractMatrix{<:Real})
    size(Z) == (length(gx.x), length(gy.x)) || throw(DimensionMismatch("grid and data sizes differ"))
    Zm = Matrix{Float64}(Z)
    My = similar(Zm)
    for ix in axes(Zm, 1)
        My[ix, :] = second_derivatives(gy, view(Zm, ix, :))
    end
    return BicubicSpline(gx, gy, Zm, My)
end

"""Value at (xq, yq): the y spline of every x row at yq, then the not-a-knot spline through those values at xq."""
function (s::BicubicSpline)(xq, yq)
    nx = length(s.gx.x)
    v = [spline_value(s.gy, view(s.Z, ix, :), view(s.My, ix, :), yq) for ix in 1:nx]
    return spline_value(s.gx, v, second_derivatives(s.gx, v), xq)
end
