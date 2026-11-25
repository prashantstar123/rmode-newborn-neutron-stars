# Root finders: Brent's bracketing method for scalar equations and a Newton / Levenberg-Marquardt iteration with
# forward-mode automatic-differentiation Jacobians for systems.

"""
    brent_root(f, a, b; xtol = 0.0, maxiter = 400)

Zero of the scalar function f in the bracket [a, b] (f(a) f(b) <= 0) by Brent's method (R. P. Brent, Algorithms for
Minimization without Derivatives, 1973, ch. 4). Stops when the bracket is below 4 eps |x| + xtol (a few ulps for
xtol = 0)."""
function brent_root(f, a::Real, b::Real; xtol::Real = 0.0, maxiter::Int = 400)
    a, b = float(a), float(b)
    fa, fb = f(a), f(b)
    fa == 0 && return a
    fb == 0 && return b
    (fa > 0) == (fb > 0) && throw(ArgumentError("brent_root: no sign change on [$a, $b] ($fa, $fb)"))
    c, fc = a, fa
    d = e = b - a
    for _ in 1:maxiter
        if (fb > 0) == (fc > 0)
            c, fc = a, fa
            d = e = b - a
        end
        if abs(fc) < abs(fb)
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        end
        tol = 2 * eps(Float64) * abs(b) + xtol / 2
        m = (c - b) / 2
        (abs(m) <= tol || fb == 0) && return b
        if abs(e) >= tol && abs(fa) > abs(fb)
            s = fb / fa
            if a == c                                   # secant
                p = 2m * s
                q = 1 - s
            else                                        # inverse quadratic interpolation
                q = fa / fc
                r = fb / fc
                p = s * (2m * q * (q - r) - (b - a) * (r - 1))
                q = (q - 1) * (r - 1) * (s - 1)
            end
            if p > 0
                q = -q
            else
                p = -p
            end
            if 2p < min(3m * q - abs(tol * q), abs(e * q))
                e, d = d, p / q
            else
                d = e = m
            end
        else
            d = e = m
        end
        a, fa = b, fb
        b += abs(d) > tol ? d : copysign(tol, m)
        fb = f(b)
    end
    error("brent_root: no convergence on the bracket")
end

"""
    solve_system(F, x0; tol = 1e-13, maxiter = 100) -> (x, residual, converged)

Root of F: R^n -> R^n. Newton steps with the exact Jacobian (ForwardDiff) and a backtracking line search on |F|_2;
when the Newton direction does not reduce |F|_2, Levenberg-Marquardt steps (Marquardt scaling) are tried. After the
max-norm residual is below `tol` the iteration continues while it still decreases (polish to rounding level).
Returns the best point found, its max-norm residual and whether it is below `tol`."""
function solve_system(F, x0::AbstractVector{<:Real}; tol::Real = 1e-13, maxiter::Int = 100)
    x = Vector{Float64}(x0)
    r = F(x)
    all(isfinite, r) || return (x, Inf, false)
    nr = norm(r)
    best_x, best_r = copy(x), maximum(abs, r)
    lm = 1e-3
    polished = 0
    for _ in 1:maxiter
        J = ForwardDiff.jacobian(F, x)
        moved = false
        dx = all(isfinite, J) ? (try
            -(J \ r)
        catch
            nothing
        end) : nothing
        if dx !== nothing && all(isfinite, dx)
            t = 1.0
            for _ in 1:40
                xt = x .+ t .* dx
                rt = F(xt)
                if all(isfinite, rt) && norm(rt) < nr
                    x, r, nr = xt, rt, norm(rt)
                    moved = true
                    break
                end
                t /= 2
            end
        end
        if !moved && all(isfinite, J)
            A = J' * J
            g = J' * r
            dA = diag(A)
            scale = Diagonal(max.(dA, 1e-12 * max(maximum(dA), 1e-300)))
            for _ in 1:30
                dx = try
                    -((A + lm * scale) \ g)
                catch
                    nothing
                end
                if dx !== nothing && all(isfinite, dx)
                    xt = x .+ dx
                    rt = F(xt)
                    if all(isfinite, rt) && norm(rt) < nr
                        x, r, nr = xt, rt, norm(rt)
                        moved = true
                        lm = max(lm / 10, 1e-12)
                        break
                    end
                end
                lm *= 10
            end
        end
        mr = maximum(abs, r)
        if mr < best_r
            best_x, best_r = copy(x), mr
        end
        moved || break
        if mr <= tol
            polished += 1
            polished >= 3 && break
        end
    end
    return best_x, best_r, best_r <= tol
end
