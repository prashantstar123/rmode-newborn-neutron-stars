"""
    HotDD2EOS

Independent Julia implementation (written 2026-11-18) of the DD2 relativistic mean-field equation of state that was used
for the hot proto-neutron-star snapshots of the r-mode Letter: cold and finite-temperature beta-equilibrated nucleonic
matter (n, p, e, mu; trapped nu_e, nu_mu; photons), the isentropic snapshot tables S1, S2, S3, the hot HS(DD2) envelope
and the bookkeeping joins.

Model: density-dependent couplings of Typel et al., PRC 81, 015803 (2010), Eqs. 75-77 and Tables II-III (DD2);
field equations and rearrangement self-energy as in Marques et al., PRC 96, 045806 (2017), Eqs. 3-13, and Raduta,
EPJA 58, 115 (2022), Eqs. 3-15. Finite temperature: Fermi-Dirac distributions for particles and antiparticles.
Envelope: hadronic part (nucleons + nuclei) of HS(DD2) (Hempel & Schaffner-Bielich, NPA 837, 210 (2010); Typel et al.
2010), public table of stellarcollapse.org (O'Connor & Ott, CQG 27, 114103 (2010) layout).

Numerics are this package's own: Newton iterations with forward-mode automatic-differentiation Jacobians,
Brent's method for brackets, Fermi integrals by composite Gauss-Legendre quadrature in the rapidity variable
(k = m sinh u), closed forms for massless neutrinos, tensor-product not-a-knot cubic splines for the HS(DD2) table.
"""
module HotDD2EOS

using LinearAlgebra
using Printf
using SHA
using Dates
import ForwardDiff
import JSON3
import HDF5
import Zlib_jll

include("constants.jl")
include("model.jl")
include("quadrature.jl")
include("fermigas.jl")
include("solvers.jl")
include("cold.jl")
include("hot.jl")
include("npz.jl")
include("crust.jl")
include("splines.jl")
include("hsdd2.jl")
include("envelope.jl")
include("output.jl")

end # module
