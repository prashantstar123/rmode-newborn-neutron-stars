# One-time setup of the project-local environment (run from the project folder with --project=.).
# ForwardDiff and JSON3 are taken from the versions already installed (offline resolution); HDF5.jl is the only
# package that has to be downloaded (needed to read the public HS(DD2) table). The remaining deps are stdlibs.
using Pkg
Pkg.offline(true)
Pkg.add(["ForwardDiff", "JSON3"])
Pkg.add(["LinearAlgebra", "Printf", "SHA", "Dates", "Zlib_jll"])
Pkg.offline(false)
Pkg.add("HDF5"; preserve = Pkg.PRESERVE_ALL)
Pkg.status()
Pkg.precompile()
println("SETUP_DONE")
