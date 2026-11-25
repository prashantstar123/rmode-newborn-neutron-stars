# HotDD2EOS: an independent Julia implementation of the hot DD2 equation-of-state tables

Written on 2026-11-18 by Opus 5.5 (Claude) as a second implementation of the Python code behind the DD2 tables of the paper:
the cold solver of 2026-10-13 (`eos/dd2_cold`) and its finite-temperature extension of 2026-11-06/07 (`eos/dd2_hot`). The
code was written from the model equations; it does not call Python and does not transliterate the Python numerics. On
2026-11-18 it reproduced every reference table row by row (largest relative difference in P, eps, n_B and T: 1.2e-11; full
numbers in `COMPARISON_REPORT.md`).

## What it computes

| Julia table (`output/`) | content | Python reference |
|---|---|---|
| `DD2_N_emu_cold` | cold (T = 0), neutrino-free, charge-neutral beta equilibrium of n, p, e, mu; uniform grid 0.04 ... 1.25 fm^-3 (step 1e-4) plus one row at the muon onset | `eos/dd2_cold/tables/DD2_N_emu.npz` |
| `DD2_N_emu_cold_refined` | the same with graded native rows around the onset (q = 2^(1/4), 2.5e-4 down to 1e-10 fm^-3) | `eos/dd2_cold/tables_refined/DD2_N_emu.npz` |
| `DD2_N_emu_S1`, `_S2`, `_S3` | isentropic snapshots: S1 s = 1, Y_Le = 0.4; S2 s = 2, Y_Le = 0.2 (Y_Lmu = 0, neutrinos trapped); S3 s = 2, neutrino free. 1501 log-uniform core rows 0.04 ... 1.25 fm^-3, cold BPS crust, first-law bridge | `eos/dd2_hot/tables/DD2_N_emu_S{1,2,3}.npz` |
| `DD2_N_emu_S*_dj` | the same rows with one bookkeeping join (species `none`, direction `dummy`) at the core row nearest the cold muon onset | `..._dj.npz` |
| `DD2_N_emu_S*_he` | hot envelope: below the junction, the hadronic part of HS(DD2) with leptons and photons added as in the core; junction row and continuity factors; hot core above | `..._he.npz` |
| `DD2_N_emu_S*_he_dj` | the `_he` rows with the bookkeeping join at the row nearest the cold muon onset: the production tables of the 12 hot stars | `..._he_dj.npz` |

Checks written to `output/`: `selftest.json` (numerical building blocks), `hsdd2_check.json` (our hot matter against
HS(DD2) at the 48 points of `compare_hsdd2_h5.json`), `cold_limit.json` (T -> 0 limit of the hot solver against the
cold table), `reference_residuals.json` (the Julia equations evaluated at the stored Python states).

## Physics and sources

* DD2 nucleonic sector: Typel, Roepke, Klaehn, Blaschke & Wolter, PRC 81, 015803 (2010), Eqs. 75-77, Tables II and III:
  Gamma_sigma,omega(n) = Gamma(nsat) a (1 + b (x + d)^2)/(1 + c (x + d)^2), Gamma_rho(n) = Gamma(nsat) exp(-a (x - 1)),
  x = n/nsat, nsat = 0.149065 fm^-3; m_sigma = 546.212459, m_omega = 783, m_rho = 763 MeV; m_n = 939.56536,
  m_p = 938.27203 MeV; hbar c = 197.3269804 MeV fm; m_e = 0.51099895, m_mu = 105.6583755 MeV.
* Mean-field equations with density-dependent couplings and the rearrangement self-energy Sigma_R: Marques, Oertel,
  Hempel & Novak, PRC 96, 045806 (2017), Eqs. 3-13; Raduta, EPJA 58, 115 (2022), Eqs. 3-15 (the same model). The
  phi meson (m_phi = 1020 MeV) is carried but couples only to hyperons, so it is zero here.
* Finite temperature: Fermi-Dirac distributions for particles and antiparticles of n, p, e, mu; massless nu_e and
  nu_mu with antineutrinos (g = 1); black-body photons. Beta equilibrium mu_b = mu_n - q_b (mu_e - mu_nue),
  mu_mu = mu_e - mu_nue + mu_numu; constraints: charge neutrality, baryon number, entropy per baryon, and trapped lepton
  fractions (S1, S2) or mu_nu = 0 without a neutrino gas (S3). P is the direct (field) pressure; the Gibbs form
  mu_n n + mu_nue Y_Le n + mu_numu Y_Lmu n + T s - eps is checked (agreement <= 5.2e-13).
* Envelope: HS(DD2), the statistical model of Hempel & Schaffner-Bielich, NPA 837, 210 (2010) with DD2 nucleons,
  as the public stellarcollapse.org table (layout of O'Connor & Ott, CQG 27, 114103 (2010)):
  `Hempel_DD2EOS_rho234_temp180_ye60_version_1.1_20120817.h5.bz2`.

## Inputs (identical to those of the Python builds)

| input | sha256 |
|---|---|
| prescribed crust, BPS rows n_B <= 0.005728 fm^-3: `eos/paper_tables/rmfnl_theta8fid_fg2r_corrected_crust.npz` (read-only) | `2d0e91b6a72a671428ef56a3fb60714c37ae67ad24960b5bdb7d03201b4c1b7a` |
| HS(DD2) `.h5.bz2` from `https://stellarcollapse.org/~evanoc/Hempel_DD2EOS_rho234_temp180_ye60_version_1.1_20120817.h5.bz2`, checked before use against `eos/dd2_hot/results/hsdd2.h5.bz2.sha256` | `b069b92ccbfb7d1bafc209055df56a1e30fb5eb1e8af1d18e4d042a9ffaf5203` |
| the decompressed `hsdd2.h5` (465,021,184 bytes) | `36361bba721d47242d2b174c95694af33400929f3e9638d6686d5381da77d656` |

## What is shared with the Python code and what is independent

Shared (physical inputs and recipes, so that rows can be compared one to one): every constant, mass and coupling
above; the particle content and lepton/neutrino/photon treatment; the snapshot definitions; the density grids (cold:
nodes k 1e-4 rounded to 10 decimals as numpy does; hot: 0.04 (1.25/0.04)^(i/1500); envelope: every HS(DD2) node with
1e-11 <= n_B < 0.30 fm^-3); the event-refinement rule; the crust rows and the first-law bridge (cubic Hermite for the
cold tables; for hot tables the cubic unless it fails the convexity/causality test, then the convex exponential); the
envelope recipe (hadronic part of HS(DD2), bicubic interpolation in (Y_q, log T) at each node, nodes without a root
inside the table's (Y_e, T) box dropped, junction rule with its 0.20 ... 0.28 fm^-3 targets and Xh, Xa < 1e-4, cubic
through four nodes, pressure factor and energy shift); the bookkeeping-join rule.

Independent (written new here): the nonlinear solvers (Newton with forward-mode automatic-differentiation Jacobians,
backtracking, Levenberg-Marquardt fallback, polished to the rounding floor; the reference uses MINPACK hybr/lm with
finite-difference Jacobians); all bracketed roots (own Brent, converged to a few ulp; the reference uses scipy brentq
with its tolerances); the Fermi integrals (Gauss-Legendre quadrature in the rapidity k = m sinh u with pieces of at most
4 T in energy and 0.25 in u; the reference integrates in k with 64-point rules on 20 T-wide pieces of a +-40 T
window); exact closed
forms for the massless neutrino gases; the T = 0 seas by quadrature in the rapidity (the reference uses the closed
forms); the starting procedure and continuation (linear predictor); the muon-onset location; the not-a-knot
tensor-product spline (the reference uses scipy RectBivariateSpline, which for s = 0 is the same interpolant); the
cubic through four nodes (Lagrange form; the reference uses numpy polyfit); the readers of `.npz` (own, with zlib)
and HDF5 (HDF5.jl).

## Layout

```
Project.toml, Manifest.toml   project-local Julia environment (Julia 1.12.6; ForwardDiff 1.3.3, JSON3 1.14.3,
                              HDF5 0.17.4 with HDF5_jll 2.2.4; stdlibs LinearAlgebra, Printf, SHA, Dates, Zlib_jll)
src/HotDD2EOS.jl              module; constants.jl (inputs), model.jl (couplings), quadrature.jl, fermigas.jl,
                              solvers.jl, cold.jl, hot.jl, npz.jl, crust.jl (crust rows, bridges), splines.jl,
                              hsdd2.jl (HS(DD2) reader and fixed-composition matter), envelope.jl, output.jl
scripts/                      selftest.jl, build_cold.jl, build_hot.jl, build_envelope.jl, check_hsdd2.jl,
                              reference_residuals.jl, cold_limit.jl, common.jl; run_all.sh (whole pipeline);
                              setup_environment.jl
compare/                      compare_tables.py (row-by-row comparison with the Python tables, read-only),
                              explain_differences.py, make_report_tables.py
output/                       written by the scripts: the Julia tables and check results (format below)
COMPARISON_REPORT.md          the comparison of 2026-11-18
```

## How to run

```
cd eos/dd2_hot_julia
julia --project=. -e 'using Pkg; Pkg.instantiate()'     # once: installs the pinned packages
../dd2_hot/get_hsdd2.sh                                  # public HS(DD2) -> ../dd2_hot/hsdd2/hsdd2.h5 (sha256 checked)
scripts/run_all.sh ../dd2_hot/hsdd2/hsdd2.h5             # builds everything, runs every check and the comparison
```

The comparison steps (`reference_residuals.jl`, `cold_limit.jl`, `compare/`) read the Python tables, so build those first
(`eos/README.md`). Single-threaded; the whole pipeline takes about 80 s (peak resident memory 0.87 GB). Three complete
builds gave bitwise identical data files.

## Output format

Every table `NAME` is `output/NAME.json` plus one text file per column group, `output/NAME.<group>.txt`
(whitespace-separated columns, `%.17e`, exact Float64 round trip; first line `# ` + column names). Groups: `table`
(`nb_fm3`, `eps_mev`, `p_mev`: full table with crust and bridge rows), `core` (`core_*` and `Y_*`, the reference
column names), `env` (`env_*`), and diagnostics (`diag`: Gibbs pressure, entropy per baryon, mu_numu, mu_mu, solver
residual; `envd`: envelope rows before the junction factors). The JSON header holds `i_bridge_start`, `i_core_start`
(0-based, as in the `.npz`), the joins (`join_species`, `join_direction`, `join_nb_fm3`, `join_p_mev`,
`join_eps_mev`), the model parameters, snapshot, crust and bridge data, the checks, input and source-file sha256 and
the sha256 of every data file. Units: n_B fm^-3; eps, P MeV fm^-3; T, chemical potentials, fields MeV.

## Scope and limits

* Ported: the nucleonic DD2 with electrons and muons (the content of all 12 hot stars of the paper) and its cold table.
  The hyperon and Delta members (DD2_NY, DD2_NYD) are not ported.
* The continuation fallbacks (sub-stepping) were never needed: every row converged from its predictor (recorded in
  the headers), so those code paths are not exercised by these builds.
* The original `make_dummyjoin_hot.py` also loaded the tables into the table reader of the mode code as a consumer
  check; that reader is not part of this port. The join rows themselves are reproduced and compared.
* Output is the neutral text format above, not `.npz`.
