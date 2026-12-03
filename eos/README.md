# Equations of state

## Tables of the paper (`paper_tables/`)

| file | EOS | sequences |
|---|---|---|
| `rmfnl_theta8fid_fg2r_corrected_crust.npz` | RMF-NL (model of Malik et al., PRD 107, 103018 (2023)) with the BPS crust | `M1p4`, `M1p6`, `M1p8`, `M2p0` |
| `DD2_N_emu.npz` | cold DD2 (Typel et al., PRC 81, 015803 (2010)): n, p, e, mu | `DD2N14`, `DD2N16`, `DD2N`, `DD2N20` |
| `DD2_NY_emu.npz` | cold DD2 with hyperons (couplings of Raduta, EPJA 58, 115 (2022)) | `DD2NYRL` |
| `DD2_NYD_emu.npz` | cold DD2 with hyperons and Delta resonances | `DD2NYDRL` |
| `APR4_PP.npz` | APR4 as the piecewise polytrope of Read et al., PRD 79, 124032 (2009) | `APR4M14`, `APR4M16`, `APR4M18`, `APR4M20` |
| `DD2_N_emu_S1_he_dj.npz`, `DD2_N_emu_S2_he_dj.npz`, `DD2_N_emu_S3_he_dj.npz` | hot nucleonic DD2, stages S1, S2, S3, with an HS(DD2) envelope | `HOTS1`, `HOTS2`, `HOTS3`, `HOTS1M14` ... `HOTS3M20` |

`SHA256SUMS.txt` lists the sha256 of each file. For every sequence, `data/growth_ratio_*.json` names the table of its stars
and its sha256.

The tables hold `nb_fm3`, `eps_mev`, `p_mev` (baryon density in fm^-3, energy density and pressure in MeV fm^-3) for the crust
rows, the bridge rows and the core rows; `i_bridge_start` and `i_core_start` (first bridge and core rows, 0-based); per-row
core quantities (`core_*`, and `env_*` for the hot envelope); the compositional joins (`join_*`); and `meta_json` with the
model, the conventions, the checks and the sha256 of the files that built the table. The rows of the RMF-NL table with
n_B <= 0.005728 fm^-3 (BPS) are the crust of every table.

## Codes

| folder | contents | builds |
|---|---|---|
| `dd2_cold/` | `ddrmf.py` (cold, charge-neutral, beta-equilibrated matter with density-dependent couplings: nucleons, hyperons, Delta resonances, electrons and muons), `specs.py` (model parameters), `build_tables.py`, `build_refined.py` (graded rows around each species onset) | `DD2_N_emu`, `DD2_NY_emu`, `DD2_NYD_emu` |
| `dd2_hot/` | `hot_ddrmf.py` (finite temperature: Fermi-Dirac baryons and leptons with antiparticles, trapped nu_e and nu_mu, photons), `build_hot.py` (isentropic core tables of S1, S2, S3), `make_dummyjoin_hot.py`, `build_hot_env.py` (envelope from the hadronic part of HS(DD2)), `compare_hsdd2_h5.py` (our hot matter against HS(DD2) at 48 points, Appendix A.6), `get_hsdd2.sh` (download of HS(DD2) with sha256 check) | `DD2_N_emu_S1_he_dj`, `_S2_`, `_S3_` |
| `apr4/` | `build_apr4_table.py` | `APR4_PP` |
| `dd2_hot_julia/` | an independent Julia implementation of the cold and hot nucleonic DD2 tables (`README.md`, `COMPARISON_REPORT.md`) | the same tables, as text |
| `hot_rmfnl_apr4/` | `hot_rmfnl.py` (RMF-NL at finite temperature), `hot_apr.py` (APR4 at finite temperature, both phases), `build_hot_nl_apr.py`, `build_hot_env_nl_apr.py`, the checks and their results (`README.md` there) | `RMFNL_emu_S1` ... `APR4_emu_S3`, with and without the hot envelope; not used in the paper |

Python 3.10 or later with numpy, scipy and h5py (`ENVIRONMENT.txt` in the top folder).

## Rebuild

```
./rebuild_all.sh        # set HSDD2_H5=/path/to/hsdd2.h5 to use a local copy of HS(DD2); otherwise it is downloaded (333 MB)
```

The script builds the cold DD2, APR4 and hot tables in `dd2_cold/`, `apr4/` and `dd2_hot/` and runs `compare_rebuilt.py`, which
compares every array with `paper_tables/`. On 2026-11-25 a fresh copy of this folder rebuilt all seven tables in two minutes on
one core, identical to `paper_tables/` in every array (largest relative difference 0), and `compare_hsdd2_h5.py` gave
|P/P_HS - 1| <= 7.0e-5 and |s/s_HS - 1| <= 5.4e-5 at the 48 HS(DD2) points.

`hot_rmfnl_apr4/rebuild.sh` rebuilds the hot RMF-NL and APR4 tables (not used in the paper), runs their checks and compares them
with `hot_rmfnl_apr4/published_tables/`.

## Provenance

`meta_json` of each table records the sha256 of the code that built it (for the hot stages, in the intermediate core tables).
The public copies differ from those files only in the input paths (the crust table now in `paper_tables/`, the location of
HS(DD2)) and in comments; the public `make_dummyjoin_hot.py` leaves out a check that loaded its result into the table reader of
the mode code. The DD-ME2 parameter set in `dd2_cold/specs.py` serves only to check the engine against P. Thakur's earlier
DD-ME2 solver; it enters no table. sha256 of the files that built the tables:

```
0941b8848b5835f36e25e0609dc3d72ce2c307daaf3bac40f0a4d1b23accf8ff  dd2_cold/ddrmf.py
16ac876966c777149b8ab7fa470f2e063fe0dd0426d0771c2c5e0ff764b021ff  dd2_cold/specs.py
2b6d10a27090d4515ef520cbc36b3cb62041a875b2f6a96e7dfb7d4efcf459d3  dd2_cold/build_tables.py
fc3790544782ae205df847c53b4692a9a696f1bff17c1089f90ded70d24f1b2a  dd2_cold/build_refined.py
2325bd2bd61f9ae1baf05b95f19fd0d4788b9d87ca7f325761de306a8a747c34  dd2_hot/hot_ddrmf.py
62b5f5520b967f1488eb8ab2b23dddc4ff8c8038c78e63a9fbb9bfdeeef45a94  dd2_hot/build_hot.py
f04cbfc70e6e320ca4bca4868442497ada04e6139c34c589a913c99a05213ec2  dd2_hot/make_dummyjoin_hot.py
ee193d0d977aa6be9ef44791f6ec81206984cd2eabafe0b3cbe2cc224d62607f  dd2_hot/build_hot_env.py
d355ed37fb09bf2d4cea5d0a12384243518b61672c6936fa035d6022c1d41cdc  dd2_hot/compare_hsdd2_h5.py
275e18e4d35f98834d83e825a81f10fc38f618263c30e4feaa3cb4f78a0fd11f  apr4/build_apr4_table.py
```
