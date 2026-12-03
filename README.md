# R-mode frequencies and growth times of rapidly rotating cold and hot newborn neutron stars in full general relativity

Data, equation-of-state codes and a one-command reproduction of Figures 1-3 and Tables 1-2 of the paper

> P. Thakur and Y. Lim, *R-mode Frequencies and Growth Times of Rapidly Rotating Cold and Hot Newborn Neutron
> Stars in Full General Relativity*, [arXiv:2612.04092](https://arxiv.org/abs/2612.04092) (2026).

## One command

```
./reproduce.sh
```

This rebuilds the three figures and the two tables from `data/` and compares them with the shipped files: the plotted numbers of
every figure (`figs/fig*_data.csv`) and the table rows exactly as printed in the paper (`tables/table1.tex`, `tables/table2.tex`).
It needs Python 3.10 or later with numpy and matplotlib (versions used: `ENVIRONMENT.txt`) and takes about a minute. The run on
the authors' machine ends with the lines below (PNG pixels can differ with another matplotlib or FreeType version; the plotted
numbers are checked through the CSV files)

```
figs/fig1.pdf       size 87444 vs 87444 bytes
figs/fig1.png       pixel-identical
figs/fig1_data.csv  identical (487 lines)
figs/fig2.pdf       size 82678 vs 82678 bytes
figs/fig2.png       pixel-identical
figs/fig2_data.csv  identical (553 lines)
figs/fig3.pdf       size 106480 vs 106480 bytes
figs/fig3.png       pixel-identical
figs/fig3_data.csv  identical (417 lines)
tables/table1.tex   identical (21 lines)
tables/table2.tex   identical (27 lines)
tables/tables.csv   identical (47 lines)
ALL AGREE
```

The mode frequencies and growth times enter as data: the repository contains no stellar-structure or mode code.

## Stars

| sequence names in the data | star (nonrotating gravitational mass M0) |
|---|---|
| `M1p4`, `M1p6`, `M1p8`, `M2p0` | RMF-NL, M0 = 1.4, 1.59969, 1.8, 2.0 Msun |
| `DD2N14`, `DD2N16`, `DD2N`, `DD2N20` | DD2 nucleonic (n, p, e, mu), M0 = 1.4, 1.59969, 1.8, 2.0 Msun |
| `DD2NYRL`, `DD2NYDRL` | DD2 with hyperons (NY) and with hyperons and Delta resonances (NYDelta), 1.8 Msun |
| `APR4M14`, `APR4M16`, `APR4M18`, `APR4M20` | APR4, M0 = 1.4, 1.59969, 1.8, 2.0 Msun |
| `HOTS1`, `HOTS2`, `HOTS3` | hot newborn DD2 stars S1, S2, S3 with the baryon mass of the cold 1.8 Msun DD2 star |
| `HOTS1M14` ... `HOTS3M20` | the same stages at the baryon masses of the cold 1.4, 1.6 and 2.0 Msun DD2 stars |

The hot stars follow three stages of proto-neutron-star evolution (Pons et al. 1999). S1 has entropy per baryon s = 1 k_B and
lepton fraction Y_L = 0.4, and S2 has s = 2 k_B and Y_L = 0.2. S3 has s = 2 k_B after the neutrinos have escaped (Malfatti et
al. 2019, Raduta et al. 2020). Each hot star has the baryon mass of the cold DD2 star into which it cools. Tables 1-2 label a
hot star by its stage and, in parentheses, its mass after cooling.

## Hot equation of state

We built the hot equation of state for this paper. Its main points:

* **DD2 throughout the star.** The core is nucleonic DD2 at finite temperature, with the couplings and masses of Typel et al.
  (2010) that we use for the cold DD2 stars. The saturation density is 0.149065 fm^-3 and the sigma-meson mass is
  546.212459 MeV.
* **A hot envelope, no cold crust.** Below 0.22 fm^-3 in S1 and S2 and 0.20 fm^-3 in S3, the nucleons and nuclei come from the
  HS(DD2) supernova table (Hempel & Schaffner-Bielich 2010), built on the same DD2 interaction. The entropy per baryon is the
  same throughout each star.
* **Muons and muon neutrinos.** Electrons and muons with their antiparticles are present in every stage. In S1 and S2, electron
  and muon neutrinos are trapped with their antineutrinos. Y_L counts electrons and electron neutrinos, and the net muon-lepton
  number is zero, so the muons are balanced by muon antineutrinos.
* **Photons** are included in every stage, in the core and in the envelope.
* **Checked against HS(DD2) and a second code.** In uniform matter at 0.10-0.83 fm^-3, 5-51 MeV and electron fractions of
  0.1-0.3, our model agrees with HS(DD2) to 7.0e-5 in pressure and 5.4e-5 in entropy. A second implementation in Julia
  (`eos/dd2_hot_julia/`) reproduces every hot-star table to 1.2e-11 in pressure.
* **Public and rebuildable.** `eos/` holds every code that built the tables, with their sha256. `eos/rebuild_all.sh` rebuilds
  the DD2 and APR4 tables, identical to the published ones in every array.
* **Full-GR r-modes of hot, rapidly rotating stars.** With these tables, the paper computes r-mode frequencies and growth times
  in full general relativity, from slow rotation to near mass shedding. To our knowledge, these are the first such results for
  hot newborn stars.

## Where each item comes from

| paper item | code | data |
|---|---|---|
| Figure 1, ratio F of the full-GR growth time to the LOM98 estimate | `code/make_fig1.py` | `data/growth_ratio_*.json`, `data/frequency_rows_*.json` |
| Figure 2, frequency f_GW / nu = 2 - Re kappa | `code/make_fig2.py` | `data/frequency_rows_*.json`, `data/growth_ratio_*.json` (spin range) |
| Figure 3, residual of the slow-rotation expansion | `code/make_fig3.py` | `data/frequency_rows_*.json`, `data/slow_rotation.json`, `data/kappa4_fit_families.json` |
| Table 1, F and D_crit at 716.3556 Hz | `code/make_tables.py` | `data/growth_ratio_*.json` |
| Table 2, reference stars and frequency coefficients | `code/make_tables.py`, `code/kappa.py` | `data/growth_ratio_*.json` (M0, R0), `data/frequency_rows_*.json` (f_K), `data/slow_rotation.json`, `data/kappa4_fit_families.json` |
| equations of state | `eos/` | `eos/paper_tables/` |

`code/display_common.py` holds the panels, colours, symbols, named spins, the gap rule and the common spin range of the figures.
`tables/tables.csv` lists the unrounded values behind both tables.

## Data files

Each family of sequences has two files: `cold_rmfnl_dd2_18` (RMF-NL and the three DD2 stars at 1.8 Msun), `cold_dd2n_mass`
(DD2 nucleonic at 1.4, 1.6, 2.0 Msun), `apr4`, `hot_18` and `hot_mass`. Units: Hz, s^-1, Msun, km.

`frequency_rows_<family>.json`

* `sequences.<name>.fK_Hz`: Kepler (mass-shedding) frequency f_K at fixed baryon number.
* `sequences.<name>.rows[]`: one entry per computed spin. `label` (eta to the digits used as a row name), `eta_unrounded`
  (eta = Omega^2 / (pi G rho0_bar)), `f_spin_Hz_table` (spin frequency nu), `kappa` (Re kappa, so f_GW = (2 - Re kappa) nu),
  `E_tot` (total numerical uncertainty of Re kappa), `f_GW_Hz` (inertial-frame gravitational-wave frequency),
  `real_frequency_eligible` (the row enters the frequency figures).
* `exclusion_ledger[]`: rows without a value for the frequency or the growth displays: `sequence`, `label`, `excluded_from`
  (`growth only`, `real frequency and growth`, `all (absent)`). Guide lines in the figures are not drawn across these points.

`growth_ratio_<family>.json`

* `sequences.<name>.reference`: `M0` and `R0_km` (gravitational mass and circumferential radius of the nonrotating star) and
  `eos_table` (file name in `eos/paper_tables/` and its sha256).
* `sequences.<name>.conventions.rest_mass.nodes[]` and `.energy_density.nodes[]`: growth nodes with `label`, `nu_Hz`, `F`
  (tau_GW / tau_LOM98 with the rest-mass density rho = m_u n or with eps / c^2 in the LOM98 integral), `Eim_tot` (relative
  uncertainty e of Im kappa; F lies between F/(1+e) and F/(1-e)) and `D_crit_s_inv` (= 1 / tau_GW). The LOM98 growth time
  is tau_GW / F.
* `sequences.<name>.excluded_inside_range[]`: spins inside the plotted range without a growth node.

`slow_rotation.json`: slow-rotation coefficients of every sequence that has them, `kappa0`, `kappa0_err`, `kappa2` (the record
as a decimal string), `kappa2_err`, `kappa2_stored` (the value stored for the rapid-rotation fits; Figure 3 uses it) and
`record` (source of the value).

`kappa4_fit_families.json`: the least-squares fits of Re kappa = kappa0 + kappa2 eta + kappa4 eta^2 + ... for every sequence,
with `n_terms`, `eta_max`, `acceptable` and the kappa4 of the fit (`kappa4`), its formal error (`kappa4_formal`) and its value
with kappa0 and kappa2 fixed at their slow-rotation values (`kappa4_rigid`). `code/kappa.py` reads out the quoted kappa4 and its
uncertainty as described in Appendix A.3.

## Equations of state

`eos/` holds the codes that built the cold and hot DD2 tables and the APR4 table, an independent Julia implementation of the hot
DD2 tables, and the eight EOS tables used for the stars of the paper. `eos/rebuild_all.sh` rebuilds the tables and compares
them with `eos/paper_tables/`. See `eos/README.md`.

## Hot RMF-NL and APR4 equations of state (not used in the paper)

`eos/hot_rmfnl_apr4/` holds finite-temperature versions of the RMF-NL and APR4 models, built and checked like the hot DD2
tables. Their main points:

* **Same matter and stages as hot DD2.** The tables cover the stages S1, S2 and S3 of the hot stars (see Stars). Nucleons,
  electrons and muons with their antiparticles, and photons, are present in every stage. Electron and muon neutrinos are
  trapped in S1 and S2, with zero net muon-lepton number.
* **RMF-NL** (`hot_rmfnl.py`): the model of Malik et al. (2023) with the couplings of the paper. At zero temperature it
  reproduces all 12002 rows of the cold RMF-NL table of the paper to 1.9e-11 in pressure. With the FSUgold and IUFSU couplings,
  the same code agrees with the HS(FSG) and HS(IUF) supernova tables (Hempel & Schaffner-Bielich 2010) to 4.3e-7 and 5.2e-7 in
  pressure.
* **APR4** (`hot_apr.py`): the A18+dv+UIX* Hamiltonian of Akmal et al. (1998), at finite temperature as in Schneider et al.
  (2019), with the low-density phase and the neutral-pion-condensed high-density phase. The cold APR4 stars of the paper use
  the piecewise-polytrope fit of Read et al. (2009) to it. The code agrees with the APR code of Schneider et al. to 3.2e-13 in
  pressure at 400 points. In cold beta-stable matter the two phases coexist between 0.2048 and 0.2369 fm^-3 (Akmal et al.:
  0.204 and 0.237).
* **Twelve tables** (`eos/hot_rmfnl_apr4/published_tables/`): S1, S2 and S3 of each model. Each comes once with the cold BPS
  crust of the paper's cold tables (`RMFNL_emu_S1.npz` ...) and once with the hot envelope of the hot DD2 stars
  (`RMFNL_emu_S1_he_dj.npz` ...), in the layout of `eos/paper_tables/`. The APR4 tables keep the density jump of the phase
  transition.
* **Rebuildable.** `eos/hot_rmfnl_apr4/rebuild.sh` rebuilds the twelve tables, runs the checks and compares every array with
  the published tables. On 2026-12-03 a fresh clone of this repository rebuilt all twelve, identical in every array. Details:
  `eos/hot_rmfnl_apr4/README.md`.

## Contents

```
reproduce.sh        the one command
code/               figure and table scripts, comparison with the shipped files
data/               mode frequencies, growth-time ratios and frequency coefficients of the 26 sequences
figs/, tables/      the shipped figures (PDF as in the paper, PNG), their plotted data, and the printed table rows
eos/                EOS codes and tables
eos/hot_rmfnl_apr4/ hot RMF-NL and APR4 codes and tables (not used in the paper)
```

## License

MIT (`LICENSE`). If you use the data or the codes, please cite the paper (`CITATION.cff`).
