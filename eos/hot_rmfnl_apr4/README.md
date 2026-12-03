# Hot RMF-NL and hot APR4 equations of state

Finite-temperature versions of the two other nuclear models of the paper, RMF-NL and APR4, built and checked like the hot DD2
tables of the paper (`../dd2_hot/`). These tables are not used in the paper (arXiv:2612.04092).

## Models

* **RMF-NL** (`hot_rmfnl.py`): the nonlinear relativistic mean-field model of Malik et al., PRD 107, 103018 (2023), with the
  couplings of the paper (posterior medians of Thakur & Malik 2026), exactly as coded in Malik's public `fastRMF_EoS.py`
  (CompactObject), which produced the cold table `../paper_tables/rmfnl_theta8fid_fg2r_corrected_crust.npz`. Constants as there:
  hbar c = 197.327053 MeV fm, m_N = 4.7583690772 fm^-1, m_sigma = 500, m_omega = 782.6, m_rho = 769 MeV.
* **APR4** (`hot_apr.py`): the Hamiltonian density of Akmal, Pandharipande & Ravenhall, PRC 58, 1804 (1998), for the
  A18+dv+UIX* interaction (their Table XII, the same numbers as Table I of Schneider et al., PRC 100, 025803 (2019)), at finite
  temperature as in Constantinou et al., PRC 89, 065802 (2014) and Schneider et al. (2019): nonrelativistic quasi-nucleons with
  density-dependent effective masses, a low-density phase (LDP) and a neutral-pion-condensed high-density phase (HDP). The paper
  uses the piecewise-polytrope fit of APR4 by Read et al. (2009); this code uses the model itself.

Both use the Fermi-Dirac integrals of `../dd2_hot/hot_ddrmf.py` and the same matter as the hot DD2 tables: nucleons, electrons
and muons with antiparticles, trapped nu_e and nu_mu with zero muon-lepton number (S1, S2) or no neutrinos (S3), photons,
beta equilibrium. S1: entropy per baryon s = 1, Y_L = 0.4; S2: s = 2, Y_L = 0.2; S3: s = 2, neutrino free.

**APR4 phase transition.** Along each isentrope the LDP and HDP branches are joined where the enthalpy per baryon
h = (eps + P)/n_B is equal at equal pressure (the Maxwell construction at fixed s and lepton fractions; at T = 0 it is APR's
condition of equal neutron chemical potential and pressure, each phase charge neutral). The tables therefore have two rows at
the transition pressure, recorded in `join_*` (`pi0`); eps and n_B jump, h is continuous. In cold beta-stable matter the code
gives coexistence between 0.2048 fm^-3 (proton fraction 0.0735) and 0.2369 fm^-3 (0.0588); APR (1998) found 0.204 (0.073) and
0.237 (0.057). On the hot isentropes the transition lies at P = 18.8 (S1), 17.0 (S2) and 13.8 MeV fm^-3 (S3). APR is
nonrelativistic: the sound speed exceeds c above n_B = 0.894-0.898 fm^-3 (`acausal_from_nB` in the metadata; the Read et al.
fit of APR4 above 0.871 fm^-3).

## Tables (`published_tables/`)

| file | rows |
|---|---|
| `RMFNL_emu_S1.npz` ... `APR4_emu_S3.npz` | core from n_B = 0.04 to 1.25 fm^-3 (1500 log-spaced rows, plus the two transition rows for APR4); below 0.005728 fm^-3 the crust rows of the RMF-NL table of the paper and the first-law bridge of `../dd2_hot/build_hot.py` |
| `RMFNL_emu_S1_he_dj.npz` ... `APR4_emu_S3_he_dj.npz` | the same core; below 0.005728 fm^-3 the hot envelope of the hot DD2 stars of the paper (nucleons and nuclei from HS(DD2), our leptons and photons; `inputs/`), joined to the core at 0.04 fm^-3 by the same first-law bridge; one bookkeeping join at 0.1195 fm^-3 (and the APR4 transition) |

Layout as `../paper_tables/` (`nb_fm3`, `eps_mev`, `p_mev`, `i_bridge_start`, `i_core_start`, `core_*`, `env_*`, `join_*`,
`meta_json` with the conventions, the checks and the sha256 of the inputs and codes). The `.json` files repeat `meta_json`.

**Envelope.** A splice of the HS(DD2) envelope to these cores near 0.2 fm^-3, as for hot DD2, is impossible: there their energy
per baryon differs from DD2 by up to about 1%, which no thermodynamically consistent bridge over that short range can absorb. The
tables therefore follow the recipe of the cold tables of the paper, with the hot envelope in place of the crust of Baym et al.
Above 0.04 fm^-3 the matter is the model's uniform matter, as for the cold stars of the paper. Applied to hot DD2
(`compare_env_dd2_low.py`), this recipe changes the energy density by at most 0.33% and the pressure between 0.006 and
0.1 fm^-3 by at most 33% (S1), 8% (S2) and 6% (S3), above 0.1 fm^-3 by at most 5%, relative to the hot DD2 tables of the paper
(nuclei up to 0.16 fm^-3).

## Checks (`results/`)

| check | script | result |
|---|---|---|
| RMF-NL at T = 0 against the cold RMF-NL table of the paper, all 12002 rows (n_B = 0.0075-1.43 fm^-3) | `check_cold_rmfnl.py` | eps 6.7e-14, P 1.9e-11, mu_e 1.8e-11 MeV; same muon onset; the finite-T path approaches it as T^2 |
| same code with FSUgold against HS(FSG) of Hempel & Schaffner-Bielich (CompOSE), 154 uniform-matter nodes, T = 5-50 MeV, n_B = 0.1-1.0 fm^-3, Y_q = 0.1-0.5 | `compare_hs_rmfnl.py compose_hs_fsg FSU` | P 4.3e-7, s 2.5e-7, energy per baryon within 1e-4 MeV |
| same code with IUFSU against HS(IUF), 124 nodes | `compare_hs_rmfnl.py compose_hs_iuf IUFSU` | P 5.2e-7, s 2.5e-7 |
| APR at T = 0 against the twelve properties in Table II of Schneider et al. (2019) | `check_apr.py` | 11 equal to the printed digits; Q_sat = -1053.95 vs -1054.1 MeV (`qsat_probe.py`: independent of the step, 1 MeV spread from the nucleon-mass convention) |
| thermodynamic consistency: P = n^2 d(F/n)/dn, s = -dF/dT, entropy formula against the Fermi-Dirac integral | `check_apr.py` | 1.2e-9, 4.3e-11, 7.9e-14 |
| APR against the bulk-matter routine of the APR code of Schneider et al., 400 points (T = 5-50 MeV, n_B = 0.1-1.0 fm^-3, y = 0.1-0.5, both phases) | `compare_apr_schneider.py` | P 3.2e-13, s 5.7e-13, energy and free energy 6e-13 MeV fm^-3, chemical potentials 8e-13 MeV; same phase at every node |

FSUgold: HS(FSG) is matched with lambda = 0.0238 (the three-digit FSUgold value) and the nucleon masses of the table
(939.56535 and 938.27201 MeV); with lambda = 0.023762 of Fattoyev et al., PRC 82, 055803 (2010), the difference is 1.2e-3
(`fsg_probe.py`). IUFSU is matched with the couplings of Fattoyev et al. as printed. The comparison rows
(`compose_hs_fsg/`, `compose_hs_iuf/`) were extracted by `stream_compose.py` from the CompOSE tables, keeping only the nodes
(the sha256 of each stream is in `stream_record.json`); `python3 stream_compose.py URL compose_hs_fsg` repeats it.

## Rebuild

```
./rebuild.sh        # about ten minutes on one core; ends with compare_published.py
```

It builds the twelve tables in `tables/`, runs the checks and compares every array with `published_tables/`. For the check
against the APR code of Schneider et al. (GPLv3, https://bitbucket.org/andschn/apreos), build its bulk-matter routines with the
driver of this folder and pass it as `APR_DRIVER`:

```
git clone https://bitbucket.org/andschn/apreos.git; S=apreos/SNA/src; B=build; mkdir -p $B
for f in modules/kind_types modules/physical_constants modules/global_variables modules/fermi_integrals \
         bulk_matter/skyrme_coefficients bulk_matter/density bulk_matter/effective_mass bulk_matter/eta bulk_matter/tau \
         bulk_matter/potential bulk_matter/force bulk_matter/mu bulk_matter/entropy bulk_matter/energy bulk_matter/free_energy \
         bulk_matter/pressure bulk_matter/Skyrme_bulk; do
  gfortran -O2 -ffree-line-length-none -J$B -c $S/$f.f90 -o $B/$(basename $f).o; done
gfortran -O2 -ffree-line-length-none -J$B apr_bulk_driver.f90 $B/*.o -o apr_bulk_driver
APR_DRIVER=$PWD/apr_bulk_driver ./rebuild.sh
```

The diagnostic of the envelope recipe builds the hot DD2 cores in `../dd2_hot/tables/` if they are missing.

## References

Akmal, Pandharipande & Ravenhall, PRC 58, 1804 (1998); Constantinou, Muccioli, Prakash & Lattimer, PRC 89, 065802 (2014);
Schneider, Constantinou, Muccioli & Prakash, PRC 100, 025803 (2019); Malik, Ferreira, Albino & Providencia, PRD 107, 103018
(2023); Hempel & Schaffner-Bielich, NPA 837, 210 (2010); Todd-Rutel & Piekarewicz, PRL 95, 122501 (2005); Fattoyev, Horowitz,
Piekarewicz & Shen, PRC 82, 055803 (2010); Read, Lackey, Owen & Friedman, PRD 79, 124032 (2009); Typel et al., PRC 81, 015803
(2010).
