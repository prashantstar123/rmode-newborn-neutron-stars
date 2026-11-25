# Physical constants and model parameters. Every number is a physical input shared with the Python reference
# (eos/dd2_cold/specs.py and ddrmf.py; eos/dd2_hot/build_hot_env.py); the source of each value is noted.

const HBARC = 197.3269804              # MeV fm (CODATA 2018); part of the model definition
const HBARC3 = HBARC^3                 # MeV^3 fm^3: n [MeV^3] = n [fm^-3] * HBARC3
const M_ELECTRON = 0.51099895          # MeV (CODATA 2018)
const M_MUON = 105.6583755             # MeV (CODATA 2018)
const M_NEUTRON = 939.56536            # MeV (DD2 nucleon masses, Typel et al. 2010)
const M_PROTON = 938.27203             # MeV

# DD2: Typel, Roepke, Klaehn, Blaschke & Wolter, PRC 81, 015803 (2010), Tables II and III, Eqs. 75-77.
# Gamma_sigma,omega(x) = Gamma(nsat) a (1 + b (x + d)^2) / (1 + c (x + d)^2), Gamma_rho(x) = Gamma(nsat) exp(-a_rho (x - 1)),
# x = n / nsat. The phi meson (mass 1020 MeV) couples only to hyperons; it is carried for completeness (zero here).
const DD2 = (nsat = 0.149065,
             m_sigma = 546.212459, m_omega = 783.0, m_rho = 763.0, m_phi = 1020.0,
             Gamma_sigma = 10.686681, Gamma_omega = 13.342362, Gamma_rho = 3.626940,
             sigma_abcd = (1.357630, 0.634442, 1.005358, 0.575810),
             omega_abcd = (1.369718, 0.496475, 0.817753, 0.638452),
             a_rho = 0.518903)

# Units of the stellarcollapse.org HS(DD2) table (as used by build_hot_env.py and compare_hsdd2_h5.py).
const ATOMIC_MASS_G = 1.66053906660e-24     # g (m_u, CODATA 2018): n_B = rho / m_u
const ATOMIC_MASS_MEV = 931.49410242        # MeV (m_u c^2, CODATA 2018)
const NEUTRON_MASS_G = 1.67492749804e-24    # g (only for the alternative n_B convention in the HS(DD2) check)
const MEVFM3_IN_DYNCM2 = 1.602176634e33     # 1 MeV fm^-3 = 1.602176634e33 dyn cm^-2
const MEV_IN_ERG = 1.602176634e-6           # 1 MeV in erg

# Grids and recipe constants of the reference tables (same physical/bookkeeping inputs as the Python builders).
const N_CORE_FIRST = 0.04          # fm^-3: first core row (build_tables.py N_JOIN, build_hot.py N_JOIN)
const N_CORE_LAST = 1.25           # fm^-3: last core row of the hot tables (build_hot.py N_LAST) and of DD2_N_emu
const N_BRIDGE_ROWS = 2048         # interior rows of the first-law bridge
const N_BPS_MAX = 0.005728         # fm^-3: BPS rows used below the bridge
const HOT_GRID_POINTS = 1500       # log-uniform intervals of the hot core grid (build_hot.py default NPTS)
const COLD_GRID_STEP = 1e-4        # fm^-3: uniform cold core grid (build_tables.py dn)
const REFINE_Q = 2.0^0.25          # build_refined.py Q
const REFINE_DMIN = 1e-10          # build_refined.py DMIN
const REFINE_DNEAR = 2.5e-4        # build_refined.py DNEAR
