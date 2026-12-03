! Driver for the bulk-matter routine of Schneider et al.'s APR code (apreos, GPLv3), used only as an external check of
! hot_apr.py (Opus 5.5, 2026-12-03). Reads lines "n y T flag" (fm^-3, proton
! fraction, MeV; flag 0 = their phase rule, -1 = LDP, +1 = HDP); prints P, F, S, E (densities), mu_n, mu_p (relative to the
! neutron mass), Meff_n, Meff_p, phase.
program apr_bulk_driver
  use Kind_Types_Mod, only : DP, I4B
  use Skyrme_Coefficients_Mod
  use Physical_Constants_Mod
  use Global_Variables_Mod, only : LDP_ONLY
  use Skyrme_Bulk_Mod
  implicit none
  real(DP) :: nb, yp, T, n_n, n_p, n, y, delta, Meff_n, Meff_p, M_n, M_p, L_n, L_p
  real(DP) :: DM_n_Dn_n, DM_n_Dn_p, DM_p_Dn_n, DM_p_Dn_p, eta_n, eta_p, tau_n, tau_p, v_n, v_p, mu_n, mu_p
  real(DP) :: g1, g2, f1, f2, UAPR, DUAPR_Dn_n, DUAPR_Dn_p, P, F, S, E
  integer(I4B) :: flag, ios
  logical :: hd
  cp1 = 337.2d0; cp2 = -382.0d0; cp3 = 89.8d0; cp4 = 0.457d0; cp5 = -59.0d0; cp6 = -19.1d0; cp7 = 214.6d0
  cp8 = -384.0d0; cp9 = 6.4d0; cp10 = 69.0d0; cp11 = -33.0d0; cp12 = 0.35d0; cp13 = 0.0d0; cp14 = 0.0d0
  cp15 = 287.0d0; cp16 = -1.54d0; cp17 = 175.0d0; cp18 = -1.45d0; cp19 = 0.32d0; cp20 = 0.195d0; cp21 = 0.0d0
  Mass_n = neutron_mass_MeV; Mass_p = proton_mass_MeV; Neut_Prot_Mass_Diff = Mass_n - Mass_p
  LDP_ONLY = .false.
  write(*,'(a,3es24.16)') '# Mass_n Mass_p hbarc ', Mass_n, Mass_p, Hbarc
  do
    read(*,*,iostat=ios) nb, yp, T, flag
    if (ios /= 0) exit
    call SKYRME_BULK_PROPERTIES(log10(nb*(1.d0-yp)), log10(nb*yp), T, flag, &
      n_n,n_p,n,y,delta,Meff_n,Meff_p,M_n,M_p,L_n,L_p,DM_n_Dn_n,DM_n_Dn_p,DM_p_Dn_n,DM_p_Dn_p, &
      eta_n,eta_p,tau_n,tau_p,v_n,v_p,mu_n,mu_p,g1,g2,f1,f2,UAPR,DUAPR_Dn_n,DUAPR_Dn_p,P,F,S,E,hd)
    write(*,'(3es24.16,i3,8es24.16,l3)') nb, yp, T, flag, P, F, S, E, mu_n, mu_p, Meff_n, Meff_p, hd
  end do
end program apr_bulk_driver
