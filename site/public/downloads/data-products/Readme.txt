======================================================================================================================
Title: CosmoEBL: Self-Consistent Joint Modeling of Cosmological Distances, BL Lac SEDs, and EBL Absorption
======================================================================================================================
Authors: Yunchuan Xiang, Hui Li, Hao Chen, Ningfeng Zhang, and Haotian Zhang
======================================================================================================================

The main content of the article is as follows:
To investigate cosmological constraints and extragalactic background light (EBL) absorption, we developed a joint PAge+Syn+SSC+EBL framework for 332 Fermi BL Lac objects at z > 1.4, incorporating H(z), Type Ia supernova, and quasar observations. Two fitting schemes were considered: S1 fixes the cosmological and supernova/quasar parameters and fits 10 source-model parameters, whereas S2 jointly varies all 18 parameters. The analysis examines the effects of cosmological distance uncertainties on jet properties and tests the effective EBL absorption through spectral energy distribution (SED) modeling and high-energy residual comparisons.

======================================================================================================================

The content of the uploaded shared file is described as follows:

high-red-shift-332.xlsx: This file contains the source names, associated objects, adopted redshifts, and redshift references for 332 BL Lac objects at z > 1.4.

table4.xlsx: This file contains the S1 Syn+SSC and EBL parameters, derived jet physical quantities, and SED fit statistics for 332 sources, corresponding to Table 4.

table5.xlsx: This file contains the S2 PAge, supernova, quasar, Syn+SSC, and EBL parameters, derived jet physical quantities, and SED fit statistics for 332 sources, corresponding to Table 5.

best_fit_sed_images.zip: This compressed file contains 332 S2 SED fitting images, showing the observed data, PAge+SED+EBL model spectra.

SED_free_vs_fixed.pdf: This file contains SED comparisons for 27 representative sources in the S1 framework. The left panels show fits with delta_comp fixed at 0, and the right panels show fits with delta_comp free.

Fit_Comparison_above_10GeV.xlsx: This file contains the high-energy residual chi-square values at observed energies E > 10 GeV for fixed and free delta_comp fits in the S1 framework, together with their differences. It includes 328 sources.

==============================================================================
Explanation of Keywords from All Tables in the Article
==============================================================================
Table 4 (Keywords of table4.xlsx)
==============================================================================

Column                              Unit               Description
----------------------------------- ------------------ ------------------------------------------------------------------
Source_Name                         -                  Source name in FL16Y
log10_k                             cm^-3              Base-10 logarithm of the electron normalization k in cm^-3
s                                   -                  Low-energy index of the LPPL electron distribution
r                                   -                  High-energy curvature parameter of the LPPL electron distribution
log10_gamma_0                       -                  Base-10 logarithm of the electron break Lorentz factor
log10_gamma_min                     -                  Base-10 logarithm of the minimum electron Lorentz factor
log10_gamma_max                     -                  Base-10 logarithm of the maximum electron Lorentz factor
delta_D                             -                  Doppler factor
log10_B                             G                  Base-10 logarithm of the magnetic field strength B in G
log10_R                             cm                 Base-10 logarithm of the emission-region radius R_b in cm
delta_comp                          -                  Residual EBL optical-depth normalization correction; A_comp = 1 + delta_comp
U_B                                 erg cm^-3          Magnetic energy density
U_e                                 erg cm^-3          Electron energy density
U_e_over_U_B                        -                  Ratio of electron to magnetic energy density
n_e_total                           cm^-3              Total electron number density
U_p                                 erg cm^-3          Cold-proton energy density, assuming one proton per radiating electron
P_B                                 erg s^-1           One-sided jet power carried by the magnetic field
P_e                                 erg s^-1           One-sided jet power carried by electrons
P_p                                 erg s^-1           One-sided jet power carried by cold protons
P_jet                               erg s^-1           Total one-sided jet power, P_B + P_e + P_p
N_data                              -                  Number of valid measurements used in the SED likelihood
degrees_of_freedom                  -                  SED degrees of freedom stored in the file, N_data - 10
chi_square_MAP                      -                  Full-band SED residual chi-square at the maximum a posteriori (MAP) point
reduced_chi_square_MAP              -                  chi_square_MAP divided by degrees_of_freedom
AIC_MAP                             -                  SED Akaike information criterion at the MAP point, using k = 10
BIC_MAP                             -                  SED Bayesian information criterion at the MAP point, using k = 10

==============================================================================
Table 5 (Keywords of table5.xlsx)
==============================================================================

Column                              Unit               Description
----------------------------------- ------------------ ------------------------------------------------------------------
Source_Name                         -                  Source name in FL16Y
t0                                  Gyr                Age of the Universe
H0                                  km s^-1 Mpc^-1     Hubble constant
q0                                  -                  Present-day deceleration parameter
MB                                  mag                Type Ia supernova absolute B-band magnitude
delta                               -                  Intrinsic scatter of the quasar logarithmic luminosity relation (delta_QSO)
beta                                -                  Intercept of the quasar logarithmic luminosity relation
gamma                               -                  Slope of the quasar logarithmic luminosity relation
alpha                               -                  Redshift-evolution coefficient of the quasar luminosity relation
log10_k                             cm^-3              Base-10 logarithm of the electron normalization k in cm^-3
s                                   -                  Low-energy index of the LPPL electron distribution
r                                   -                  High-energy curvature parameter of the LPPL electron distribution
log10_gamma_0                       -                  Base-10 logarithm of the electron break Lorentz factor
log10_gamma_min                     -                  Base-10 logarithm of the minimum electron Lorentz factor
log10_gamma_max                     -                  Base-10 logarithm of the maximum electron Lorentz factor
delta_D                             -                  Doppler factor
log10_B                             G                  Base-10 logarithm of the magnetic field strength B in G
log10_R                             cm                 Base-10 logarithm of the emission-region radius R_b in cm
delta_comp                          -                  Residual EBL optical-depth normalization correction; A_comp = 1 + delta_comp
U_B                                 erg cm^-3          Magnetic energy density
U_e                                 erg cm^-3          Electron energy density
U_e_over_U_B                        -                  Ratio of electron to magnetic energy density
n_e_total                           cm^-3              Total electron number density
U_p                                 erg cm^-3          Cold-proton energy density, assuming one proton per radiating electron
P_B                                 erg s^-1           One-sided jet power carried by the magnetic field
P_e                                 erg s^-1           One-sided jet power carried by electrons
P_p                                 erg s^-1           One-sided jet power carried by cold protons
P_jet                               erg s^-1           Total one-sided jet power, P_B + P_e + P_p
N_data                              -                  Number of valid measurements used in the SED likelihood
degrees_of_freedom                  -                  SED degrees of freedom stored in the file, N_data - 10
chi_square_MAP                      -                  Full-band SED residual chi-square at the maximum a posteriori (MAP) point
reduced_chi_square_MAP              -                  chi_square_MAP divided by degrees_of_freedom
AIC_MAP                             -                  SED Akaike information criterion at the MAP point, using k = 10
BIC_MAP                             -                  SED Bayesian information criterion at the MAP point, using k = 10

==============================================================================
Keywords of high-red-shift-332.xlsx
==============================================================================

Column                              Unit               Description
----------------------------------- ------------------ ------------------------------------------------------------------
Source_Name                         -                  Source name in FL16Y
ASSOC1                              -                  Name of the associated object
Best_Redshift                       -                  Adopted redshift
Best_Catalog_Reference_Code         -                  Reference or catalog identifier for the adopted redshift
Redshift_Source_Database            -                  Database or platform providing the redshift

==============================================================================
Keywords of Fit_Comparison_above_10GeV.xlsx
==============================================================================

Column                              Unit               Description
----------------------------------- ------------------ ------------------------------------------------------------------
Source_Name                         -                  Source name in FL16Y
chi2_HE_gt10GeV_delta_comp_0        -                  Residual chi-square at E > 10 GeV with delta_comp fixed at 0
chi2_HE_gt10GeV_delta_comp_free     -                  Residual chi-square at E > 10 GeV with delta_comp free
Delta_chi2_HE                       -                  Fixed-fit chi-square minus free-fit chi-square

==============================================================================

If you have any questions, please contact xiang_yunchuan@yeah.net
