"""Cosmology-consistent extragalactic background light and gamma-gamma opacity.

CosmoEBL has five technical modules for jointly modelling cosmological distances,
blazar emission and EBL absorption. Supporting modules handle data and run management.

1. [`cosmoebl.cosmology`](/api/cosmoebl/cosmology/): provides PAge and flat ΛCDM backgrounds
   through a common interface, computing the expansion rate, cosmological
   distances and comoving volumes.
2. [`cosmoebl.sed`](/api/cosmoebl/sed/): defines the LPPL electron distribution,
   computes one-zone synchrotron and SSC emission, applies EBL attenuation,
   and derives energy densities and jet powers.
3. [`cosmoebl.ebl`](/api/cosmoebl/ebl/): recalibrates the S21 luminosity density
   to the chosen cosmology, computes the EBL photon field and gamma-gamma
   optical depth, propagates uncertainties, and provides an opacity emulator.
4. [`cosmoebl.inference`](/api/cosmoebl/inference/): manages parameter priors,
   runs MCMC sampling and checks convergence. Parameter tables are produced only
   after the chain passes these checks.
5. [`cosmoebl.likelihood`](/api/cosmoebl/likelihood/): compares models with
   H(z), supernova, quasar and SED observations, combining the selected
   datasets into a joint likelihood.
6. **Other modules:** provide shared constants, reference data, data access,
   compatibility with the reference analysis and run management.

   - [`cosmoebl.constants`](/api/cosmoebl/constants/): physical constants and
     unit conversions.
   - [`cosmoebl.data`](/api/cosmoebl/data/): packaged S21 reference tables.
   - [`cosmoebl.io`](/api/cosmoebl/io/): data downloads, reference-table loading
     and verification, and run provenance.
   - [`cosmoebl.legacy_compat`](/api/cosmoebl/legacy_compat/): configuration,
     initialisation and execution for PAge (18 parameters) or LCDM (17 parameters).
     Select `model: LCDM` in YAML or `LegacyFitConfig(model="LCDM")` in Python;
     see the [configuration guide](/configuration/#configuration).
   - [`cosmoebl.pipeline`](/api/cosmoebl/pipeline/): command-line entry points,
     single-source fitting and batch scheduling.

Developed at the School of Physics and Astronomy, China West Normal University
(CWNU), Nanchong, Sichuan, China.  https://github.com/cwnu-astro
"""

__version__ = "0.1.0"
"""Package version string."""

__all__ = ["__version__"]
