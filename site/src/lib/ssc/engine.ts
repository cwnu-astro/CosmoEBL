/**
 * The one-zone synchrotron + SSC model and the SED likelihood, in the browser.
 *
 * A line-for-line port of what `cosmoebl.sed.intrinsic_sed` asks agnpy 0.5.1 to
 * compute (agnpy is BSD-3-Clause, (c) the agnpy developers): the synchrotron
 * emissivity with self-absorption (agnpy/synchrotron/synchrotron.py), the
 * self-Compton emissivity off those same photons
 * (agnpy/compton/synchrotron_self_compton.py, kernels.py), on agnpy's own
 * grids (200 Lorentz factors from gamma_min to gamma_max; 200 target
 * frequencies, 1e5-1e30 Hz) with numpy's trapezoid rule, and the
 * log-parabolic electron distribution of `cosmoebl.sed.electron`. The
 * likelihood is `cosmoebl.likelihood.SedLikelihood`.
 *
 * Nothing here is approximated or fitted to agnpy. What can differ is
 * rounding: JavaScript's Math.pow is not the C library's, so a grid point at
 * gamma_min or gamma_max can land a last bit either side of the distribution's
 * edge. tests/test_site.py measures the agreement against agnpy itself.
 *
 * The file is plain TypeScript with erasable types only, so Node runs it as it
 * stands (that test does) and Vite bundles it for the page's worker.
 */
import type { View } from './lab.ts';

// ---- constants: cgs, as astropy 8.0 (CODATA 2022) gives them to agnpy -------
const H = 6.62607015e-27; // erg s
const C = 29979245800.0; // cm s^-1
const M_E = 9.1093837139e-28; // g
const E_CHARGE = 4.803204712570263e-10; // statC
const SIGMA_T = 6.6524587051e-25; // cm^2
const MEC2 = 8.187105787968449e-7; // erg
const LAMBDA_C = 2.426310235380317e-10; // cm, h / (m_e c)
const HZ_PER_EV = 241798924208491.8;
/** Guards in `LogParabolicPowerLaw`, far below any physical Lorentz factor. */
const DISTRIBUTION_TINY = 1.0e-300;
const GAMMA_SIZE = 200;

// x of agnpy's R(x) is X_FACTOR * epsilon / (B gamma^2); the synchrotron power
// of one electron is POWER_FACTOR * B * R(x).
const X_FACTOR = (4 * Math.PI * M_E * M_E * C ** 3) / (3 * E_CHARGE * H);
const POWER_FACTOR = (Math.sqrt(3) * E_CHARGE ** 3) / H;
const SSA_FACTOR = -((LAMBDA_C / C) ** 3) / (8 * Math.PI * M_E);

/** numpy.logspace: 10 ** (start + i * step), the last point exactly 10 ** stop. */
function logspace(start: number, stop: number, num: number): Float64Array {
  const out = new Float64Array(num);
  const step = (stop - start) / (num - 1);
  for (let i = 0; i < num; i++) out[i] = 10 ** (i === num - 1 ? stop : i * step + start);
  return out;
}

/** agnpy.utils.math.nu_to_integrate: the synchrotron photons SSC scatters. */
const NU_TARGET = logspace(5, 30, 200);

// ---- parameters ---------------------------------------------------------------

export const SSC_PARAMETER_NAMES = [
  'log10_k',
  's',
  'r',
  'log10_gamma_0',
  'log10_gamma_min',
  'log10_gamma_max',
  'delta_D',
  'log10_B',
  'log10_R',
] as const;
export const PARAMETER_NAMES = [...SSC_PARAMETER_NAMES, 'delta_comp'] as const;
export type ParameterName = (typeof PARAMETER_NAMES)[number];
/** One point of the window: the nine SSC parameters and delta_comp, by name. */
export type Parameters = Record<ParameterName, number>;

/** What scripts/ssc_lab.py writes to public/lab/ssc.json. */
export interface LabData {
  model: 'PAge' | 'LCDM';
  /** Other fixed backgrounds, computed by the same package at build time. */
  alternatives?: LabData[];
  source: { name: string; redshift: number };
  background: { t0?: number; h0: number; q0?: number; omega_m?: number; luminosity_distance_cm: number };
  accuracy: string;
  synchrotron_self_absorption: boolean;
  detections: { energy_ev: number[]; flux: number[]; flux_error: number[]; tau: number[]; sigma_tau: number[] };
  upper_limits: { energy_ev: number[]; flux: number[] };
  curve: { energy_ev: number[]; tau: number[] };
  parameters: { name: ParameterName; lower: number; upper: number; init: number }[];
  /** Settings of one fit, and how many fits legacy-fit's prefit chains before the window opens. */
  nelder_mead: { maxiter: number; maxfev: number; adaptive: boolean; xatol: number; fatol: number; runs: number };
  /**
   * Where the sliders start: `runs` fits from `init`, and what the page draws
   * there, from scripts/ssc-prefit.ts. Absent if that did not run.
   */
  start?: { values: Parameters; passes: number; nfev: number; seconds: number; view: View };
}

/** Why a point has no model, in the words `SscParameters.validate` and `SedLikelihood` use. */
export type Rejection = 'non-finite' | 'gamma-order' | 'delta-comp' | 'non-positive-model';

/** `SscParameters.validate`: the combinations that are not a distribution at all. */
export function invalidReason(p: Parameters): Rejection | null {
  for (const name of PARAMETER_NAMES) if (!Number.isFinite(p[name])) return 'non-finite';
  if (p.delta_D <= 0) return 'non-finite';
  if (!(p.log10_gamma_min < p.log10_gamma_0 && p.log10_gamma_0 < p.log10_gamma_max)) return 'gamma-order';
  return null;
}

// ---- the electron distribution (cosmoebl.sed.electron) --------------------------

interface Electrons {
  gamma: Float64Array;
  /** Number of electrons per unit gamma in the whole blob, V_b n(gamma). */
  count: Float64Array;
  /** k gamma^2 d[n/gamma^2]/dgamma, the synchrotron self-absorption integrand. */
  ssa: Float64Array;
}

function electrons(p: Parameters, volume: number): Electrons {
  const k = 10 ** p.log10_k;
  const gamma0 = 10 ** p.log10_gamma_0;
  const gammaMin = 10 ** p.log10_gamma_min;
  const gammaMax = 10 ** p.log10_gamma_max;
  // agnpy's BrokenPowerLaw stores p2 = 1 + r and the class reads r back as
  // p2 - 1, which is not always r to the last bit.
  const curvature = 1 + p.r - 1;
  const gamma = logspace(Math.log10(gammaMin), Math.log10(gammaMax), GAMMA_SIZE);
  const count = new Float64Array(GAMMA_SIZE);
  const ssa = new Float64Array(GAMMA_SIZE);
  for (let i = 0; i < GAMMA_SIZE; i++) {
    const g = gamma[i];
    if (!(g >= gammaMin && g <= gammaMax)) continue;
    const below = g <= gamma0;
    const y = Math.max(Math.max(g, DISTRIBUTION_TINY) / gamma0, DISTRIBUTION_TINY);
    const logY = Math.log10(y);
    const shape = y ** (below ? -p.s : -(p.s + curvature * logY));
    count[i] = volume * (k * shape);
    const localIndex = below ? p.s : p.s + 2 * curvature * logY;
    ssa[i] = k * ((-(localIndex + 2) * shape) / Math.max(g, DISTRIBUTION_TINY));
  }
  return { gamma, count, ssa };
}

// ---- synchrotron (agnpy/synchrotron/synchrotron.py) -------------------------------

/** Eq. D7 of Aharonian et al. (2010): the angle-averaged synchrotron kernel. */
function kernelR(x: number): number {
  const x13 = x ** (1 / 3);
  const x23 = x ** (2 / 3);
  const x43 = x ** (4 / 3);
  return (
    (((1.808 * x13) / Math.sqrt(1 + 3.4 * x23)) * (1 + 2.21 * x23 + 0.347 * x43)) /
    (1 + 1.353 * x23 + 0.217 * x43) *
    Math.exp(-x)
  );
}

/** Eq. 7.122 of Dermer & Menon (2009): the self-absorbed fraction of a uniform sphere. */
function ssaAttenuation(tau: number): number {
  if (tau < 1e-3) return 1;
  const u = 0.5 + Math.exp(-tau) / tau - (1 - Math.exp(-tau)) / tau ** 2;
  return (3 * u) / tau;
}

interface Blob {
  electrons: Electrons;
  B: number;
  radius: number;
  delta: number;
  /** delta_D^4 / (4 pi d_L^2), the comoving-to-observed flux factor. */
  boost: number;
  /** (1 + z) / delta_D, observed to comoving photon energy. */
  shift: number;
  ssa: boolean;
}

/** nu F_nu of the synchrotron photons at comoving energies `epsilon`, erg cm^-2 s^-1. */
function synchrotronSed(blob: Blob, epsilon: Float64Array): Float64Array {
  const { gamma, count, ssa } = blob.electrons;
  const out = new Float64Array(epsilon.length);
  const powerScale = POWER_FACTOR * blob.B;
  const ssaScale = 2 * blob.radius * SSA_FACTOR;
  for (let j = 0; j < epsilon.length; j++) {
    const eps = epsilon[j];
    const xScale = (X_FACTOR * eps) / blob.B;
    let emission = 0;
    let absorption = 0;
    let previousE = 0;
    let previousA = 0;
    for (let i = 0; i < GAMMA_SIZE; i++) {
      const power = powerScale * kernelR(xScale / (gamma[i] * gamma[i]));
      const e = count[i] * power;
      const a = ssa[i] * power;
      if (i > 0) {
        const width = gamma[i] - gamma[i - 1];
        emission += (width * (previousE + e)) / 2;
        absorption += (width * (previousA + a)) / 2;
      }
      previousE = e;
      previousA = a;
    }
    let sed = blob.boost * eps * emission;
    if (blob.ssa) sed *= ssaAttenuation((ssaScale / (eps * eps)) * absorption);
    out[j] = sed;
  }
  return out;
}

// ---- self-Compton (agnpy/compton/synchrotron_self_compton.py, kernels.py) ------------

/** Eq. 6.75 of Dermer & Menon (2009), the isotropic Compton kernel F_c(q, Gamma_e). */
function isotropicKernel(gamma: number, epsilon: number, epsilonS: number): number {
  const gammaE = 4 * gamma * epsilon;
  const ratio = epsilonS / gamma;
  const q = ratio / (gammaE * (1 - ratio));
  if (!(1 / (4 * gamma * gamma) <= q && q <= 1)) return 0;
  // q >= 1 / (4 gamma^2) > 0 here, so agnpy's clipped log is the plain one.
  const gq = gammaE * q;
  return 2 * q * Math.log(q) + (1 + 2 * q) * (1 - q) + ((0.5 * gq * gq) / (1 + gq)) * (1 - q);
}

function comptonSed(blob: Blob, epsilonS: Float64Array, luminosityDistance: number): Float64Array {
  const { gamma, count } = blob.electrons;
  const nTarget = NU_TARGET.length;
  const epsilon = new Float64Array(nTarget);
  for (let j = 0; j < nTarget; j++) epsilon[j] = ((H * NU_TARGET[j]) / MEC2) * blob.shift;
  const target = synchrotronSed(blob, epsilon);

  // Blob.evaluate_u_ph_synch_diff, the 3/4 for averaging over the sphere
  // included, divided by epsilon^2 as the integrand wants it.
  const density = new Float64Array(nTarget);
  const uScale = (3 * luminosityDistance ** 2) / (C * blob.radius ** 2 * blob.delta ** 4);
  for (let j = 0; j < nTarget; j++) {
    density[j] = (((uScale * target[j]) / epsilon[j]) * 0.75) / (epsilon[j] * epsilon[j]);
  }
  const weight = new Float64Array(GAMMA_SIZE);
  for (let i = 0; i < GAMMA_SIZE; i++) weight[i] = count[i] / (gamma[i] * gamma[i]);

  const out = new Float64Array(epsilonS.length);
  const overGamma = new Float64Array(nTarget);
  for (let s = 0; s < epsilonS.length; s++) {
    const es = epsilonS[s];
    for (let j = 0; j < nTarget; j++) {
      const eps = epsilon[j];
      let sum = 0;
      let previous = 0;
      for (let i = 0; i < GAMMA_SIZE; i++) {
        // The kernel is exactly zero once the scattered photon would carry
        // the electron's whole energy, so the logarithm is skipped there; the
        // product is still formed, so a non-finite density spreads as in numpy.
        const kernel = es < gamma[i] ? isotropicKernel(gamma[i], eps, es) : 0;
        const f = density[j] * weight[i] * kernel;
        if (i > 0) sum += ((gamma[i] - gamma[i - 1]) * (previous + f)) / 2;
        previous = f;
      }
      overGamma[j] = sum;
    }
    let integral = 0;
    for (let j = 1; j < nTarget; j++) integral += ((epsilon[j] - epsilon[j - 1]) * (overGamma[j - 1] + overGamma[j])) / 2;
    out[s] = blob.boost * (0.75 * C * SIGMA_T * es * es * integral);
  }
  return out;
}

// ---- the model -----------------------------------------------------------------------

export interface Source {
  redshift: number;
  luminosityDistanceCm: number;
  ssa: boolean;
}

export interface Intrinsic {
  total: Float64Array;
  synchrotron: Float64Array;
  compton: Float64Array;
}

/**
 * `cosmoebl.sed.intrinsic_sed`: nu F_nu in erg cm^-2 s^-1 before any
 * extragalactic absorption, at observed energies in eV. The caller checks
 * `invalidReason` first; this does not.
 */
export function intrinsicSed(p: Parameters, source: Source, energyEv: ArrayLike<number>): Intrinsic {
  const radius = 10 ** p.log10_R;
  const blob: Blob = {
    electrons: electrons(p, ((4 / 3) * Math.PI * radius ** 3)),
    B: 10 ** p.log10_B,
    radius,
    delta: p.delta_D,
    boost: p.delta_D ** 4 / (4 * Math.PI * source.luminosityDistanceCm ** 2),
    shift: (1 + source.redshift) / p.delta_D,
    ssa: source.ssa,
  };
  const epsilon = new Float64Array(energyEv.length);
  for (let s = 0; s < energyEv.length; s++) epsilon[s] = ((H * (energyEv[s] * HZ_PER_EV)) / MEC2) * blob.shift;
  const synchrotron = synchrotronSed(blob, epsilon);
  const compton = comptonSed(blob, epsilon, source.luminosityDistanceCm);
  const total = new Float64Array(epsilon.length);
  for (let s = 0; s < total.length; s++) total[s] = synchrotron[s] + compton[s];
  return { total, synchrotron, compton };
}

/** `apply_attenuation`: exp(-(1 + delta_comp) tau). */
export function attenuate(intrinsic: ArrayLike<number>, tau: ArrayLike<number>, deltaComp: number): Float64Array {
  const amplitude = 1 + deltaComp;
  const out = new Float64Array(intrinsic.length);
  for (let i = 0; i < out.length; i++) out[i] = intrinsic[i] * Math.exp(-amplitude * tau[i]);
  return out;
}

// ---- the likelihood (cosmoebl.likelihood.SedLikelihood) --------------------------------

export type Evaluation =
  | { ok: true; logLikelihood: number; chiSquare: number; highEnergyChiSquare: number | null; model: Float64Array }
  | { ok: false; reason: Rejection };

/**
 * Gaussian in flux, the S21 opacity uncertainty carried in the variance:
 * s_i^2 = sigma_i^2 + (F_model,i (1 + delta_comp) sigma_tau,i)^2 and
 * ln L = -0.5 sum[(F_i - F_model,i)^2 / s_i^2 + ln(2 pi s_i^2)].
 */
export function sedLikelihood(p: Parameters, data: LabData, source: Source): Evaluation {
  const invalid = invalidReason(p);
  if (invalid) return { ok: false, reason: invalid };
  if (p.delta_comp <= -1) return { ok: false, reason: 'delta-comp' };
  const d = data.detections;
  const intrinsic = intrinsicSed(p, source, d.energy_ev).total;
  const model = attenuate(intrinsic, d.tau, p.delta_comp);
  const amplitude = Math.abs(1 + p.delta_comp);
  let chiSquare = 0;
  let highEnergyChiSquare: number | null = null;
  let normalisation = 0;
  for (let i = 0; i < model.length; i++) {
    if (!Number.isFinite(model[i]) || model[i] <= 0) return { ok: false, reason: 'non-positive-model' };
    const variance = Math.max(d.flux_error[i] ** 2 + (model[i] * amplitude * d.sigma_tau[i]) ** 2, 1.0e-60);
    const residual = (d.flux[i] - model[i]) ** 2 / variance;
    chiSquare += residual;
    // The desktop window uses the sampling variance, including S21 errors,
    // and a strict E > 10 GeV cut. Upper limits are not detections.
    if (d.energy_ev[i] > 1.0e10) highEnergyChiSquare = (highEnergyChiSquare ?? 0) + residual;
    normalisation += Math.log(2 * Math.PI * variance);
  }
  const logLikelihood = -0.5 * (chiSquare + normalisation);
  if (!Number.isFinite(logLikelihood)) return { ok: false, reason: 'non-positive-model' };
  return { ok: true, logLikelihood, chiSquare, highEnergyChiSquare, model };
}

export function sourceOf(data: LabData): Source {
  return {
    redshift: data.source.redshift,
    luminosityDistanceCm: data.background.luminosity_distance_cm,
    ssa: data.synchrotron_self_absorption,
  };
}
