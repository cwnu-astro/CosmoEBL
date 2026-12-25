/**
 * What the legacy-fit window does with the model: the numbers it prints for a
 * point, and its "Do Nelder-Mead fit" button. Shared by the page's worker and
 * by scripts/ssc-prefit.ts, which runs the button at build time to find the
 * point the sliders start from.
 */
import { attenuate, intrinsicSed, PARAMETER_NAMES, sedLikelihood, sourceOf } from './engine.ts';
import type { LabData, ParameterName, Parameters, Rejection } from './engine.ts';
import { nelderMead } from './nelder-mead.ts';
import type { NelderMeadStatus } from './nelder-mead.ts';

/** What the page draws and prints for one point. */
export interface View {
  metrics:
    | { ok: true; logLikelihood: number; chiSquare: number; highEnergyChiSquare: number | null;
        reducedChiSquare: number | null; bic: number | null; logPosterior: number }
    | { ok: false; reason: Rejection | 'outside-prior' };
  /** nu F_nu on the drawn grid: after EBL absorption, and before it. Null when there is no model. */
  observed: number[] | null;
  intrinsic: number[] | null;
}

export interface FitResult {
  values: Parameters;
  /** -2 ln P where the fit started and where it ended. */
  objective0: number;
  objective: number;
  nfev: number;
  nit: number;
  status: NelderMeadStatus;
}

export interface Lab {
  view(p: Parameters, withCurve: boolean): View;
  /** One press of the fit button from `start`; `onProgress` sees the best point after each iteration. */
  fit(start: Parameters, onProgress?: (values: Parameters, nfev: number, nit: number) => void): FitResult;
}

export function createLab(data: LabData): Lab {
  const source = sourceOf(data);
  const bounds = {} as Record<ParameterName, { lower: number; upper: number }>;
  for (const p of data.parameters) bounds[p.name] = p;
  // Only the ten adjustable SED parameters count; the background stays fixed.
  const n = data.detections.flux.length;
  const dof = n - PARAMETER_NAMES.length;

  /**
   * The window's prior: every slider inside its range (inclusive), the
   * Lorentz factors ordered, r positive -- `in_prior_sed` -- plus the
   * normalised uniform prior on delta_comp, `log_prior_completeness`.
   */
  const logPrior = (p: Parameters): number => {
    for (const name of PARAMETER_NAMES) {
      const { lower, upper } = bounds[name];
      if (!(p[name] >= lower && p[name] <= upper)) return -Infinity;
    }
    if (p.r <= 0) return -Infinity;
    return -Math.log(bounds.delta_comp.upper - bounds.delta_comp.lower);
  };

  const view = (p: Parameters, withCurve: boolean): View => {
    const prior = logPrior(p);
    const evaluation = sedLikelihood(p, data, source);
    if (!evaluation.ok) return { metrics: evaluation, observed: null, intrinsic: null };
    const metrics: View['metrics'] = Number.isFinite(prior)
      ? {
          ok: true,
          logLikelihood: evaluation.logLikelihood,
          chiSquare: evaluation.chiSquare,
          highEnergyChiSquare: evaluation.highEnergyChiSquare,
          reducedChiSquare: dof > 0 ? evaluation.chiSquare / dof : null,
          bic: n > 0 ? PARAMETER_NAMES.length * Math.log(n) - 2 * evaluation.logLikelihood : null,
          logPosterior: evaluation.logLikelihood + prior,
        }
      : { ok: false, reason: 'outside-prior' };
    if (!withCurve) return { metrics, observed: null, intrinsic: null };
    const intrinsic = intrinsicSed(p, source, data.curve.energy_ev).total;
    const observed = attenuate(intrinsic, data.curve.tau, p.delta_comp);
    return { metrics, observed: Array.from(observed), intrinsic: Array.from(intrinsic) };
  };

  /**
   * The window's button: all ten parameters mapped to the unit cube,
   * minimising -2 ln P with the window's penalties for leaving the cube or
   * disordering the Lorentz factors, from wherever the sliders stand.
   */
  const fit: Lab['fit'] = (start, onProgress) => {
    const lower = PARAMETER_NAMES.map((name) => bounds[name].lower);
    const width = PARAMETER_NAMES.map((name) => bounds[name].upper - bounds[name].lower);
    const clip = (x: number, low: number, high: number) => Math.min(Math.max(x, low), high);
    const fromUnit = (u: ArrayLike<number>): Parameters => {
      const p = { ...start };
      PARAMETER_NAMES.forEach((name, i) => (p[name] = lower[i] + u[i] * width[i]));
      return p;
    };
    const objective = (u: Float64Array): number => {
      if (!u.every(Number.isFinite)) return 1.0e100;
      if (u.some((x) => x < 0 || x > 1)) {
        let penalty = 0;
        for (const x of u) penalty += Math.min(x, 0) ** 2 + Math.max(x - 1, 0) ** 2;
        return 1.0e80 * (1 + penalty);
      }
      const p = fromUnit(u);
      if (!(p.log10_gamma_min < p.log10_gamma_0 && p.log10_gamma_0 < p.log10_gamma_max)) {
        return (
          1.0e75 +
          1.0e6 * (Math.abs(p.log10_gamma_min - p.log10_gamma_0) + Math.abs(p.log10_gamma_0 - p.log10_gamma_max))
        );
      }
      if (1 + p.delta_comp <= 0) return 1.0e90;
      const metrics = view(p, false).metrics;
      const value = metrics.ok ? -2 * metrics.logPosterior : Infinity;
      return Number.isFinite(value) ? value : 1.0e90;
    };

    const x0 = PARAMETER_NAMES.map((name, i) => clip((start[name] - lower[i]) / width[i], 1.0e-6, 1 - 1.0e-6));
    const result = nelderMead(objective, x0, data.nelder_mead, (best, _value, nfev, nit) =>
      onProgress?.(fromUnit(best.map((x) => clip(x, 0, 1))), nfev, nit),
    );
    const best = result.x.map((x) => clip(x, 0, 1));
    return {
      values: fromUnit(best),
      objective0: objective(Float64Array.from(x0)),
      objective: objective(best),
      nfev: result.nfev,
      nit: result.nit,
      status: result.status,
    };
  };

  return { view, fit };
}
