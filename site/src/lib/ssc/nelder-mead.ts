/**
 * scipy.optimize.minimize(method="Nelder-Mead"), ported step for step from
 * scipy's `_minimize_neldermead` (BSD-3-Clause, (c) the SciPy developers):
 * the same initial simplex (5% along each axis, 0.00025 for a zero
 * coordinate), the same reflection/expansion/contraction/shrink order, the
 * adaptive coefficients of Gao & Han (2012), and the same stopping test --
 * every vertex within `xatol` of the best AND every value within `fatol` of
 * it, or the evaluation or iteration budget spent. No bounds: the window's
 * objective penalises leaving the unit cube itself.
 *
 * The one known difference: numpy's argsort is not stable, this sort is, so
 * two vertices with exactly equal values may be ordered differently.
 */

export interface NelderMeadOptions {
  maxiter: number;
  maxfev: number;
  adaptive: boolean;
  xatol: number;
  fatol: number;
}

/** scipy's outcomes: converged (`success`), or which budget ran out. */
export type NelderMeadStatus = 'converged' | 'maxfev' | 'maxiter';

export interface NelderMeadResult {
  x: Float64Array;
  fun: number;
  nfev: number;
  nit: number;
  status: NelderMeadStatus;
}

/** Called after every iteration with the current best vertex, which the callee must not keep. */
export type IterationCallback = (best: Float64Array, value: number, nfev: number, nit: number) => void;

/** Thrown inside the loop when the next call would exceed `maxfev`, as scipy's wrapper does. */
const BUDGET_SPENT = Symbol('maxfev');

export function nelderMead(
  objective: (x: Float64Array) => number,
  x0: ArrayLike<number>,
  options: NelderMeadOptions,
  onIteration?: IterationCallback,
): NelderMeadResult {
  const n = x0.length;
  const [rho, chi, psi, sigma] = options.adaptive
    ? [1, 1 + 2 / n, 0.75 - 1 / (2 * n), 1 - 1 / n]
    : [1, 2, 0.5, 0.5];

  let nfev = 0;
  const f = (x: Float64Array): number => {
    if (nfev >= options.maxfev) throw BUDGET_SPENT;
    nfev += 1;
    return objective(x);
  };

  let sim: Float64Array[] = [Float64Array.from(x0)];
  for (let k = 0; k < n; k++) {
    const y = Float64Array.from(x0);
    y[k] = y[k] !== 0 ? (1 + 0.05) * y[k] : 0.00025;
    sim.push(y);
  }
  let fsim = new Float64Array(n + 1).fill(Infinity);

  const sort = () => {
    const order = Array.from(fsim.keys()).sort((a, b) => fsim[a] - fsim[b] || 0);
    sim = order.map((i) => sim[i]);
    fsim = Float64Array.from(order, (i) => fsim[i]);
  };
  /** (1 + t) xbar - t x, the line through the centroid every move lies on. */
  const along = (xbar: Float64Array, x: Float64Array, t: number) => {
    const out = new Float64Array(n);
    for (let d = 0; d < n; d++) out[d] = (1 + t) * xbar[d] - t * x[d];
    return out;
  };

  try {
    for (let k = 0; k <= n; k++) fsim[k] = f(sim[k]);
  } catch (error) {
    if (error !== BUDGET_SPENT) throw error;
  } finally {
    sort();
  }

  let iterations = 1;
  while (nfev < options.maxfev && iterations < options.maxiter) {
    try {
      let xSpread = 0;
      let fSpread = 0;
      for (let j = 1; j <= n; j++) {
        for (let d = 0; d < n; d++) xSpread = Math.max(xSpread, Math.abs(sim[j][d] - sim[0][d]));
        fSpread = Math.max(fSpread, Math.abs(fsim[0] - fsim[j]));
      }
      if (xSpread <= options.xatol && fSpread <= options.fatol) break;

      const xbar = new Float64Array(n);
      for (let j = 0; j < n; j++) for (let d = 0; d < n; d++) xbar[d] += sim[j][d];
      for (let d = 0; d < n; d++) xbar[d] /= n;
      const worst = sim[n];

      const xr = along(xbar, worst, rho);
      const fxr = f(xr);
      let shrink = false;
      if (fxr < fsim[0]) {
        const xe = along(xbar, worst, rho * chi);
        const fxe = f(xe);
        if (fxe < fxr) {
          sim[n] = xe;
          fsim[n] = fxe;
        } else {
          sim[n] = xr;
          fsim[n] = fxr;
        }
      } else if (fxr < fsim[n - 1]) {
        sim[n] = xr;
        fsim[n] = fxr;
      } else if (fxr < fsim[n]) {
        // Outside contraction.
        const xc = along(xbar, worst, psi * rho);
        const fxc = f(xc);
        if (fxc <= fxr) {
          sim[n] = xc;
          fsim[n] = fxc;
        } else shrink = true;
      } else {
        // Inside contraction: (1 - psi) xbar + psi worst.
        const xcc = along(xbar, worst, -psi);
        const fxcc = f(xcc);
        if (fxcc < fsim[n]) {
          sim[n] = xcc;
          fsim[n] = fxcc;
        } else shrink = true;
      }
      if (shrink) {
        for (let j = 1; j <= n; j++) {
          const moved = new Float64Array(n);
          for (let d = 0; d < n; d++) moved[d] = sim[0][d] + sigma * (sim[j][d] - sim[0][d]);
          sim[j] = moved;
          fsim[j] = f(moved);
        }
      }
      iterations += 1;
    } catch (error) {
      if (error !== BUDGET_SPENT) throw error;
    } finally {
      sort();
      onIteration?.(sim[0], fsim[0], nfev, iterations);
    }
  }

  const status: NelderMeadStatus =
    nfev >= options.maxfev ? 'maxfev' : iterations >= options.maxiter ? 'maxiter' : 'converged';
  return { x: Float64Array.from(sim[0]), fun: fsim[0], nfev, nit: iterations, status };
}
