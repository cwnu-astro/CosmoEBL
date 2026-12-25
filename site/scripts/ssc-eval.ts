// Runs the home-page SED lab's model outside the browser, for tests/test_site.py:
// reads {"data": <public/lab/ssc.json>, "points": [<parameters>...]} on stdin and
// writes, per point, the intrinsic SED at the detections and on the drawn curve,
// the likelihood, and how long the calls took. Node 22.18+ runs it as it stands.
import { intrinsicSed, sedLikelihood, sourceOf } from '../src/lib/ssc/engine.ts';
import type { LabData, Parameters } from '../src/lib/ssc/engine.ts';
import { createLab } from '../src/lib/ssc/lab.ts';

const chunks: Buffer[] = [];
for await (const chunk of process.stdin) chunks.push(chunk as Buffer);
const { data, points } = JSON.parse(Buffer.concat(chunks).toString('utf8')) as { data: LabData; points: Parameters[] };
const source = sourceOf(data);
const lab = createLab(data);

const results = points.map((point) => {
  let started = performance.now();
  const evaluation = sedLikelihood(point, data, source);
  const msLikelihood = performance.now() - started;
  started = performance.now();
  const curve = intrinsicSed(point, source, data.curve.energy_ev).total;
  const msCurve = performance.now() - started;
  return {
    detections: Array.from(intrinsicSed(point, source, data.detections.energy_ev).total),
    curve: Array.from(curve),
    metrics: lab.view(point, false).metrics,
    likelihood: evaluation.ok
      ? { ok: true, log_likelihood: evaluation.logLikelihood, chi_square: evaluation.chiSquare }
      : { ok: false, reason: evaluation.reason },
    ms_likelihood: msLikelihood,
    ms_curve: msCurve,
  };
});
process.stdout.write(JSON.stringify(results));
