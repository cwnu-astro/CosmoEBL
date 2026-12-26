// Where the home page's SED lab starts: legacy-fit's window opens on the result
// of its prefit, so the lab opens on `runs` presses of its own fit button from
// the start values in the packaged priors_legacy.yaml, with the page's own code.
// Adds `start`, the point and its curve, to public/lab/ssc.json, which
// scripts/prebuild.py has just written. About 35 s a pass (measured 2026-10-09, Node 22.20); a pass is
// deterministic, so every build lands on the same point.
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createLab } from '../src/lib/ssc/lab.ts';
import type { LabData, Parameters } from '../src/lib/ssc/engine.ts';

const file = fileURLToPath(new URL('../public/lab/ssc.json', import.meta.url));
const bundle = JSON.parse(readFileSync(file, 'utf8')) as LabData;
for (const data of [bundle, ...(bundle.alternatives ?? [])]) {
  const lab = createLab(data);

  const started = performance.now();
  let values = Object.fromEntries(data.parameters.map((p) => [p.name, p.init])) as Parameters;
  let nfev = 0;
  for (let pass = 1; pass <= data.nelder_mead.runs; pass++) {
    const result = lab.fit(values);
    values = result.values;
    nfev += result.nfev;
    console.log(
      `prebuild: SED lab prefit pass ${pass}: -2 ln P ${result.objective0.toFixed(2)} -> ${result.objective.toFixed(2)} ` +
        `(${result.status}, ${result.nfev} evaluations)`,
    );
  }
  const seconds = (performance.now() - started) / 1000;
  // With what the page draws there, so the first paint needs no worker.
  data.start = { values, passes: data.nelder_mead.runs, nfev, seconds, view: lab.view(values, true) };
  console.log(`prebuild: ${data.model} SED lab start point in ${seconds.toFixed(1)} s`);
}
writeFileSync(file, JSON.stringify(bundle), 'utf8');
