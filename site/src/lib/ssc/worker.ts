/**
 * The SED lab's worker: every model evaluation and the Nelder-Mead fit run
 * here (src/lib/ssc/lab.ts), so dragging a slider never blocks the page.
 *
 * A fit runs to the end synchronously; the page stops one by terminating this
 * worker and starting another, keeping the last progress it was sent.
 */
import { createLab } from './lab.ts';
import type { FitResult, Lab, View } from './lab.ts';
import type { LabData, Parameters } from './engine.ts';

export type WorkerRequest =
  | { type: 'init'; data: LabData }
  | { type: 'evaluate'; id: number; values: Parameters }
  | { type: 'fit'; id: number; values: Parameters };

export type WorkerReply =
  | { type: 'evaluation'; id: number; values: Parameters; view: View }
  | { type: 'progress'; id: number; values: Parameters; view: View; nfev: number }
  | ({ type: 'fitted'; id: number; view: View; seconds: number } & FitResult);

// The worker global, typed by hand: the webworker lib cannot share a program with the DOM one.
const scope = globalThis as unknown as {
  postMessage(message: WorkerReply): void;
  onmessage: ((event: MessageEvent<WorkerRequest>) => void) | null;
};

/** How often a running fit shows where it is. */
const PROGRESS_MS = 300;

let lab: Lab;

scope.onmessage = (event) => {
  const message = event.data;
  if (message.type === 'init') {
    lab = createLab(message.data);
  } else if (message.type === 'evaluate') {
    scope.postMessage({ type: 'evaluation', id: message.id, values: message.values, view: lab.view(message.values, true) });
  } else {
    const { id } = message;
    const started = performance.now();
    let lastPost = started;
    const result = lab.fit(message.values, (values, nfev) => {
      if (performance.now() - lastPost < PROGRESS_MS) return;
      scope.postMessage({ type: 'progress', id, values, view: lab.view(values, true), nfev });
      lastPost = performance.now();
    });
    const seconds = (performance.now() - started) / 1000;
    scope.postMessage({ type: 'fitted', id, view: lab.view(result.values, true), seconds, ...result });
  }
};
