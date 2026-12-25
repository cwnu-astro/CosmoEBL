/* Web Worker: runs the real cosmoebl opacity chain in the browser.
 *
 * Pyodide (CPython compiled to WebAssembly) plus numpy and scipy come from
 * jsDelivr; the cosmoebl wheel and the calculation module (lab/opacity_lab.py,
 * the same file scripts/prebuild.py ran at build time) come from this site.
 * Nothing here is a re-implementation: the Python that runs is the engine of
 * the cosmoebl package, at its own accuracy profiles. It lives in a worker so
 * an integral of several seconds never freezes the page.
 *
 * Loaded as an ES-module worker (`new Worker(url, { type: 'module' })`): the
 * classic `importScripts` of pyodide.js from the CDN is refused by Chromium,
 * the module build loads fine. The import happens inside init(), not at the
 * top level: a top-level await would delay installing `onmessage`, and the
 * 'init' message the page posts right after constructing the worker would be
 * lost.
 */

const PYODIDE_VERSION = '314.0.6';
const INDEX_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

let pyodide = null;
const post = (message) => self.postMessage(message);

/**
 * Every failure is reported with the stage it happened in, because the page
 * tells the visitor different things: the runtime and the packages come from
 * a public CDN that their network, an extension or the CDN itself may stop,
 * the wheel and the module come from this site, and a compute error is the
 * physics refusing the parameters.
 */
async function init(wheelUrl, moduleUrl) {
  let stage = 'runtime';
  try {
    post({ type: 'status', stage });
    const { loadPyodide } = await import(`${INDEX_URL}pyodide.mjs`);
    pyodide = await loadPyodide({ indexURL: INDEX_URL });
    stage = 'packages';
    post({ type: 'status', stage });
    await pyodide.loadPackage(['numpy', 'scipy', 'micropip']);
    stage = 'wheel';
    post({ type: 'status', stage });
    const micropip = pyodide.pyimport('micropip');
    await micropip.install(wheelUrl);
    micropip.destroy();
    stage = 'module';
    const response = await fetch(moduleUrl);
    if (!response.ok) throw new Error(`cannot load ${moduleUrl} (${response.status})`);
    pyodide.runPython(await response.text());
    const versions = pyodide.runPython('versions()');
    post({ type: 'ready', versions: JSON.parse(versions) });
  } catch (error) {
    pyodide = null;
    post({ type: 'error', stage, message: String(error?.message ?? error) });
  }
}

function compute(id, params) {
  const fn = pyodide.globals.get('compute');
  try {
    const out = fn(JSON.stringify(params));
    post({ type: 'result', id, data: JSON.parse(out) });
  } finally {
    fn.destroy();
  }
}

self.onmessage = async (event) => {
  const message = event.data;
  if (message.type === 'init') {
    await init(message.wheelUrl, message.moduleUrl);
    return;
  }
  if (message.type === 'compute') {
    try {
      if (!pyodide) throw new Error('engine not loaded');
      compute(message.id, message.params);
    } catch (error) {
      post({ type: 'error', id: message.id, stage: 'compute', message: String(error?.message ?? error) });
    }
  }
};
