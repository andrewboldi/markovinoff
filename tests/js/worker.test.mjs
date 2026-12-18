/* The worker the page runs the engine in (src/markovinoff/static/engine/worker.js): what the page hears back when
   the work fails. A reason meant for the person carries no stack, so the page shows it without logging an error. */
import assert from "node:assert/strict";
import { test } from "node:test";

function ask(request) {
  const w = new Worker(new URL("../../src/markovinoff/static/engine/worker.js", import.meta.url), { type: "module" });
  return new Promise((resolve, reject) => {
    const heard = [];
    w.onmessage = ({ data }) => { heard.push(data); if (data.type !== "progress") { w.terminate(); resolve(heard); } };
    w.onerror = (e) => { w.terminate(); reject(e); };
    w.postMessage(request);
  });
}

test("a sound too short to use comes back as a reason for the person, with no stack to log", async () => {
  const heard = await ask({ mono: new Float32Array(11025), rate: 22050, total: 0.5 });
  assert.deepEqual(heard.at(-1), { type: "error", message: "This video's sound is too short to work with.", detail: null });
});

test("an unexpected failure comes back with no reason to show and its stack to log", async () => {
  const heard = await ask({ mono: null, rate: 22050, total: 30 });
  const last = heard.at(-1);
  assert.equal(last.type, "error");
  assert.equal(last.message, null);
  assert.match(last.detail, /TypeError/);
});
