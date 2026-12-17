/* For tests/test_browser_engine.py: run parts of the browser engine on a request (a JSON file named on the command
   line) and print the answers as JSON, for comparison with librosa and the Python engine. */
import fs from "node:fs";
import process from "node:process";
import * as E from "../../src/markovinoff/static/engine/engine.js";
import { melBank } from "../../src/markovinoff/static/engine/dsp.js";

const req = JSON.parse(fs.readFileSync(process.argv[2], "utf8")), out = {};
if (req.mono) {
  const b = fs.readFileSync(req.mono), y = new Float32Array(b.buffer, b.byteOffset, b.length / 4);
  out.strength = Array.from(E.onsetStrength(y, req.sr));
  const on = E.onsetFrames(y, req.sr);
  out.onsets = on;
  out.attacks = Array.from(E.attackTimes(y, on, req.sr));
}
if (req.peaks) out.peaks = req.peaks.map((p) => E.peakPick(p.x, p.pre_max, p.post_max, p.pre_avg, p.post_avg, p.delta, p.wait));
if (req.mel) {
  const nb = 1 + (req.mel.n_fft >> 1);
  out.mel = melBank(req.mel.sr, req.mel.n_fft).map(({ lo, w }) => {
    const row = new Array(nb).fill(0);
    w.forEach((v, k) => { row[lo + k] = v; });
    return row;
  });
}
if (req.cost) {
  const F = Float32Array.from(req.cost.F.flat()), C = E.windowCost({ F, frames: req.cost.F.length, bins: req.cost.F[0].length }, req.cost.on);
  out.cost = Array.from(C, (v) => (Number.isFinite(v) ? v : null));
}
process.stdout.write(JSON.stringify(out));
