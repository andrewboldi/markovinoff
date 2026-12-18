/* The in-browser engine (src/markovinoff/static/engine). tests/test_browser_engine.py runs these with Deno and
   checks the parts librosa defines against librosa itself. */
import assert from "node:assert/strict";
import { test } from "node:test";
import * as E from "../../src/markovinoff/static/engine/engine.js";
import { resample, toMono } from "../../src/markovinoff/static/engine/dsp.js";
import { A, A_APART, B, C, D, piece } from "./piece.mjs";

const close = (a, b, tol, what) => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} vs ${b}`);

test("percentile interpolates between order statistics, as numpy does", () => {
  assert.equal(E.percentile([4, 1, 3, 2], 50), 2.5);
  assert.equal(E.percentile([4, 1, 3, 2], 25), 1.75);
  assert.equal(E.percentile([4, 1, 3, 2], 0), 1);
  assert.equal(E.percentile([4, 1, 3, 2], 100), 4);
  assert.equal(E.percentile([7], 99.5), 7);
});

test("peak picking takes a peak at the start, skips `wait` frames after each, and needs delta above the mean", () => {
  const x = new Float64Array(20);
  x[0] = 1;
  x[5] = 1; x[6] = 1;     // a tie: the second is skipped by wait = 1
  x[12] = 0.5; x[13] = 0.5;
  x[17] = 0.25;           // 0.25 < mean(x[13:20]) + 0.2: not a peak
  assert.deepEqual(E.peakPick(x, 1, 1, 4, 5, 0.2, 1), [0, 5, 12]);
  assert.deepEqual(E.peakPick(x, 1, 1, 4, 5, 0.2, 0), [0, 5, 6, 12, 13]);
});

/** A small random spectrogram, `frames` x `bins`, in [-60, 0] dB. */
function spectrogram(frames, bins, seed) {
  const r = E.rng(seed), F = new Float32Array(frames * bins);
  for (let i = 0; i < F.length; i++) F[i] = -60 * r.random();
  return { F, frames, bins };
}

test("the window cost is the weighted mean of squared differences over the window, and Infinity off the ends", () => {
  const spec = spectrogram(120, 5, 3), on = [10, 40, 41, 80, 117], past = 6, future = 6;
  const C = E.windowCost(spec, on, past, future);
  const n = on.length, w = [];
  for (let k = -past; k < future; k++) w.push(Math.max(1 - Math.abs(k + 0.5) / Math.max(past, future), 0.05));
  const wsum = w.reduce((a, b) => a + b);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (i === n - 1 || j === n - 1) { assert.equal(C[i * n + j], Infinity, `${i},${j}`); continue; }
      let s = 0;
      for (let k = -past; k < future; k++) {
        for (let b = 0; b < spec.bins; b++) {
          const d = spec.F[(on[i] + k) * spec.bins + b] - spec.F[(on[j] + k) * spec.bins + b];
          s += w[k + past] * d * d;
        }
      }
      close(C[i * n + j], s / wsum, 1e-3 * Math.max(1, s / wsum), `C[${i}][${j}]`);
    }
  }
});

/** scipy's recipe, written out: mask, 5 x 5 minimum filter, at most maxCost. */
function referenceCandidates(C, onT, { minSep, nmsRadius: r, maxPerSrc, maxCost }) {
  const n = onT.length, M = Float64Array.from(C), out = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (Math.abs(onT[i] - onT[j]) < minSep) M[i * n + j] = Infinity;
  for (let i = 0; i < n; i++) {
    const js = [];
    for (let j = 0; j < n; j++) {
      let local = Infinity;
      for (let a = i - r; a <= i + r; a++) for (let b = j - r; b <= j + r; b++) {
        if (a >= 0 && a < n && b >= 0 && b < n) local = Math.min(local, M[a * n + b]);
      }
      if (Number.isFinite(M[i * n + j]) && M[i * n + j] <= local && M[i * n + j] <= maxCost) js.push(j);
    }
    js.sort((a, b) => M[i * n + a] - M[i * n + b]);
    for (const j of js.slice(0, maxPerSrc)) out.push({ src: i, dst: j, cost: M[i * n + j] });
  }
  return out;
}

test("candidates are scipy's minimum filter under a fixed limit, without copying the matrix", () => {
  for (let seed = 1; seed <= 25; seed++) {
    const r = E.rng(seed), n = 36, onT = [], C = new Float32Array(n * n);
    for (let i = 0, t = 0.3; i < n; i++) { t += 0.2 + 2 * r.random(); onT.push(t); }
    const bad = new Set([0, Math.floor(r.random() * n)]);  // onsets whose window leaves the recording
    for (let i = 0; i < n; i++) {
      for (let j = i; j < n; j++) {
        const c = i === j ? 0 : bad.has(i) || bad.has(j) ? Infinity : Math.round(1000 * r.random());  // ties too
        C[i * n + j] = C[j * n + i] = c;
      }
    }
    const opts = { minSep: 4, nmsRadius: 2, maxPerSrc: 4, maxCost: 150 };
    assert.deepEqual(E.candidates(C, onT, opts), referenceCandidates(C, onT, opts), `seed ${seed}`);
  }
});

test("the loudness guard drops a jump that would land somewhere much louder", () => {
  const sr = 22050, y = new Float32Array(10 * sr);
  for (let i = 0; i < y.length; i++) y[i] = (i < 5 * sr ? 0.01 : 0.1) * Math.sin(i / 7);  // +20 dB after 5 s
  const onT = [1, 2, 3, 6, 7], J = [{ src: 0, dst: 2, cost: 1 }, { src: 1, dst: 3, cost: 1 }, { src: 3, dst: 4, cost: 1 }];
  assert.deepEqual(E.loudnessGuard(y, sr, onT, J), [J[0], J[2]]);
});

test("the random numbers are the same for a seed, differ between seeds, and have the right mean", () => {
  const a = E.rng(7), b = E.rng(7), c = E.rng(8);
  const xa = Array.from({ length: 5 }, a.random), xb = Array.from({ length: 5 }, b.random);
  assert.deepEqual(xa, xb);
  assert.notDeepEqual(xa, Array.from({ length: 5 }, c.random));
  const r = E.rng(1);
  let s = 0;
  for (let i = 0; i < 20000; i++) { const u = r.random(); assert.ok(u >= 0 && u < 1); s += r.exponential(4); }
  close(s / 20000, 4, 0.2, "mean of exponential(4)");
});

/** A minute of onsets every half second, and the candidates of a random cost between them. */
function field(seed) {
  const r = E.rng(seed), onT = Array.from({ length: 120 }, (_, k) => 0.25 + 0.5 * k), n = onT.length;
  const C = new Float32Array(n * n);
  for (let i = 0; i < n; i++) for (let j = i; j < n; j++) C[i * n + j] = C[j * n + i] = i === j ? 0 : 100 * r.random();
  return { onT, J: E.candidates(C, onT, { minSep: 4, quantile: 0.05 }), total: 60.5 };
}

test("a walk plays stretches back to back, jumps only along candidates, keeps its gaps, and ends at the ending", () => {
  const { onT, J, total } = field(11), minGap = 4;
  const allowed = new Set(J.map((j) => `${onT[j.src] - E.PRE_S}>${onT[j.dst] - E.PRE_S}`));
  let jumps = 0;
  for (let seed = 0; seed < 30; seed++) {
    const { segs, log } = E.walk(onT, J, total, 1.2 * total, seed, { minGap, ramp: 4 });
    assert.deepEqual(E.walk(onT, J, total, 1.2 * total, seed, { minGap, ramp: 4 }), { segs, log }, "same seed, same walk");
    assert.equal(segs[0].src_start, 0);
    assert.equal(segs[segs.length - 1].src_end, total);
    assert.equal(log.length, segs.length - 1);
    let t = 0;
    log.forEach((e, k) => {
      t += segs[k].src_end - segs[k].src_start;
      assert.ok(segs[k].src_end > segs[k].src_start, "every stretch plays something");
      assert.equal(e.src_from, segs[k].src_end);
      assert.equal(e.src_to, segs[k + 1].src_start);
      assert.ok(allowed.has(`${e.src_from}>${e.src_to}`), `jump ${e.src_from} > ${e.src_to} is a candidate`);
      close(e.t_out, t, 1e-9, "a jump happens when its stretch ends");
      assert.ok(e.t_out - (k ? log[k - 1].t_out : 0) >= minGap - 1e-9, "jumps keep the minimum gap");
    });
    jumps += log.length;
  }
  assert.ok(jumps > 30, `the walks jump (${jumps} jumps in 30 walks)`);
});

test("the best of many walks is the same every time", () => {
  const { onT, J, total } = field(12);
  assert.deepEqual(E.chooseWalk(onT, J, total, 72, 40), E.chooseWalk(onT, J, total, 72, 40));
});

test("the whole recipe jumps between the two copies of a repeated section", () => {
  const y = piece(), total = y.length / E.SR, seen = [];
  const plan = E.remix(y, E.SR, total, (label, f) => seen.push(f));
  assert.ok(plan.jumps.length >= 1, "it jumps");
  assert.ok(plan.jumps.every((j) => Math.abs(Math.abs(j.src_to - j.src_from) - A_APART) < 0.1),
            `every jump spans the ${A_APART} s between the copies: ${plan.jumps.map((j) => `${j.src_from.toFixed(2)}>${j.src_to.toFixed(2)}`)}`);
  assert.equal(plan.segments[plan.segments.length - 1].src_end, total);
  close(plan.length, plan.segments.reduce((s, g) => s + g.src_end - g.src_start, 0), 1e-9, "length");
  assert.ok(seen.every((f, i) => f >= 0 && f <= 1 && (i === 0 || f >= seen[i - 1] - 1e-12)), "progress only goes up");
  assert.equal(seen[seen.length - 1], 1);
});

test("a piece that never repeats itself is left as it was", () => {
  const y = piece(E.SR, 0.35, [A, B, C, D]), total = y.length / E.SR, plan = E.remix(y, E.SR, total);
  assert.deepEqual(plan.jumps.map((j) => `${j.src_from.toFixed(2)}>${j.src_to.toFixed(2)}`), [],
                   "no two moments sound alike, so there is nowhere to jump");
  assert.deepEqual(plan.segments, [{ src_start: 0, src_end: total }]);
});

test("the recipe uses only the part both sound and picture have, and refuses a sound under a second", () => {
  const y = piece(), plan = E.remix(y, E.SR, 20);
  assert.equal(plan.total, 20);
  assert.ok(plan.segments.every((s) => s.src_end <= 20));
  assert.throws(() => E.remix(new Float32Array(E.SR / 2), E.SR, 10), E.UserError);
});

test("resampling keeps a tone, removes what the new rate cannot hold, and gives librosa's length", () => {
  const tone = (f, sr, n) => Float32Array.from({ length: n }, (_, i) => Math.sin((2 * Math.PI * f * i) / sr));
  const rms = (x, a = 0, b = x.length) => { let s = 0; for (let i = a; i < b; i++) s += x[i] * x[i]; return Math.sqrt(s / (b - a)); };
  for (const from of [48000, 44100, 32000]) {
    const n = from * 2 + 7, y = resample(tone(1000, from, n), from, 22050), want = tone(1000, 22050, y.length);
    assert.equal(y.length, Math.ceil((n * 22050) / from));
    const err = Float32Array.from(y, (v, i) => v - want[i]);
    assert.ok(rms(err, 200, y.length - 200) < 1e-3 * rms(want), `${from} Hz: a 1 kHz tone comes through`);
    const hi = resample(tone(15000, from, n), from, 22050);
    assert.ok(rms(hi, 200, hi.length - 200) < 1e-3, `${from} Hz: 15 kHz is gone, not folded down`);
  }
  assert.deepEqual(resample(Float32Array.of(1, 2, 3), 22050, 22050), Float32Array.of(1, 2, 3));
});

test("mono is the mean of the channels", () => {
  assert.deepEqual(toMono([Float32Array.of(1, 2), Float32Array.of(3, 6)]), Float32Array.of(2, 4));
  assert.deepEqual(toMono([Float32Array.of(1, 2)]), Float32Array.of(1, 2));
});

test("the budget matches runs timed in Chrome on the machine its rates were set on", () => {
  // The worker's time on the rag (4.6 notes a second, 48 kHz): 4.2 s for its 2:35, 45.9 s looped to 9:55.
  for (const [secs, measured] of [[155, 4.2], [595, 45.9]]) {
    const t = E.expectedSeconds(secs, 48000);
    assert.ok(t > 0.7 * measured && t < 1.3 * measured, `${secs} s: expected ${t.toFixed(1)} s, measured ${measured} s`);
  }
});

test("progress never goes back when the budget is redone partway", () => {
  const shown = [];
  const p = E.progress({ listen: 1, compare: 1, choose: 0.1 }, (label, f) => shown.push(f));
  p.step("listening", "listen")(0.5);
  p.finish("listen");
  p.redo("compare", 10);  // ten times the notes budgeted for: worked out afresh, the bar fell from 0.24 to 0.09 here
  const compare = p.step("comparing", "compare");
  for (const f of [0, 0.5, 1]) compare(f);
  p.finish("compare");
  p.step("choosing", "choose")(1);
  for (let i = 1; i < shown.length; i++) assert.ok(shown[i] >= shown[i - 1], `went back: ${shown[i - 1]} to ${shown[i]}`);
  close(shown.at(-1), 1, 1e-12, "the end");
});

test("a budget redone smaller moves the bar on to the true fraction", () => {
  const shown = [];
  const p = E.progress({ listen: 1, compare: 10, choose: 0 }, (label, f) => shown.push(f));
  p.step("listening", "listen")(1);
  p.finish("listen");
  p.redo("compare", 1);  // a tenth of the notes budgeted for: half the work is done, not a tenth
  p.step("comparing", "compare")(0);
  close(shown.at(-1), 0.5, 1e-12, "after the redo");
});
