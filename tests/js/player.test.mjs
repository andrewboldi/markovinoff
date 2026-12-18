/* The live player's arithmetic (src/markovinoff/static/player.js). The splice it schedules on Web Audio is rendered
   back here from the calls it makes, and must be the Python renderer's, sample for sample (it was also measured in
   Chromium: -169 dB against the Python render). */
import assert from "node:assert/strict";
import { test } from "node:test";
import { fade, layout, Player, schedule, segAt, XFADE } from "../../src/markovinoff/static/player.js";
import { rng } from "../../src/markovinoff/static/engine/engine.js";

test("layout puts each stretch on the sample grid, back to back", () => {
  const s = layout([{ src_start: 0, src_end: 1 }, { src_start: 2.00001, src_end: 2.5 }, { src_start: 1, src_end: 1.25 }], 48000);
  assert.deepEqual(s.map((x) => [x.a, x.b, x.T]), [[0, 48000, 0], [96000, 120000, 48000], [48000, 60000, 72000]]);
  assert.equal(s[1].t0, 1);
  assert.equal(s[1].src_start, 2);
});

test("the fades are equal power, mirror each other, and end on 1 and 0", () => {
  const h = 960, up = fade(h, true), down = fade(h, false);
  assert.equal(up.length, 2 * h + 1);
  for (let i = 0; i < 2 * h; i++) {
    assert.ok(Math.abs(up[i] ** 2 + down[i] ** 2 - 1) < 1e-6, `power at ${i}`);
    assert.ok(Math.abs(up[i] - down[2 * h - 1 - i]) < 1e-7, `mirror at ${i}`);
  }
  assert.equal(up[2 * h], 1);
  assert.equal(down[2 * h], 0);
});

test("segAt finds the stretch playing at a time, from any hint", () => {
  const s = layout([{ src_start: 0, src_end: 1 }, { src_start: 5, src_end: 6 }, { src_start: 2, src_end: 3 }], 1000);
  for (const hint of [0, 1, 2]) {
    assert.equal(segAt(s, 0, hint), 0);
    assert.equal(segAt(s, 0.999, hint), 0);
    assert.equal(segAt(s, 1, hint), 1);
    assert.equal(segAt(s, 2.5, hint), 2);
    assert.equal(segAt(s, 99, hint), 2);
  }
});

/** A stand-in for an AudioContext that only records what is scheduled on it. */
function recorder(sampleRate) {
  const sources = [];
  const ctx = {
    sampleRate, destination: {},
    createGain() {
      const ev = [];
      return { ev, connect: (x) => x,
               gain: { setValueAtTime: (v, t) => ev.push({ v, t }), setValueCurveAtTime: (c, t, d) => ev.push({ c, t, d }) } };
    },
    createBufferSource() {
      const s = { connect: (g) => { s.g = g; return g; }, start: (when, off, dur) => Object.assign(s, { when, off, dur }) };
      sources.push(s);
      return s;
    },
  };
  return { ctx, sources };
}

/** Play the recorded schedule back, as Web Audio would: each source's samples times its gain automation. */
function playBack(sources, y, sr, n) {
  const out = new Float64Array(n), grid = (t) => Math.round(t * sr);
  for (const s of sources) {
    const at = grid(s.when), off = grid(s.off), len = grid(s.dur);
    assert.ok(Math.abs(s.when * sr - at) < 1e-6 && Math.abs(s.off * sr - off) < 1e-6, "starts on the sample grid");
    for (let i = 0; i < len; i++) {
      let g = 1;
      for (const e of s.g.ev) {
        if (grid(e.t) > at + i) continue;
        g = e.c ? e.c[Math.min(at + i - grid(e.t), e.c.length - 1)] : e.v;
      }
      if (at + i < n) out[at + i] += g * y[off + i];
    }
  }
  return out;
}

/** engine.render_audio, for one channel. */
function pythonSplice(y, sr, segs) {
  const idx = segs.map((s) => [Math.round(s.src_start * sr), Math.round(s.src_end * sr)]);
  const h = Math.round((XFADE * sr) / 2), nOut = idx.reduce((s, [a, b]) => s + b - a, 0);
  const out = new Float64Array(nOut + 2 * h);
  let pos = h;
  idx.forEach(([a, b], k) => {
    const lead = k > 0 ? h : 0, tail = k < idx.length - 1 ? h : 0;
    for (let i = a - lead; i < b + tail; i++) {
      const j = i - (a - lead), m = b + tail - (a - lead);
      let g = 1;
      if (lead && j < 2 * h) g *= Math.sin((Math.PI / 2) * ((j + 0.5) / (2 * h)));
      if (tail && j >= m - 2 * h) g *= Math.cos((Math.PI / 2) * ((j - (m - 2 * h) + 0.5) / (2 * h)));
      out[pos - lead + j] += g * (i >= 0 && i < y.length ? y[i] : 0);
    }
    pos += b - a;
  });
  return out.subarray(h, h + nOut);
}

test("the scheduled splice is the Python renderer's, sample for sample", () => {
  const sr = 48000, r = rng(5), y = Float32Array.from({ length: 6 * sr }, () => r.random() * 2 - 1);
  const plan = [{ src_start: 0, src_end: 1.2 }, { src_start: 0.005, src_end: 2.5 },  // lands in the first samples
                { src_start: 4.1, src_end: 6 }];                                    // and plays to the very end
  const segs = layout(plan, sr), { ctx, sources } = recorder(sr);
  schedule(ctx, { length: y.length }, segs, 0);
  const want = pythonSplice(y, sr, plan), got = playBack(sources, y, sr, want.length);
  let worst = 0;
  for (let i = 0; i < want.length; i++) worst = Math.max(worst, Math.abs(got[i] - want[i]));
  assert.ok(worst < 1e-6, `largest difference ${worst}`);
});

/** A stand-in for a video element whose clock runs while it plays; seeks are logged with the output time. */
function fakeVideo(name, log, clock) {
  let t = 0;
  return {
    paused: true, seeking: false, playbackRate: 1, style: {},
    get currentTime() { return t; },
    set currentTime(x) { t = x; log.push({ name, at: clock.t, to: x }); },
    advance(dt) { if (!this.paused) t += dt * this.playbackRate; },
    play() { this.paused = false; return Promise.resolve(); },
    pause() { this.paused = true; },
  };
}

test("the picture that goes behind at a cut waits before seeking, while the new one starts", () => {
  const sr = 48000, { ctx } = recorder(sr);
  Object.assign(ctx, { state: "running", currentTime: 0, resume: () => Promise.resolve(), suspend: () => Promise.resolve() });
  const seeks = [], clock = { t: 0 };
  const vids = [fakeVideo(0, seeks, clock), fakeVideo(1, seeks, clock)];
  const plan = { segments: [{ src_start: 0, src_end: 5 }, { src_start: 20, src_end: 30 }, { src_start: 10, src_end: 15 }] };
  const p = new Player(ctx, { duration: 30 }, vids, plan);
  p.start();
  const dt = 1 / 60;
  for (let i = 0; i * dt < 7; i++) {
    clock.t = i * dt;
    ctx.currentTime = p.when + clock.t;
    p.frame();
    for (const v of vids) v.advance(dt);
  }
  const later = seeks.filter((s) => s.name === 0 && s.at > 4.9);  // the first picture, from the cut at 5 s on
  assert.ok(later.length >= 1, "it never went to wait at its next landing");
  assert.ok(later[0].at >= 5.5 - dt, `it seeked ${(later[0].at - 5).toFixed(3)} s after the cut`);
  assert.ok(Math.abs(later[0].to - 9) < 1e-9, `it waits at ${later[0].to}, not a second before landing at 10 s`);
  assert.ok(vids[0].paused && !vids[1].paused, "after the cut only the new picture plays");
});
