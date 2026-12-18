/* Markovinoff's engine, in the browser: the recipe of the Python engine (src/markovinoff/engine.py) for the sound
   alone, from 22050 Hz mono samples to a plan the live player can play.

     features   a log semitone spectrogram (standing in for the constant-Q transform) and the note onsets, found
                exactly as librosa finds them, refined to their attacks;
     costs      the windowed L2 distance between the second of sound around every pair of onsets;
     walk       the best of many random walks that jump between cheap pairs and end at the real ending.

   The Python engine also adds a little of the picture's difference to the cost; this one listens only.
   report(stage, fraction) is called as the work goes. */
import { applyBank, frames, melBank, resample, semitoneBank } from "./dsp.js";

export const SR = 22050;     // analysis sample rate
export const HOP = 512;      // analysis hop (23.2 ms)
export const PRE_S = 0.05;   // cut this long before the attack, on both sides of a jump
const BINS = 84, FMIN = 440 * 2 ** ((24 - 69) / 12);  // C1 to B7, as the Python engine's constant-Q transform

export class UserError extends Error {}

/* ---------------------------------------------------------------- features */

/** Each frame's mel spectrum in dB, as librosa.power_to_db(melspectrogram(...), top_db=80) gives it: floored 80 dB
    below the loudest value anywhere. Two passes, so only one frame is ever held. */
function melDb(y, sr, nfft, hop, each) {
  const bank = melBank(sr, nfft, 128), row = new Float64Array(bank.length);
  let top = -Infinity;
  frames(y, nfft, hop, (t, p) => {
    applyBank(bank, p, row);
    for (let i = 0; i < row.length; i++) { const v = 10 * Math.log10(Math.max(1e-10, row[i])); if (v > top) top = v; }
  });
  const floor = top - 80;
  return frames(y, nfft, hop, (t, p) => {
    applyBank(bank, p, row);
    for (let i = 0; i < row.length; i++) row[i] = Math.max(floor, 10 * Math.log10(Math.max(1e-10, row[i])));
    each(t, row);
  });
}

/** librosa.onset.onset_strength(y=y, sr=sr, n_fft=nfft, hop_length=hop): the mean over 128 mel bands of each
    band's rise in dB since the previous frame, delayed by 1 + nfft / (2 hop) frames as librosa aligns it. */
export function onsetStrength(y, sr, nfft = 2048, hop = HOP) {
  const n = 1 + Math.floor(y.length / hop), env = new Float64Array(n), pad = 1 + Math.floor(nfft / (2 * hop));
  let prev = null;
  melDb(y, sr, nfft, hop, (t, row) => {
    if (prev) {
      let s = 0;
      for (let i = 0; i < row.length; i++) { const d = row[i] - prev[i]; if (d > 0) s += d; }
      const k = t - 1 + pad;
      if (k < n) env[k] = s / row.length;
    } else {
      prev = new Float64Array(row.length);
    }
    prev.set(row);
  });
  return env;
}

/** librosa.util.peak_pick(x, ..., method="greedy"): frame n is a peak if it is the largest of
    x[n - preMax : n + postMax] and at least delta above the mean of x[n - preAvg : n + postAvg]; after a peak,
    the next `wait` frames are skipped. */
export function peakPick(x, preMax, postMax, preAvg, postAvg, delta, wait) {
  const n = x.length, peaks = [];
  const maxOf = (a, b) => { let m = -Infinity; for (let i = a; i < b; i++) if (x[i] > m) m = x[i]; return m; };
  const meanOf = (a, b) => { let s = 0; for (let i = a; i < b; i++) s += x[i]; return s / (b - a); };
  if (!n) return peaks;
  let i = 1;
  if (x[0] >= maxOf(0, Math.min(postMax, n)) && x[0] >= meanOf(0, Math.min(postAvg, n)) + delta) {
    peaks.push(0);
    i = wait + 1;
  }
  while (i < n) {
    if (x[i] === maxOf(Math.max(0, i - preMax), Math.min(i + postMax, n))
        && x[i] >= meanOf(Math.max(0, i - preAvg), Math.min(i + postAvg, n)) + delta) {
      peaks.push(i);
      i += wait + 1;
    } else {
      i += 1;
    }
  }
  return peaks;
}

/** numpy.percentile(x, q) (linear interpolation between order statistics). */
export function percentile(x, q) {
  const a = Float64Array.from(x).sort(), v = ((a.length - 1) * q) / 100, lo = Math.floor(v), hi = Math.ceil(v);
  return a[lo] + (a[hi] - a[lo]) * (v - lo);
}

export function median(x) {
  return percentile(x, 50);
}

/** Note onsets as frame indices: peaks of spectral flux scaled by its 99.5th percentile (so one loud click can't
    hide every real onset), picked with librosa's onset_detect settings and delta 0.2. */
export function onsetFrames(y, sr = SR, hop = HOP, delta = 0.2) {
  const env = onsetStrength(y, sr, 2048, hop), p = Math.max(percentile(env, 99.5), 1e-9);
  for (let i = 0; i < env.length; i++) env[i] = Math.min(env[i] / p, 1);
  const f = (s) => Math.floor((s * sr) / hop);
  return peakPick(env, f(0.03), f(0) + 1, f(0.1), f(0.1) + 1, delta, f(0.03));
}

/** Onsets refined to the peak of a fine-hop (64 samples) spectral flux within 50 ms, in seconds. */
export function attackTimes(y, frameIdx, sr = SR, hop = HOP, fineHop = 64, search = 0.05) {
  const env = onsetStrength(y, sr, 512, fineHop), at = (i) => (i * fineHop) / sr;
  const firstAtLeast = (x) => {  // numpy.searchsorted(t_env, x), side "left"
    let lo = 0, hi = env.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (at(mid) < x) lo = mid + 1; else hi = mid; }
    return lo;
  };
  return Float64Array.from(frameIdx, (f) => {
    const t0 = (f * hop) / sr, lo = firstAtLeast(t0 - search), hi = firstAtLeast(t0 + search);
    if (hi <= lo) return t0;
    let best = lo;
    for (let i = lo + 1; i < hi; i++) if (env[i] > env[best]) best = i;
    return at(best);
  });
}

/** The log semitone spectrogram: 84 bins from C1, in dB below its loudest value, clipped to [-60, 0]; frames as the
    analysis hop centers them. Bins below C5 read a 4096-point spectrum (fine in frequency), the rest a 1024-point
    one (fine in time), as a constant-Q transform's windows shorten with frequency. */
export function semitoneDb(y, sr = SR, hop = HOP, report = () => {}) {
  const n = 1 + Math.floor(y.length / hop), C = new Float32Array(n * BINS), split = 48;
  const parts = [[4096, 0, split], [1024, split, BINS]];
  const row = new Float64Array(BINS);
  parts.forEach(([nfft, k0, k1], part) => {
    const bank = semitoneBank(sr, nfft, FMIN, k0, k1), scale = 4 / nfft;  // so a sinusoid reads its amplitude at either size
    frames(y, nfft, hop, (t, mag) => {
      applyBank(bank, mag, row);
      for (let k = k0; k < k1; k++) C[t * BINS + k] = row[k - k0] * scale;
      if (t % 512 === 0) report((part + t / n) / 2);
    }, false);
  });
  let top = 1e-5;
  for (let i = 0; i < C.length; i++) if (C[i] > top) top = C[i];
  const ref = 20 * Math.log10(top);
  for (let i = 0; i < C.length; i++) C[i] = Math.min(0, Math.max(-60, 20 * Math.log10(Math.max(1e-5, C[i])) - ref));
  return { F: C, frames: n, bins: BINS };
}

/* ---------------------------------------------------------------- costs */

/** C[i][j] = sum_k w_k ||F[on_i + k] - F[on_j + k]||^2 / sum_k w_k over k in [-past, future), w a triangle (floored
    at 0.05): video textures' windowed cost, at onsets only, computed as the Python engine does (|x|^2 + |y|^2 - 2 x.y,
    floored at 0). Pairs whose window leaves the recording get Infinity. A Float32Array, row-major n x n, symmetric. */
export function windowCost(spec, on, past = 43, future = 43, report = () => {}) {
  const { F, frames: nF, bins } = spec, n = on.length, K = past + future, dim = K * bins;
  const w = new Float64Array(K);
  let wsum = 0;
  for (let k = 0; k < K; k++) { w[k] = Math.max(1 - Math.abs(k - past + 0.5) / Math.max(past, future), 0.05); wsum += w[k]; }
  const idx = [];
  on.forEach((o, i) => { if (o - past >= 0 && o + future <= nF) idx.push(i); });
  const X = new Float32Array(idx.length * dim), sq = new Float64Array(idx.length);
  idx.forEach((i, r) => {
    let s = 0;
    for (let k = 0; k < K; k++) {
      const sw = Math.sqrt(w[k]), src = (on[i] - past + k) * bins, dst = r * dim + k * bins;
      for (let b = 0; b < bins; b++) { const v = F[src + b] * sw; X[dst + b] = v; s += X[dst + b] * X[dst + b]; }
    }
    sq[r] = s;
  });
  const C = new Float32Array(n * n).fill(Infinity), m = idx.length;
  for (let r = 0; r < m; r++) {
    const i = idx[r], a = r * dim;
    C[i * n + i] = 0;
    for (let q = r + 1; q < m; q++) {
      const b = q * dim;
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0, d = 0;
      for (; d + 3 < dim; d += 4) {
        s0 += X[a + d] * X[b + d]; s1 += X[a + d + 1] * X[b + d + 1];
        s2 += X[a + d + 2] * X[b + d + 2]; s3 += X[a + d + 3] * X[b + d + 3];
      }
      for (; d < dim; d++) s0 += X[a + d] * X[b + d];
      const c = Math.max(sq[r] + sq[q] - 2 * (s0 + s1 + s2 + s3), 0) / wsum, j = idx[q];
      C[i * n + j] = c;
      C[j * n + i] = c;
    }
    if (r % 16 === 0) report(1 - ((m - r) / m) ** 2);
  }
  return C;
}

/** Jumps (src onset i, dst onset j, cost) that are local minima of C over a (2 nmsRadius + 1)^2 neighborhood, at
    least minSep seconds apart, and in the cheapest `quantile` of all pairs; at most maxPerSrc per onset, cheapest
    first. As the Python engine's candidates (numpy's quantile over the whole masked matrix, scipy's minimum filter
    with Infinity outside), for a symmetric C, without copying it. */
export function candidates(C, onT, { minSep = 4, nmsRadius = 2, maxPerSrc = 4, quantile = 0.02 } = {}) {
  const n = onT.length;
  if (n < 2) return [];
  const at = (i, j) => (Math.abs(onT[i] - onT[j]) < minSep ? Infinity : C[i * n + j]);
  let count = 0;
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if (Number.isFinite(at(i, j))) count++;
  if (!count) return [];
  const upper = new Float64Array(count);
  count = 0;
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { const v = at(i, j); if (Number.isFinite(v)) upper[count++] = v; }
  upper.sort();
  // the whole matrix holds each of these twice (the diagonal is always masked): its sorted values are upper[k >> 1]
  const v = (2 * count - 1) * quantile, lo = Math.floor(v), hi = Math.min(lo + 1, 2 * count - 1);
  const thr = upper[lo >> 1] + (upper[hi >> 1] - upper[lo >> 1]) * (v - lo);
  const r = nmsRadius, out = [];
  for (let i = 0; i < n; i++) {
    const js = [];
    for (let j = 0; j < n; j++) {
      const c = at(i, j);
      if (!(c <= thr)) continue;  // also skips Infinity
      let min = true;
      for (let a = Math.max(0, i - r); a <= Math.min(n - 1, i + r) && min; a++) {
        for (let b = Math.max(0, j - r); b <= Math.min(n - 1, j + r); b++) if (at(a, b) < c) { min = false; break; }
      }
      if (min) js.push(j);
    }
    js.sort((a, b) => at(i, a) - at(i, b));  // stable: ties keep index order, as numpy's stable argsort
    for (const j of js.slice(0, maxPerSrc)) out.push({ src: i, dst: j, cost: at(i, j) });
  }
  return out;
}

/** Keep jumps whose first `win` seconds after the cut are within maxDb of what the original would have played (a
    sudden change of level is easy to hear even when the notes match). */
export function loudnessGuard(mono, sr, onT, J, maxDb = 4, win = 0.3) {
  const level = new Map(), len = Math.trunc(win * sr);
  const after = (i) => {
    const a = Math.max(Math.trunc((onT[i] - PRE_S) * sr), 0), b = Math.min(a + len, mono.length);
    if (b <= a) return -120;
    let s = 0;
    for (let k = a; k < b; k++) s += mono[k] * mono[k];
    return 10 * Math.log10(s / (b - a) + 1e-12);
  };
  return J.filter((j) => {
    for (const i of [j.src, j.dst]) if (!level.has(i)) level.set(i, after(i));
    return Math.abs(level.get(j.dst) - level.get(j.src)) <= maxDb;
  });
}

/* ---------------------------------------------------------------- walk */

/** A small seeded generator (sfc32, seeded through splitmix32): random() in [0, 1), exponential(mean). */
export function rng(seed) {
  let s = seed >>> 0;
  const mix = () => {
    s = (s + 0x9e3779b9) >>> 0;
    let z = s;
    z = Math.imul(z ^ (z >>> 16), 0x85ebca6b) >>> 0;
    z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35) >>> 0;
    return (z ^ (z >>> 16)) >>> 0;
  };
  let a = mix(), b = mix(), c = mix(), d = mix();
  const random = () => {
    const t = (((a + b) >>> 0) + d) >>> 0;
    d = (d + 1) >>> 0;
    a = b ^ (b >>> 9);
    b = (c + (c << 3)) >>> 0;
    c = ((c << 21) | (c >>> 11)) >>> 0;
    c = (c + t) >>> 0;
    return t / 4294967296;
  };
  for (let i = 0; i < 12; i++) random();
  return { random, exponential: (mean) => -Math.log(1 - random()) * mean };
}

/** Walk from the start to the real ending at total, jumping between candidate cut points (the Python engine's walk,
    with its own random numbers). After each jump the walk waits minGap plus an exponential time with mean ramp,
    then takes the first cut point (PRE_S before an onset) with an allowed destination, drawn with weight
        exp(-cost / sigma) * exp(-|projected - target| / (0.25 target)) * novelty,
    the lecture's P_ij ~ exp(-C_ij / sigma) times a length control and a novelty term. The control keeps the
    projected length (if the walk never jumped again) within target * wanderBand while wandering and within
    target * (1 +- tol) after endFrac * target; once inside that it plays to the ending. Stretches already heard
    twice are not jumped into, and one about to play a fourth time forces a jump. */
export function walk(onT, jumps, total, target, seed, { minGap = 4, ramp = 4, tol = 0.12, endFrac = 0.75, minJumps = 3,
  wanderBand = [0.85, 1.45], binS = 0.25 } = {}) {
  const R = rng(seed), cut = Float64Array.from(onT, (t) => t - PRE_S);
  const bySrc = new Map();
  for (const j of jumps) { if (!bySrc.has(j.src)) bySrc.set(j.src, []); bySrc.get(j.src).push(j); }
  const srcs = [...bySrc.keys()].sort((a, b) => cut[a] - cut[b]), srcCut = srcs.map((s) => cut[s]);
  const sigma = Math.max(jumps.length ? median(jumps.map((j) => j.cost)) : 1, 1e-9), lam = 0.25 * target;
  const plays = new Int32Array(Math.ceil(total / binS) + 2);
  const bin = (x) => Math.ceil(x / binS - 0.5);
  const mark = (a, b) => { for (let i = Math.max(bin(a), 0); i < Math.min(bin(b), plays.length); i++) plays[i]++; };
  const mostPlayed = (a, b) => {
    const i0 = bin(a), i1 = Math.max(bin(b), i0 + 1);
    let m = 0;
    for (let i = Math.max(i0, 0); i < Math.min(i1, plays.length); i++) if (plays[i] > m) m = plays[i];
    return m;
  };
  const wait = () => minGap + Math.min(R.exponential(ramp), 3 * ramp);
  const firstAfter = (x) => { let lo = 0, hi = srcCut.length; while (lo < hi) { const m = (lo + hi) >> 1; if (srcCut[m] < x) lo = m + 1; else hi = m; } return lo; };

  const segs = [], log = [];
  let segStart = 0, pos = 0, tOut = 0, lastJump = 0, nextAt = wait(), k = 0;
  while (k < srcs.length) {
    const s = srcs[k], c = srcCut[k];
    k += 1;
    if (c <= pos + 1e-9) continue;
    mark(pos, c);
    pos = c;
    const tc = tOut + (c - segStart), P0 = tc + (total - c);
    if (tc - lastJump < minGap) continue;
    const ending = tc >= endFrac * target && log.length >= minJumps;
    const [lo, hi] = ending ? [(1 - tol) * target, (1 + tol) * target] : [wanderBand[0] * target, wanderBand[1] * target];
    const outside = (P) => Math.max(lo - P, 0, P - hi);
    const off = outside(P0);
    if ((ending && off === 0) || tc > 2 * target) break;
    const nxt = k < srcs.length ? srcCut[k] : total;
    const must = (ending && off > 0) || mostPlayed(c, nxt) >= 3;
    if (!must && tc < nextAt) continue;
    const opts = bySrc.get(s).filter((j) => {
      const d = cut[j.dst];
      if (d < 0 || mostPlayed(d, d + minGap) > 1) return false;
      const o = outside(P0 + c - d);
      return o === 0 || o < off;
    });
    if (!opts.length) continue;
    const w = opts.map((j) => {
      const d = cut[j.dst];
      return Math.exp(-j.cost / sigma) * Math.exp(-Math.abs(P0 + (c - d) - target) / lam) * Math.exp(-mostPlayed(d, d + minGap));
    });
    const sum = w.reduce((x, y) => x + y, 0), u = R.random() * sum;
    let pick = 0;
    for (let acc = w[0]; pick < w.length - 1 && acc <= u; acc += w[++pick]);
    const j = opts[pick];
    segs.push({ src_start: segStart, src_end: c });
    log.push({ t_out: tc, cost: j.cost, src_from: c, src_to: cut[j.dst] });
    segStart = pos = cut[j.dst];
    tOut = lastJump = tc;
    nextAt = tc + wait();
    k = firstAfter(pos + 1e-9);
  }
  mark(pos, total);
  segs.push({ src_start: segStart, src_end: total });
  return { segs, log };
}

/** Lower is better: cheap jumps, about one jump per jumpEvery seconds, most of the piece heard, few re-plays. */
export function scoreWalk(segs, log, costRef, total, target, jumpEvery) {
  if (!log.length) return Infinity;
  const c = log.reduce((s, e) => s + e.cost, 0) / log.length / costRef, ideal = Math.max(2, target / jumpEvery);
  const n = Math.ceil(total / 0.5);
  let never = 0, often = 0;
  for (let i = 0; i < n; i++) {
    const g = i * 0.5;
    let p = 0;
    for (const s of segs) if (s.src_start <= g && g < s.src_end) p++;
    if (p === 0) never++;
    if (p > 2) often++;
  }
  return c + (0.5 * Math.abs(log.length - ideal)) / ideal + never / n + (2 * often) / n;
}

/** The best of nSeeds random walks. */
export function chooseWalk(onT, J, total, target, nSeeds, jumpEvery = 10, walkOpts = {}, report = () => {}) {
  if (!J.length) return { segs: [{ src_start: 0, src_end: total }], log: [] };
  const costRef = median(J.map((j) => j.cost));
  let best = null;
  for (let seed = 0; seed < nSeeds; seed++) {
    const w = walk(onT, J, total, target, seed, walkOpts);
    const sc = scoreWalk(w.segs, w.log, costRef, total, target, jumpEvery);
    if (!best || sc < best.score) best = { score: sc, ...w };
    if (seed % 10 === 9) report((seed + 1) / nSeeds);
  }
  return best;
}

/* ---------------------------------------------------------------- the recipe */

// Rough cost of each step, in seconds as timed in Chrome on a desktop, so the progress fraction moves evenly: the
// analysis grows with the length of the recording, the comparison with the square of the number of onsets.
const PER_INPUT_SAMPLE = 0.05e-6, PER_SAMPLE = 0.65e-6, PER_PRODUCT = 1.2e-9, PER_SEED = 0.6e-3;
// Onsets a second the budget assumes until it has heard them: the busiest of six performances measured had 4.6
// (the others 0.95 to 4.2), so for most music the estimate falls, rather than rises, once the real count is known.
const ONSETS_PER_S = 5;
const compareWork = (n) => PER_PRODUCT * (n ** 2 / 2) * 86 * BINS;

function plannedWork(total, rate, nSeeds = 120) {
  return { resample: rate === SR ? 0 : PER_INPUT_SAMPLE * Math.ceil(total * rate), listen: PER_SAMPLE * Math.ceil(total * SR),
           compare: compareWork(ONSETS_PER_S * total), choose: PER_SEED * nSeeds };
}

/** Seconds of work the engine expects for `total` seconds of sound at `rate` Hz, at the speed it was timed at. */
export function expectedSeconds(total, rate = 48000) {
  const w = plannedWork(total, rate);
  return w.resample + w.listen + w.compare + w.choose;
}

/** Turns work done into report(label, fraction of the whole job), from a budget of work per stage. redo() changes
    a stage's budget partway: the bar moves on to the true fraction when that is further along, and otherwise holds
    where it is while the rest of the work fills the rest of it, so it never goes back. */
export function progress(work, report) {
  let done = 0, from = 0, base = 0;
  const sum = () => Object.values(work).reduce((a, b) => a + b, 0);
  const at = (x) => from + ((1 - from) * (x - base)) / (sum() - base);
  return {
    step: (label, key) => (f) => report(label, Math.min(1, at(done + f * work[key]))),
    finish: (key) => { done += work[key]; },
    redo: (key, amount) => {
      const shown = at(done);
      work[key] = amount;
      [from, base] = done / sum() >= shown ? [0, 0] : [shown, done];
    },
  };
}

/** mono: the sound at `rate` Hz; total: how much of it to use, in seconds (the shorter of the sound and the
    picture). report(label, fraction of the whole job) is called as the work goes. Returns the plan the player and
    the band read: { total, length, segments: [{ src_start, src_end }], jumps: [{ t_out, src_from, src_to, cost }] }. */
export function remix(mono, rate, total, report = () => {}, { target = null, jumpEvery = 10, nSeeds = 120 } = {}) {
  total = Math.min(total, mono.length / rate);
  if (!(total >= 1)) throw new UserError("This video's sound is too short to work with.");
  const n0 = Math.ceil(total * rate);
  const { step, finish, redo } = progress(plannedWork(total, rate, nSeeds), report);

  report("listening for every note", 0);
  let y = mono.subarray(0, n0);
  if (rate !== SR) y = resample(y, rate, SR);
  finish("resample");
  const listen = step("listening for every note", "listen");
  const spec = semitoneDb(y, SR, HOP, (f) => listen(0.3 * f));
  const on = onsetFrames(y);
  listen(0.5);
  const onT = attackTimes(y, on);
  finish("listen");
  redo("compare", compareWork(on.length));  // now the number of onsets is known
  const compare = step("comparing every moment with every other", "compare");
  const C = windowCost(spec, on, 43, 43, (f) => compare(0.95 * f));
  let J = candidates(C, onT, { quantile: 0.02, minSep: Math.min(4, total / 4) });
  J = J.filter((j) => onT[j.src] - PRE_S >= 0 && onT[j.dst] - PRE_S >= 0);
  J = loudnessGuard(y, SR, onT, J);
  finish("compare");
  const gap = Math.min(4, total / 6);
  const { segs, log } = chooseWalk(onT, J, total, target || 1.2 * total, nSeeds, jumpEvery,
                                   { minGap: gap, ramp: gap }, step("choosing a path", "choose"));
  finish("choose");
  report("choosing a path", 1);
  const length = segs.reduce((s, g) => s + g.src_end - g.src_start, 0);
  return { total, length, segments: segs, jumps: log, onsets: on.length, candidates: J.length };
}
