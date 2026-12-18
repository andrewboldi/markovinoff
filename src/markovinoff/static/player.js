/* Markovinoff's live player, for the version that runs in the browser.

   The sound plays from the decoded audio through Web Audio: one buffer source per stretch of the original, joined
   with 40 ms equal-power crossfades centered on each cut, sample for sample as the Python renderer splices them.
   The picture comes from two muted video elements that take turns: one shows the current stretch, while the other
   waits, already seeked, where the next jump lands, and starts rolling just before the cut. Every animation frame
   reads the audio clock and puts the picture where the sound is, so slow seeks and background tabs correct
   themselves; the sound never waits for the picture. */

export const XFADE = 0.040;      // seconds, centered on each cut
const PREROLL = 1.0;             // the waiting video starts rolling this long before its cut, hidden behind
const SETTLE = 0.5;              // after a cut, the video that went behind waits this long before seeking to its
                                 // next landing, so that seek's decoding doesn't hold up the new picture's first frames
const NUDGE = 0.02, JUMP = 0.25; // drift (s) above which the picture is sped up or slowed down, or seeked

/** The plan's stretches on the sample grid of rate sr: [a, b) in the original, starting at output sample T. */
export function layout(segments, sr) {
  let T = 0;
  return segments.map((s) => {
    const a = Math.round(s.src_start * sr), b = Math.max(a, Math.round(s.src_end * sr));
    const seg = { a, b, T, t0: T / sr, src_start: a / sr, src_end: b / sr };
    T += b - a;
    return seg;
  });
}

/** Equal-power fade over 2h samples, one curve point per sample plus the value after the window (as the Python
    renderer weighs sample i of the window by sin or cos of pi/2 * (i + 0.5) / 2h). */
export function fade(h, rising) {
  const c = new Float32Array(2 * h + 1);
  for (let i = 0; i < 2 * h; i++) {
    const x = (Math.PI / 2) * ((i + 0.5) / (2 * h));
    c[i] = rising ? Math.sin(x) : Math.cos(x);
  }
  c[2 * h] = rising ? 1 : 0;
  return c;
}

/** Schedule the whole splice on ctx (a live or an offline context): output sample 0 plays at context time `when`,
    which should sit on the sample grid. Returns the nodes, to stop them later. */
export function schedule(ctx, buffer, segs, when, out = ctx.destination) {
  const sr = ctx.sampleRate, h = Math.round((XFADE * sr) / 2), nodes = [];
  const up = fade(h, true), down = fade(h, false);
  segs.forEach((s, k) => {
    const lead = k > 0 ? h : 0, tail = k < segs.length - 1 ? h : 0;
    let from = s.a - lead, at = s.T - lead;
    if (from < 0) { at -= from; from = 0; }  // a landing in the first samples: what is missing is silence
    const to = Math.min(s.b + tail, buffer.length);
    if (to <= from) return;
    const src = ctx.createBufferSource(), g = ctx.createGain();
    src.buffer = buffer;
    src.connect(g).connect(out);
    if (lead) {
      g.gain.setValueAtTime(0, when);
      g.gain.setValueCurveAtTime(up, when + (s.T - h) / sr, (2 * h) / sr);
    }
    if (tail) g.gain.setValueCurveAtTime(down, when + (s.T + (s.b - s.a) - h) / sr, (2 * h) / sr);
    src.start(when + at / sr, from / sr, (to - from) / sr);
    nodes.push(src, g);
  });
  return nodes;
}

/** Index of the stretch playing at output time t (seconds). */
export function segAt(segs, t, hint = 0) {
  let k = Math.min(Math.max(hint, 0), segs.length - 1);
  while (k > 0 && segs[k].t0 > t) k--;
  while (k < segs.length - 1 && segs[k + 1].t0 <= t) k++;
  return k;
}

export class Player {
  /** ctx: an AudioContext; buffer: the decoded sound; videos: two video elements on the same file, stacked;
      plan: { segments: [{ src_start, src_end }] }; onEnd: called when the last stretch has played. */
  constructor(ctx, buffer, videos, plan, onEnd = () => {}) {
    Object.assign(this, { ctx, buffer, v: videos, onEnd, nodes: [], when: null, k: 0, ended: false, front: null });
    this.segs = layout(plan.segments, ctx.sampleRate);
    const last = this.segs[this.segs.length - 1];
    this.length = (last.T + last.b - last.a) / ctx.sampleRate;
    for (const v of videos) { v.muted = true; v.playsInline = true; v.preload = "auto"; }
  }

  /** Output time being heard at performance.now() = now, in seconds (before start: 0). */
  time(now = performance.now()) {
    if (this.when == null) return 0;
    const ctx = this.ctx, ts = ctx.getOutputTimestamp ? ctx.getOutputTimestamp() : null;
    let heard;
    if (ts && ts.performanceTime > 0 && ts.contextTime > 0) {
      heard = ts.contextTime + (ctx.state === "running" ? Math.max(0, now - ts.performanceTime) / 1000 : 0);
      heard = Math.min(heard, ctx.currentTime);
    } else {
      heard = ctx.currentTime - (ctx.outputLatency || ctx.baseLatency || 0);
    }
    return Math.min(Math.max(0, heard - this.when), this.length);
  }

  get playing() { return this.when != null && !this.ended && this.ctx.state === "running"; }

  /** Start from the beginning (again, after the end). The sound is scheduled at once; if the browser holds the
      context until a click, it starts then (resume() may stay pending until there is one, so nothing waits on it). */
  start() {
    this.stopSound();
    this.ended = false;
    this.k = 0;
    if (this.ctx.state !== "running") this.ctx.resume().catch(() => {});
    const sr = this.ctx.sampleRate;
    this.when = Math.ceil((this.ctx.currentTime + 0.12) * sr) / sr;  // on the sample grid, a little ahead
    this.nodes = schedule(this.ctx, this.buffer, this.segs, this.when);
    this.frame();
  }

  pause() { if (this.playing) this.ctx.suspend(); for (const v of this.v) v.pause(); }

  resume() {
    if (this.ended) return this.start();
    this.ctx.resume().catch(() => {});
    this.frame();
  }

  stopSound() {
    for (const n of this.nodes) { try { n.stop && n.stop(); } catch { /* never started */ } n.disconnect(); }
    this.nodes = [];
  }

  /** Release everything (the page is going back). */
  close() {
    this.stopSound();
    this.when = null;
    for (const v of this.v) v.pause();
  }

  /** Call every animation frame: put the picture where the sound is. Returns the output time. */
  frame(now = performance.now()) {
    if (this.when == null) return 0;
    const t = this.time(now);
    if (!this.ended && t >= this.length - 1e-3) {
      this.ended = true;
      for (const v of this.v) v.pause();
      this.onEnd();
      return t;
    }
    if (this.ended) return t;
    const k = (this.k = segAt(this.segs, t, this.k));
    const s = this.segs[k], next = this.segs[k + 1];
    const F = this.v[k % 2], G = this.v[(k + 1) % 2];
    if (this.front !== F) {
      F.style.zIndex = "2";
      G.style.zIndex = "1";
      this.front = F;
    }
    this.follow(F, s.src_start + (t - s.t0), false);
    if (next) {
      const lead = next.t0 - t;  // seconds until the cut
      if (lead > PREROLL) this.park(G, t - s.t0 < SETTLE ? null : Math.max(0, next.src_start - PREROLL));
      else this.follow(G, next.src_start - lead, true);
    } else {
      this.park(G, null);
    }
    return t;
  }

  /** Keep v playing at pos (seconds into the original), nudging its rate for small drift and seeking for large;
      a hidden video (rolling toward its cut) is corrected harder, since nobody sees it. */
  follow(v, pos, hidden) {
    if (pos < 0) return this.park(v, 0);  // its landing is in the first instants: wait at the start
    const running = this.playing;
    if (!running) { if (!v.paused) v.pause(); return; }
    const d = v.currentTime - pos;
    const room = hidden ? 0.25 : 0.08;
    if (Math.abs(d) > (hidden ? 0.12 : JUMP)) {
      if (!v.seeking) { v.currentTime = pos + (v.paused ? 0 : 0.03); v.playbackRate = 1; }
    } else if (Math.abs(d) > (hidden ? 0.008 : NUDGE)) {
      v.playbackRate = Math.min(1 + room, Math.max(1 - room, 1 - (hidden ? 6 : 2.5) * d));
    } else if (v.playbackRate !== 1) {
      v.playbackRate = 1;
    }
    if (v.paused) v.play().catch(() => {});
  }

  /** Hold v paused at pos (seconds into the original; null: wherever it is). */
  park(v, pos) {
    if (!v.paused) v.pause();
    if (v.playbackRate !== 1) v.playbackRate = 1;
    if (pos != null && !v.seeking && Math.abs(v.currentTime - pos) > 0.004) v.currentTime = pos;
  }
}
