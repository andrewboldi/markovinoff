/* Markovinoff's page: paste a link or drop a file, wait (gently), then watch the new version with its band:
   the original's timeline, every jump as an arc, the next jump bright, and a playhead on the original.
   As plain files (config.js says "browser") the page does the work itself: the engine runs in a worker and the
   live player plays the jumps from the file; served by the local command, the server does it and sends a video. */
import { COMMAND, MODE } from "./config.js";
import { toMono } from "./engine/dsp.js";
import { expectedSeconds } from "./engine/engine.js";
import { follow } from "./ease.js";
import { Player } from "./player.js";
import { factsText, mmss } from "./words.js";

const BROWSER = MODE === "browser";

const $ = (s) => document.querySelector(s);
const body = document.body, stage = $("#stage"), frame = $("#frame"), video = $("#video"), video2 = $("#video2");
const form = $("#form"), urlIn = $("#url"), fileIn = $("#file"), rule = $("#rule"), msg = $("#msg"), note = $("#note");
const what = $("#what"), etaEl = $("#eta"), fill = $("#fill"), why = $("#why");
const band = $("#band"), facts = $("#facts"), playBtn = $("#play"), dl = $("#download");
const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
const FONT = getComputedStyle(document.documentElement).getPropertyValue("--serif").trim() || "serif";
const JOB_HASH = /^#([0-9a-f]{12})$/;
const css = getComputedStyle(document.documentElement);
const INK = "#2a251e", PANEL = "#ece4d5", RULE = css.getPropertyValue("--rule").trim() || "#cfc4b2";
const GOLD = "156,111,34", CORE = "110,76,18", TEAL = "29,107,119", PAGE = "246,241,231";
const BAR = "#d6ccba", MUTED = "#8a7f70";
const INFO = { youtube: true, max_minutes: 10, max_upload_mb: 500, command: "" };
const VIDEO_EXT = /\.(mp4|mov|m4v|mkv|webm|avi|mpe?g|3gp|ogv|wmv|flv)$/i;
const LINK = /^(https?:\/\/)?([a-z0-9-]+\.)*(youtube\.com|youtu\.be)\//i;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const smooth = (x) => { x = clamp(x, 0, 1); return x * x * (3 - 2 * x); };

/** Seconds left, as a person would say it; rounded so it changes rarely. */
function etaText(s) {
  if (s == null) return "";
  if (s < 8) return "almost done";
  if (s < 50) return `about ${Math.max(10, Math.round(s / 5) * 5)} seconds`;
  if (s < 90) return "about a minute";
  return `about ${Math.round(s / 60)} minutes`;
}

/** Where in the original the new version is at time t: segments play back to back. */
function outToSrc(segments, t) {
  let T = 0;
  for (const s of segments) {
    const n = s.src_end - s.src_start;
    if (t < T + n) return s.src_start + (t - T);
    T += n;
  }
  return segments.length ? segments[segments.length - 1].src_end : 0;
}

/** The jump still ahead at time t (a jump counts as taken on its own frame), or -1. */
const nextJump = (jumps, t) => jumps.findIndex((j) => j.t_out > t);

let run = 0;      // bumps on every new visit to the stage, so callbacks from an older one stop
let job = null;   // { id, plan, done }
let live = null;  // in the browser: { worker, player, url }
let actx = null;  // in the browser: one AudioContext for the page's life
let aspect = 16 / 9;

/* ------------------------------------------------------------------ the waiting indicator */

const ind = { on: false };

function indicatorStart() {
  Object.assign(ind, { on: true, t0: performance.now(), last: 0, f: 0, eta: null, etaAt: 0, shown: null,
                       done: false, text: "", cand: "", since: 0 });
  fill.style.width = "0%";
  for (const el of [what, etaEl]) { el.textContent = ""; el.dataset.want = ""; el.classList.remove("swap"); }
  requestAnimationFrame(indicatorTick);
}

function setEta(seconds) {
  if (seconds == null) { ind.eta = null; ind.shown = null; return; }
  ind.eta = seconds;
  ind.etaAt = performance.now();
}

/** Cross-fade a line of text to a new value. */
function swap(el, text) {
  if (el.dataset.want === text) return;
  el.dataset.want = text;
  el.classList.add("swap");
  clearTimeout(el._t);
  el._t = setTimeout(() => { el.textContent = text; el.classList.remove("swap"); }, 320);
}

function indicatorTick(now) {
  if (!ind.on) return;
  const dt = ind.last ? Math.min(0.1, (now - ind.last) / 1000) : 0;
  ind.last = now;
  const elapsed = (now - ind.t0) / 1000;
  if (ind.eta != null) {  // count down between reports, and follow each new one down (ease.js)
    ind.shown = follow(ind.shown, Math.max(0, ind.eta - (now - ind.etaAt) / 1000), dt);
  }
  const target = ind.done ? 1
    : ind.shown != null ? Math.min(0.97, elapsed / (elapsed + ind.shown + 1))
    : 0.05 * (1 - Math.exp(-elapsed / 12));
  if (target > ind.f) ind.f += (target - ind.f) * (1 - Math.exp(-dt / (ind.done ? 0.25 : 0.8)));  // never back
  fill.style.width = `${(ind.f * 100).toFixed(2)}%`;
  const t = ind.done ? ind.text : etaText(ind.shown);
  if (t !== ind.cand) { ind.cand = t; ind.since = now; }
  if (ind.cand !== ind.text && (!ind.text || now - ind.since > 1200)) { ind.text = ind.cand; swap(etaEl, ind.text); }
  requestAnimationFrame(indicatorTick);
}

/* ------------------------------------------------------------------ layout and the opening */

function geometry(a) {
  const vw = innerWidth, vh = innerHeight, small = vw < 640;
  const top = Math.max(50, vh * 0.075), bandH = small ? 104 : 132, factsH = 34, bottom = Math.max(12, vh * 0.02);
  const availW = Math.min(vw - 2 * Math.max(14, vw * 0.035), 1760);
  const availH = Math.max(140, vh - top - bandH - factsH - bottom);
  const w = Math.min(availW, availH * a), h = w / a;
  const fl = (vw - w) / 2, ft = top + (availH - h) / 2;
  const bw = Math.min(availW, Math.max(w, 520));
  return { frame: { left: fl, top: ft, width: w, height: h },
           band: { left: (vw - bw) / 2, top: ft + h + 2, width: bw, height: bandH },
           factsTop: ft + h + 2 + bandH };
}

function place(el, r) { for (const k in r) el.style[k] = `${r[k]}px`; }

function lay(a = aspect) {
  const g = geometry(a);
  place(frame, g.frame);
  place(band, g.band);
  facts.style.top = `${g.factsTop}px`;
  const dpr = Math.min(devicePixelRatio || 1, 3);
  band.width = Math.round(g.band.width * dpr);
  band.height = Math.round(g.band.height * dpr);
  Object.assign(band, { _dpr: dpr, _w: g.band.width, _h: g.band.height });
  return g;
}

/** clip-path that shows only the box r (in page coordinates) of a frame at f. */
function insetOf(r, f) {
  const v = [r.top - f.top, f.left + f.width - r.right, f.top + f.height - r.bottom, r.left - f.left];
  return `inset(${v.map((x) => `${Math.max(0, x).toFixed(1)}px`).join(" ")} round 1px)`;
}

/** The frame at rest, as a clip-path: the opening ends, and the closing starts, on the frame's own corners. */
const wholeFrame = () => `inset(0px 0px 0px 0px round ${getComputedStyle(frame).borderTopLeftRadius})`;

function ruleBox(dy = 0) {
  const r = rule.getBoundingClientRect();
  return { top: r.top + dy, bottom: r.bottom + dy, left: r.left, right: r.right };
}

/** The page glides up; the underline lifts with it, then opens into the frame. */
function openStage(my, instant = false) {
  stage.hidden = false;
  body.classList.remove("landing");
  frame.getAnimations().forEach((a) => a.cancel());
  frame.className = "";
  stage.classList.remove("playing", "ready");
  playBtn.hidden = true;
  dl.hidden = true;
  aspect = 16 / 9;
  const g = lay(aspect);
  const r = ruleBox(), seed = getComputedStyle(rule).backgroundColor;  // ink when the box has focus
  body.classList.add("away");
  frame.style.visibility = "visible";
  let opened;
  if (reduce || instant) {
    opened = frame.animate([{ opacity: 0 }, { opacity: 1 }], { duration: reduce ? 200 : 600 }).finished;
  } else {
    const lift = innerHeight * 0.06, ms = 1350;
    opened = frame.animate([
      { clipPath: insetOf(r, g.frame), easing: "cubic-bezier(.45,0,.55,1)" },
      { clipPath: insetOf({ ...r, top: r.top - lift, bottom: r.bottom - lift }, g.frame), offset: 0.3,
        easing: "cubic-bezier(.7,0,.2,1)" },
      { clipPath: wholeFrame() },
    ], { duration: ms }).finished;
    frame.animate([{ backgroundColor: seed }, { backgroundColor: seed, offset: 0.3 },
                   { backgroundColor: PANEL, offset: 0.5 }, { backgroundColor: PANEL }], { duration: ms });
  }
  opened.then(() => { if (my === run) frame.classList.add("lifted"); }, () => {});
  setTimeout(() => {
    if (my !== run) return;
    if (!frame.classList.contains("failed")) frame.classList.add("waiting");
    stage.classList.add("ready");
  }, reduce || instant ? 150 : 1050);
}

/** Back to the start: the frame folds back into the underline as the page glides down. */
function goHome() {
  const my = ++run, left = job;
  ind.on = false;
  if (left && left.id && !left.done) fetch(`api/jobs/${left.id}`, { method: "DELETE", keepalive: true }).catch(() => {});
  job = null;
  const was = live;
  live = null;
  if (was && was.worker) was.worker.terminate();
  if (was && was.player) was.player.close();
  video.pause();
  stage.classList.remove("playing", "ready");
  playBtn.hidden = true;
  frame.classList.remove("showing", "waiting", "failed", "lifted");
  history.replaceState(null, "", location.pathname + location.search);
  const finish = () => {
    if (my !== run) return;
    body.classList.remove("landing");
    frame.style.visibility = "hidden";
    stage.hidden = true;
    for (const v of [video, video2]) { v.removeAttribute("src"); v.load(); v.style.zIndex = ""; }
    video2.hidden = true;
    if (was && was.url) URL.revokeObjectURL(was.url);
  };
  if (reduce || stage.hidden) {
    body.classList.remove("away");
    finish();
  } else {
    const f = frame.getBoundingClientRect();
    const r = ruleBox(innerHeight * 0.07);  // where the underline rests once the page is back down
    const end = INFO.youtube ? INK : RULE;   // the box gets focus again where there is one to type in
    frame.getAnimations().forEach((a) => a.cancel());
    body.classList.add("landing");
    frame.animate([
      { clipPath: wholeFrame(), easing: "cubic-bezier(.6,0,.3,1)" },
      { clipPath: insetOf(r, { left: f.left, top: f.top, width: f.width, height: f.height }) },
    ], { duration: 800, fill: "forwards" }).finished.then(finish, finish);
    frame.animate([{ backgroundColor: PANEL }, { backgroundColor: PANEL, offset: 0.55 },
                   { backgroundColor: end, offset: 0.9 }, { backgroundColor: end }], { duration: 800, fill: "forwards" });
    setTimeout(() => { if (my === run) body.classList.remove("away"); }, 200);
  }
  setTimeout(() => { if (my === run && INFO.youtube) urlIn.focus({ preventScroll: true }); }, 700);
}

/* ------------------------------------------------------------------ a job, start to finish */

function nudge(text) {
  msg.textContent = text;
  msg.classList.add("on");
  form.classList.remove("shake");
  void form.offsetWidth;  // restart the animation
  form.classList.add("shake");
}

async function begin(src) {
  msg.classList.remove("on");
  const my = ++run;
  job = { id: null, plan: null, done: false };
  openStage(my);
  indicatorStart();
  if (BROWSER) return listen(src.file, src.duration, my);
  swap(what, src.file ? "sending the video" : "starting");
  let id;
  try {
    id = src.file ? await upload(src.file, my) : await post({ url: src.url });
  } catch (err) {
    if (my === run) fail(err.message);
    return;
  }
  if (my !== run) {  // they left while it was uploading
    fetch(`api/jobs/${id}`, { method: "DELETE", keepalive: true }).catch(() => {});
    return;
  }
  job.id = id;
  history.replaceState(null, "", `#${id}`);
  poll(id, my);
}

function detail(j, status) {
  if (j && typeof j.detail === "string") return j.detail;
  if (status === 413) return "That file is too large.";
  return "Something went wrong. Try another video?";
}

function upload(file, my) {
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest(), t0 = performance.now();
    x.open("POST", "api/jobs");
    x.responseType = "json";
    x.upload.onprogress = (e) => {
      if (my !== run || !e.lengthComputable || !e.loaded) return;
      const s = (performance.now() - t0) / 1000;
      if (s > 0.6) setEta(((e.total - e.loaded) / e.loaded) * s);
    };
    x.onload = () => (x.status === 200 && x.response && x.response.id
      ? resolve(x.response.id) : reject(new Error(detail(x.response, x.status))));
    x.onerror = () => reject(new Error("The upload didn't go through. Check the connection and try again."));
    const fd = new FormData();
    fd.append("file", file, file.name);
    x.send(fd);
  });
}

async function post(fields) {
  const fd = new FormData();
  for (const k in fields) fd.append(k, fields[k]);
  let r;
  try {
    r = await fetch("api/jobs", { method: "POST", body: fd });
  } catch {
    throw new Error("Couldn't reach Markovinoff. Is it still running?");
  }
  const j = await r.json().catch(() => null);
  if (!r.ok || !j || !j.id) throw new Error(detail(j, r.status));
  return j.id;
}

async function poll(id, my) {
  let misses = 0;
  while (my === run) {
    let s = null;
    try {
      const r = await fetch(`api/jobs/${id}`, { cache: "no-store" });
      if (r.status === 404) {
        if (my === run) fail("This one is gone: results are kept for an hour.");
        return;
      }
      s = await r.json();
      misses = 0;
    } catch {
      if (++misses > 20) {
        if (my === run) fail("Lost touch with Markovinoff. Is it still running?");
        return;
      }
    }
    if (my !== run) return;
    if (s) {
      if (s.state === "done") return reveal(id, my);
      if (s.state === "error") return fail(s.error);
      swap(what, s.label || "working");
      setEta(s.eta);
    }
    await sleep(s ? 700 : 1500);
  }
}

function loaded(v, ms = 45000) {
  return new Promise((resolve) => {
    const end = (ok) => { clearTimeout(t); v.removeEventListener("loadeddata", yes); v.removeEventListener("error", no); resolve(ok); };
    const yes = () => end(true), no = () => end(false), t = setTimeout(no, ms);
    v.addEventListener("loadeddata", yes);
    v.addEventListener("error", no);
  });
}

async function reveal(id, my) {
  job.done = true;
  let plan = null;
  try {
    const r = await fetch(`api/jobs/${id}/plan`, { cache: "no-store" });
    if (r.ok) plan = await r.json();
  } catch { /* the video still plays without its band */ }
  if (my !== run) return;
  job.plan = plan;
  ind.done = true;
  swap(what, "ready");
  const ready = loaded(video);
  video.src = `api/jobs/${id}/video`;
  if (!(await ready)) {
    if (my === run) fail("The new version didn't load. Try again?");
    return;
  }
  if (!(await present(plan, my))) return;
  dl.href = video.src;
  dl.hidden = false;
  try {
    await video.play();
  } catch {
    playBtn.hidden = false;  // the browser wants a click before sound
  }
}

/** The line finishes, the frame takes the video's shape, and the video fades in over its band. */
async function present(plan, my) {
  await sleep(650);  // let the line finish
  if (my !== run) return false;
  ind.on = false;
  const a = video.videoWidth && video.videoHeight ? video.videoWidth / video.videoHeight : 16 / 9;
  const reshape = Math.abs(a - aspect) > 0.02;  // the frame takes the video's shape first
  aspect = a;
  frame.classList.remove("waiting");
  frame.classList.add("morph");
  lay(aspect);
  facts.textContent = factsText(plan);
  await sleep(reduce ? 50 : reshape ? 750 : 350);
  if (my !== run) return false;
  frame.classList.remove("morph");
  frame.classList.add("showing");
  stage.classList.add("playing");
  bandLoop(my);
  return true;
}

/* ------------------------------------------------------------------ in the browser */

/** The page's AudioContext. Made on the first video; until the page has had a click it may be held (suspended). */
function audio() {
  if (!actx) actx = new AudioContext({ latencyHint: "playback" });
  return actx;
}

const LOST = "Something went wrong while listening to this one. Try another video?";

/** A copy of the first `seconds` of an AudioBuffer. */
function firstSeconds(buffer, seconds) {
  const n = Math.min(buffer.length, Math.ceil(seconds * buffer.sampleRate));
  const out = audio().createBuffer(buffer.numberOfChannels, n, buffer.sampleRate);
  for (let c = 0; c < buffer.numberOfChannels; c++) out.copyToChannel(buffer.getChannelData(c).subarray(0, n), c);
  return out;
}

/** Decode the sound, hand it to the engine in a worker, and show the result when it comes back. */
async function listen(file, duration, my) {
  swap(what, "reading the video");
  const limit = INFO.max_minutes * 60;
  // reading the file takes about 0.4% of its length; the engine works on at most the first `limit` seconds
  if (duration) setEta(expectedSeconds(Math.min(duration, limit)) + 0.004 * duration);
  let buffer;
  try {
    const bytes = await file.arrayBuffer();
    if (my !== run) return;
    buffer = await audio().decodeAudioData(bytes);
  } catch {
    if (my === run) fail("This video has no sound, or sound this browser can't decode.");
    return;
  }
  if (my !== run) return;
  const whole = Math.min(buffer.duration, duration || Infinity), total = Math.min(whole, limit);
  if (buffer.duration > total + 1) buffer = firstSeconds(buffer, total);  // the rest of a long video's sound is freed
  const mono = toMono(Array.from({ length: buffer.numberOfChannels }, (_, c) => buffer.getChannelData(c)));
  const worker = new Worker(new URL("./engine/worker.js", import.meta.url), { type: "module" });
  const t0 = performance.now();
  live = { worker, player: null, url: null };
  worker.onmessage = ({ data }) => {
    if (my !== run) return;
    if (data.type === "progress") {
      swap(what, data.label);
      const s = (performance.now() - t0) / 1000;
      if (data.f > 0.04 && s > 0.5) setEta((s * (1 - data.f)) / data.f);
      return;
    }
    worker.terminate();
    live.worker = null;
    if (data.type === "done") {
      data.plan.cropped_from = whole > total + 1 ? whole : null;
      return revealHere(file, buffer, data.plan, my);
    }
    if (data.detail) console.error(data.detail);
    fail(data.message || LOST);
  };
  worker.onerror = (e) => {
    if (my !== run) return;
    console.error(e.message);
    fail(LOST);
  };
  worker.postMessage({ mono, rate: buffer.sampleRate, total }, [mono.buffer]);
}

async function revealHere(file, buffer, plan, my) {
  job.done = true;
  job.plan = plan;
  ind.done = true;
  swap(what, "ready");
  live.url = URL.createObjectURL(file);
  video2.hidden = false;
  const ready = [loaded(video), loaded(video2)];
  video.src = video2.src = live.url;
  if (!(await Promise.all(ready)).every(Boolean)) {
    if (my === run) fail("The video didn't load. Try again?");
    return;
  }
  if (!(await present(plan, my))) return;
  live.player = new Player(audio(), buffer, [video, video2], plan, () => { playBtn.hidden = false; });
  live.player.start();
  setTimeout(() => { if (my === run && audio().state !== "running") playBtn.hidden = false; }, 500);  // needs a click
}

function fail(text) {
  ind.on = false;
  why.textContent = text || "Something went wrong. Try another video?";
  frame.classList.remove("waiting", "showing");
  frame.classList.add("failed");
  stage.classList.add("ready");
}

/** Come back to a result after a reload (results are kept for an hour). */
function resume(id) {
  const my = ++run;
  job = { id, plan: null, done: false };
  openStage(my, true);
  indicatorStart();
  swap(what, "checking on it");
  poll(id, my);
}

/* ------------------------------------------------------------------ the band */

function bandLoop(my) {
  const step = () => {
    if (my !== run) return;
    drawBand(BROWSER ? (live && live.player ? live.player.frame() : 0) : video.currentTime);
    requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function drawBand(t) {
  const ctx = band.getContext("2d"), W = band._w, H = band._h, p = job && job.plan;
  ctx.setTransform(band._dpr, 0, 0, band._dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  if (!p || !p.total) return;
  const small = W < 600, pad = small ? 40 : 50, x0 = pad, w = W - 2 * pad, y = H - 26, base = y - 5;
  const hmax = Math.max(16, base - 36);
  const X = (s) => x0 + (w * s) / p.total;
  const hh = (a, b) => Math.min(hmax, 0.32 * Math.abs(X(b) - X(a)) + 6);
  const pt = (a, b, u) => [X(a) + (X(b) - X(a)) * u, base - hh(a, b) * Math.sin(Math.PI * u)];
  const arc = (a, b, rgb, alpha, width) => {
    if (alpha <= 0.003) return;
    ctx.beginPath();
    for (let i = 0; i <= 64; i++) {
      const [px, py] = pt(a, b, i / 64);
      if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py);
    }
    ctx.strokeStyle = `rgba(${rgb},${alpha})`;
    ctx.lineWidth = width;
    ctx.lineCap = "round";
    ctx.stroke();
  };
  const dot = (x, yy, r, color) => { ctx.beginPath(); ctx.arc(x, yy, r, 0, 2 * Math.PI); ctx.fillStyle = color; ctx.fill(); };

  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(x0, y - 2, w, 4, 2); else ctx.rect(x0, y - 2, w, 4);
  ctx.fillStyle = BAR;
  ctx.fill();
  ctx.font = `${small ? 11 : 12}px ${FONT}`;
  ctx.fillStyle = MUTED;
  ctx.textBaseline = "middle";
  ctx.textAlign = "right";
  ctx.fillText("0:00", x0 - 9, y + 0.5);
  ctx.textAlign = "left";
  ctx.fillText(mmss(p.total), x0 + w + 9, y + 0.5);

  const J = p.jumps, nxt = nextJump(J, t);
  let act = -1;
  J.forEach((j, i) => { if (j.t_out <= t && t < j.t_out + 2.2) act = i; });
  J.forEach((j, i) => {  // taken jumps dim, later ones faint
    if (i !== nxt) arc(j.src_from, j.src_to, GOLD, j.t_out <= t ? 0.45 : 0.2, j.t_out <= t ? 1.4 : 1);
  });
  if (act >= 0) {  // the jump just taken flashes, and a dot rides it to where it lands
    const j = J[act], u = (t - j.t_out) / 2.2, g = 1 - smooth((u - 0.5) / 0.5);
    arc(j.src_from, j.src_to, GOLD, 0.28 * g, 9);
    arc(j.src_from, j.src_to, CORE, g, 2.4);
    const v = smooth(u / 0.18);
    if (v < 1) dot(...pt(j.src_from, j.src_to, v), 4.5, `rgb(${TEAL})`);
  }
  if (nxt >= 0) {  // the next jump: bright, a ring where it takes off, an arrowhead where it lands, a label
    const j = J[nxt], a = j.src_from, b = j.src_to;
    const k = smooth((t - (nxt ? J[nxt - 1].t_out : 0)) / 0.6);
    arc(a, b, CORE, 0.2 + 0.8 * k, 1 + 1.6 * k);
    if (k > 0.003) {
      const x1 = X(a), x2 = X(b), ang = Math.atan2(Math.PI * hh(a, b), x2 - x1), sz = small ? 8 : 10;
      ctx.beginPath();
      ctx.moveTo(x2, base);
      ctx.lineTo(x2 - sz * Math.cos(ang - 0.45), base - sz * Math.sin(ang - 0.45));
      ctx.lineTo(x2 - sz * Math.cos(ang + 0.45), base - sz * Math.sin(ang + 0.45));
      ctx.closePath();
      ctx.fillStyle = `rgba(${CORE},${k})`;
      ctx.fill();
      ctx.beginPath();
      ctx.arc(x1, y, 4.5, 0, 2 * Math.PI);
      ctx.strokeStyle = `rgba(${CORE},${k})`;
      ctx.lineWidth = 1.6;
      ctx.stroke();
      const [px, py] = pt(a, b, 0.5), label = `next jump: ${b < a ? "back" : "ahead"} to ${mmss(b)}`;
      ctx.font = `${small ? 12 : 13}px ${FONT}`;
      const tw = ctx.measureText(label).width;
      const lx = clamp(px, x0 + tw / 2 + 4, x0 + w - tw / 2 - 4), ly = py - 13;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(lx - tw / 2 - 6, ly - 9, tw + 12, 18, 4); else ctx.rect(lx - tw / 2 - 6, ly - 9, tw + 12, 18);
      ctx.fillStyle = `rgba(${PAGE},${0.85 * k})`;
      ctx.fill();
      ctx.fillStyle = `rgba(${CORE},${k})`;
      ctx.textAlign = "center";
      ctx.fillText(label, lx, ly + 0.5);
    }
  }
  const x = X(outToSrc(p.segments, t));  // the playhead, on the original's timeline
  ctx.lineCap = "round";
  for (const [color, width] of [[`rgba(${TEAL},0.22)`, 6], [`rgb(${TEAL})`, 2]]) {
    ctx.beginPath();
    ctx.moveTo(x, y - 13);
    ctx.lineTo(x, y + 13);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
  }
  dot(x, y, 3.4, `rgb(${TEAL})`);
}

/* ------------------------------------------------------------------ input */

async function localDuration(f) {
  return new Promise((resolve) => {
    const v = document.createElement("video"), url = URL.createObjectURL(f);
    let settled = false;
    const end = (d) => {
      if (settled) return;
      settled = true;
      URL.revokeObjectURL(url);
      v.removeAttribute("src");
      resolve(d);
    };
    v.preload = "metadata";
    v.onloadedmetadata = () => end(Number.isFinite(v.duration) ? v.duration : null);
    v.onerror = () => end(null);  // a format this browser can't open: the server will judge it
    setTimeout(() => end(null), 4000);
    v.src = url;
  });
}

async function pick(f) {
  if (!(f.type.startsWith("video/") || VIDEO_EXT.test(f.name))) return nudge("That isn't a video file.");
  if (f.size > INFO.max_upload_mb * 1e6) return nudge(`That file is larger than ${INFO.max_upload_mb} MB.`);
  if (BROWSER) audio();  // made while the drop or the click is still fresh
  const d = await localDuration(f);
  if (BROWSER && !d) return nudge("This browser can't play that video. MP4 and WebM files work best.");
  begin({ file: f, duration: d });
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  if (!INFO.youtube) return fileIn.click();
  const s = urlIn.value.trim();
  if (!s) return nudge("Paste a YouTube link, or drop a video file here.");
  if (!LINK.test(s)) return nudge("That doesn't look like a YouTube link.");
  begin({ url: s });
});
urlIn.addEventListener("input", () => msg.classList.remove("on"));
urlIn.addEventListener("click", () => { if (!INFO.youtube) fileIn.click(); });
fileIn.addEventListener("change", () => {
  const f = fileIn.files[0];
  fileIn.value = "";
  if (f) pick(f);
});

let depth = 0;
const hasFiles = (e) => e.dataTransfer && [...e.dataTransfer.types].includes("Files");
addEventListener("dragenter", (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  depth++;
  body.classList.add("dragging");
});
addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
addEventListener("dragleave", (e) => {
  if (hasFiles(e) && --depth <= 0) { depth = 0; body.classList.remove("dragging"); }
});
addEventListener("drop", (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  depth = 0;
  body.classList.remove("dragging");
  if (!body.classList.contains("away") && e.dataTransfer.files[0]) pick(e.dataTransfer.files[0]);
});

function toggle() {
  if (!stage.classList.contains("playing")) return;
  if (BROWSER) {
    const p = live && live.player;
    if (!p) return;
    if (p.playing) {
      p.pause();
      playBtn.hidden = false;
    } else {
      p.resume();  // after the end, it starts again
      playBtn.hidden = true;
    }
    return;
  }
  if (video.paused) video.play().catch(() => { playBtn.hidden = false; });
  else video.pause();
}
for (const v of [video, video2]) v.addEventListener("click", toggle);
if (!BROWSER) {  // the live player pauses and plays its two videos itself, at every cut
  video.addEventListener("pause", () => { if (stage.classList.contains("playing")) playBtn.hidden = false; });
  video.addEventListener("play", () => { playBtn.hidden = true; });
}
playBtn.addEventListener("click", toggle);
addEventListener("keydown", (e) => {
  if (e.code === "Space" && stage.classList.contains("playing") && !e.target.closest("input, button, a")) {
    e.preventDefault();
    toggle();
  }
});
$("#back").addEventListener("click", goHome);
$("#retry").addEventListener("click", goHome);
addEventListener("resize", () => { if (!stage.hidden) lay(); });
addEventListener("hashchange", () => {  // a result's link opened in a tab already on this page
  const m = !BROWSER && location.hash.match(JOB_HASH);
  if (m && (!job || job.id !== m[1])) resume(m[1]);
});

async function init() {
  if (BROWSER) {
    Object.assign(INFO, { youtube: false, max_minutes: 10, max_upload_mb: 1000, command: COMMAND });
  } else {
    try {
      Object.assign(INFO, await (await fetch("api/info")).json());
    } catch { /* keep the defaults */ }
  }
  note.replaceChildren();
  const line = (text) => { const s = document.createElement("span"); s.textContent = text; note.append(s); return s; };
  if (INFO.youtube) {
    line(`Videos over ${INFO.max_minutes} minutes are cut to their first ${INFO.max_minutes}. Everything runs on this computer.`);
  } else {
    urlIn.readOnly = true;
    urlIn.placeholder = "Drop a video here";
    urlIn.setAttribute("aria-label", "Choose a video file");
    if (BROWSER) {
      line(`Videos over ${INFO.max_minutes} minutes are cut to their first ${INFO.max_minutes}. It all happens in this page: the video never leaves your computer.`);
      line("YouTube links, and a video file of the result, work when it runs on your own computer, with one command:");
    } else {
      line(`Videos over ${INFO.max_minutes} minutes are cut to their first ${INFO.max_minutes}; each one is deleted from this server within an hour.`);
      line("YouTube links work when it runs on your own computer, with one command:");
    }
    const code = document.createElement("code");
    code.textContent = INFO.command;
    note.append(code);
  }
  if (INFO.youtube && matchMedia("(max-width: 520px)").matches) urlIn.placeholder = "Paste a YouTube link";
  if (document.fonts) document.fonts.load(`12px ${FONT}`).catch(() => {});
  const m = !BROWSER && location.hash.match(JOB_HASH);
  if (m) resume(m[1]);
  else if (INFO.youtube) urlIn.focus({ preventScroll: true });
}
init();
