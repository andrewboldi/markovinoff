/* Signal processing for the in-browser engine: a real FFT, short-time spectra, librosa's Slaney mel filter bank,
   and a semitone filter bank that stands in for the constant-Q transform. */

/** FFT of real input of size n (a power of two), as one complex FFT of size n/2. power(x, out) writes |X_k|^2 and
    mag(x, out) writes |X_k| for k = 0..n/2. */
export function rfft(n) {
  const m = n >> 1, bits = Math.log2(m);
  if (!Number.isInteger(bits) || m < 2) throw new Error(`rfft size must be a power of two, got ${n}`);
  const rev = new Uint32Array(m);
  for (let i = 0; i < m; i++) {
    let r = 0;
    for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
    rev[i] = r;
  }
  const cs = new Float64Array(m >> 1), sn = new Float64Array(m >> 1);  // e^(-2 pi i j / m)
  for (let j = 0; j < m >> 1; j++) { cs[j] = Math.cos((2 * Math.PI * j) / m); sn[j] = -Math.sin((2 * Math.PI * j) / m); }
  const pc = new Float64Array(m + 1), ps = new Float64Array(m + 1);  // e^(-2 pi i k / n), to unpack the halves
  for (let k = 0; k <= m; k++) { pc[k] = Math.cos((2 * Math.PI * k) / n); ps[k] = Math.sin((2 * Math.PI * k) / n); }
  const re = new Float64Array(m), im = new Float64Array(m);

  function transform(x) {
    for (let i = 0; i < m; i++) { const j = rev[i]; re[j] = x[2 * i]; im[j] = x[2 * i + 1]; }
    for (let size = 2; size <= m; size <<= 1) {
      const half = size >> 1, step = m / size;
      for (let s = 0; s < m; s += size) {
        for (let k = 0, w = 0; k < half; k++, w += step) {
          const a = s + k, b = a + half, wr = cs[w], wi = sn[w];
          const tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
          re[b] = re[a] - tr; im[b] = im[a] - ti;
          re[a] += tr; im[a] += ti;
        }
      }
    }
  }

  function each(x, out, f) {
    transform(x);
    for (let k = 0; k <= m; k++) {
      const a = k === m ? 0 : k, b = k === 0 ? 0 : m - k;
      const zr = re[a], zi = im[a], cr = re[b], ci = -im[b];
      const er = (zr + cr) / 2, ei = (zi + ci) / 2, or = (zi - ci) / 2, oi = -(zr - cr) / 2;
      const xr = er + or * pc[k] + oi * ps[k], xi = ei + oi * pc[k] - or * ps[k];
      out[k] = f(xr * xr + xi * xi);
    }
    return out;
  }
  return { n, power: (x, out) => each(x, out, (p) => p), mag: (x, out) => each(x, out, Math.sqrt) };
}

/** Periodic Hann window (scipy's get_window("hann", n), as librosa uses). */
export function hann(n) {
  const w = new Float64Array(n);
  for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n);
  return w;
}

/** Short-time spectra of y as librosa.stft(center=True, pad_mode="constant") frames them: frame t is centered on
    sample t * hop. each(t, spec) gets |X|^2 (power) or |X|, bins 0..nfft/2, in a buffer it must not keep. */
export function frames(y, nfft, hop, each, power = true) {
  const plan = rfft(nfft), win = hann(nfft), half = nfft >> 1;
  const n = 1 + Math.floor(y.length / hop);
  const buf = new Float64Array(nfft), spec = new Float64Array(half + 1);
  for (let t = 0; t < n; t++) {
    const s0 = t * hop - half;
    if (s0 >= 0 && s0 + nfft <= y.length) {
      for (let i = 0; i < nfft; i++) buf[i] = y[s0 + i] * win[i];
    } else {
      for (let i = 0; i < nfft; i++) { const j = s0 + i; buf[i] = j >= 0 && j < y.length ? y[j] * win[i] : 0; }
    }
    if (power) plan.power(buf, spec); else plan.mag(buf, spec);
    each(t, spec);
  }
  return n;
}

const F_SP = 200 / 3, MIN_LOG_HZ = 1000, MIN_LOG_MEL = MIN_LOG_HZ / F_SP, LOGSTEP = Math.log(6.4) / 27;
const hzToMel = (f) => (f < MIN_LOG_HZ ? f / F_SP : MIN_LOG_MEL + Math.log(f / MIN_LOG_HZ) / LOGSTEP);
const melToHz = (m) => (m < MIN_LOG_MEL ? F_SP * m : MIN_LOG_HZ * Math.exp(LOGSTEP * (m - MIN_LOG_MEL)));

/** librosa.filters.mel(sr=sr, n_fft=nfft, n_mels, fmin=0, fmax=sr/2, htk=False, norm="slaney"), as sparse rows:
    [{ lo, w: Float64Array }] where row i weighs FFT bins lo .. lo + w.length - 1. */
export function melBank(sr, nfft, nMels = 128) {
  const nb = 1 + (nfft >> 1), fmax = sr / 2;
  const m0 = hzToMel(0), m1 = hzToMel(fmax), mel = new Float64Array(nMels + 2);
  for (let i = 0; i < nMels + 2; i++) mel[i] = melToHz(m0 + ((m1 - m0) * i) / (nMels + 1));
  const rows = [];
  for (let i = 0; i < nMels; i++) {
    const enorm = 2 / (mel[i + 2] - mel[i]), d0 = mel[i + 1] - mel[i], d1 = mel[i + 2] - mel[i + 1];
    const w = new Float64Array(nb);
    let lo = -1, hi = -1;
    for (let k = 0; k < nb; k++) {
      const f = (k * sr) / nfft;
      const v = Math.max(0, Math.min((f - mel[i]) / d0, (mel[i + 2] - f) / d1)) * enorm;
      if (v > 0) { if (lo < 0) lo = k; hi = k; w[k] = v; }
    }
    rows.push(lo < 0 ? { lo: 0, w: new Float64Array(0) } : { lo, w: w.slice(lo, hi + 1) });
  }
  return rows;
}

/** Apply sparse filter rows to a spectrum. */
export function applyBank(rows, spec, out) {
  for (let i = 0; i < rows.length; i++) {
    const { lo, w } = rows[i];
    let s = 0;
    for (let k = 0; k < w.length; k++) s += w[k] * spec[lo + k];
    out[i] = s;
  }
  return out;
}

/** A semitone filter bank standing in for librosa's constant-Q transform: bin k centered on fmin * 2^(k/12), a
    triangle one semitone wide on either side in log frequency, normalized to a weighted average of the magnitude
    spectrum; a bin narrower than the FFT's spacing reads the spectrum at its center by linear interpolation. */
export function semitoneBank(sr, nfft, fmin, k0, k1) {
  const nb = 1 + (nfft >> 1), df = sr / nfft, rows = [];
  for (let k = k0; k < k1; k++) {
    const fc = fmin * 2 ** (k / 12), lo = Math.max(1, Math.ceil(fc * 2 ** (-1 / 12) / df));
    const hi = Math.min(nb - 1, Math.floor(fc * 2 ** (1 / 12) / df));
    const w = [];
    let sum = 0;
    for (let j = lo; j <= hi; j++) {
      const v = Math.max(0, 1 - 12 * Math.abs(Math.log2((j * df) / fc)));
      w.push(v);
      sum += v;
    }
    if (w.filter((v) => v > 0).length >= 2) {
      rows.push({ lo, w: Float64Array.from(w, (v) => v / sum) });
    } else {
      const x = fc / df, j = Math.min(Math.floor(x), nb - 2), u = x - j;
      rows.push({ lo: j, w: Float64Array.of(1 - u, u) });
    }
  }
  return rows;
}

/** The mean of the channels (librosa.to_mono). */
export function toMono(channels) {
  if (channels.length === 1) return Float32Array.from(channels[0]);
  const n = channels[0].length, out = new Float32Array(n), k = 1 / channels.length;
  for (const c of channels) for (let i = 0; i < n; i++) out[i] += c[i] * k;
  return out;
}

const gcd = (a, b) => (b ? gcd(b, a % b) : a);

/** Zeroth-order modified Bessel function, for the Kaiser window. */
function bessel0(x) {
  let s = 1, term = 1;
  for (let k = 1; k < 64; k++) {
    term *= (x / (2 * k)) ** 2;
    s += term;
    if (term < 1e-17 * s) break;
  }
  return s;
}

/** Resample x from rate `from` to rate `to` (integers, in Hz) with a Kaiser-windowed sinc filter, polyphase: the
    output has ceil(x.length * to / from) samples, as librosa.resample gives. The filter passes up to 94% of the
    lower rate's Nyquist frequency and spans 16 output samples on either side. */
export function resample(x, from, to, { rolloff = 0.94, halfTaps = 16, beta = 8.6 } = {}) {
  if (from === to) return Float32Array.from(x);
  const g = gcd(from, to), L = to / g, M = from / g;  // output n reads input position n * M / L
  const fc = 0.5 * rolloff * Math.min(1, to / from);   // cutoff, in cycles per input sample
  const W = Math.ceil(halfTaps * Math.max(1, from / to)), taps = 2 * W, I0b = bessel0(beta);
  const table = new Float64Array(L * taps);  // phase p (input position frac p / L): weights of x[k0 - W + 1 .. k0 + W]
  for (let p = 0; p < L; p++) {
    let sum = 0;
    for (let j = 0; j < taps; j++) {
      const t = j - W + 1 - p / L, u = t / W;
      const s = t === 0 ? 1 : Math.sin(2 * Math.PI * fc * t) / (2 * Math.PI * fc * t);
      const v = Math.abs(u) >= 1 ? 0 : 2 * fc * s * (bessel0(beta * Math.sqrt(1 - u * u)) / I0b);
      table[p * taps + j] = v;
      sum += v;
    }
    for (let j = 0; j < taps; j++) table[p * taps + j] /= sum;  // every phase passes DC unchanged
  }
  const n = Math.ceil((x.length * to) / from), y = new Float32Array(n), last = x.length;
  for (let i = 0; i < n; i++) {
    const pos = i * M, k0 = Math.floor(pos / L), p = pos - k0 * L, base = p * taps, start = k0 - W + 1;
    let s = 0;
    if (start >= 0 && start + taps <= last) {
      for (let j = 0; j < taps; j++) s += x[start + j] * table[base + j];
    } else {
      for (let j = 0; j < taps; j++) { const k = start + j; if (k >= 0 && k < last) s += x[k] * table[base + j]; }
    }
    y[i] = s;
  }
  return y;
}
