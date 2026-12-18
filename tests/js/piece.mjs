/* The synthetic piece of tests/conftest.py, in JavaScript: sections A B A C of 16 notes each, the second A an exact
   copy of the first, so the engine has something to jump between (A's two copies start 11.2 s apart). D shares no
   passage with the others: A B C D is a piece that never repeats itself. */
export const A = [60, 64, 67, 72, 67, 64, 62, 65, 69, 74, 69, 65, 64, 67, 71, 76];
export const B = [57, 52, 55, 59, 62, 59, 55, 52, 53, 57, 60, 64, 60, 57, 53, 50];
export const C = [70, 66, 63, 58, 61, 66, 70, 73, 75, 72, 68, 63, 66, 61, 58, 54];
export const D = [62, 69, 73, 66, 59, 71, 64, 68, 61, 75, 57, 70, 65, 60, 72, 67];

export function piece(sr = 22050, ioi = 0.35, sections = [A, B, A, C]) {
  const L = Math.floor(1.2 * sr), step = Math.round(ioi * sr), notes = [];
  let s0 = Math.floor(0.5 * sr);
  for (const sec of sections) {
    sec.forEach((m, k) => notes.push([s0 + k * step, m]));
    s0 += sec.length * step;
  }
  const y = new Float32Array(s0 + Math.floor(1.5 * sr));
  for (const [i, m] of notes) {
    const f0 = 440 * 2 ** ((m - 69) / 12);
    for (let n = 0; n < L && i + n < y.length; n++) {
      const t = n / sr, env = Math.exp(-3 * t) * (1 - Math.exp(-t * 400));
      let v = 0;
      for (let h = 0; h < 4; h++) v += 0.55 ** h * Math.sin(2 * Math.PI * f0 * (h + 1) * t);
      y[i + n] += 0.25 * env * v;
    }
  }
  return y;
}

export const A_APART = 16 * 0.35 * 2;  // seconds between the two copies of A
