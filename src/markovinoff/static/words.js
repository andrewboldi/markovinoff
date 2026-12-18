/* What the page says about a result. */

/** Seconds as m:ss. */
export function mmss(s) {
  s = Math.round(s);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

/** The line under a result: its jumps and length, and the original's (or how much of a long one was used). */
export function factsText(p) {
  if (!p) return "";
  const n = p.jumps.length, cropped = p.cropped_from > p.total;
  if (!n) {
    const what = cropped ? `the first ${mmss(p.total)}` : "the original";
    return `No two moments sounded close enough to jump between, so this is ${what} as it was.`;
  }
  const source = cropped ? `made from the first ${mmss(p.total)} of a ${mmss(p.cropped_from)} video`
                         : `the original is ${mmss(p.total)}`;
  return `${n} jump${n === 1 ? "" : "s"}  ·  ${mmss(p.length)} long  ·  ${source}`;
}
