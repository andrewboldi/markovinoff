/* The analysis, off the page's thread: { mono, rate, total } in, progress and then the plan out. */
import { remix, UserError } from "./engine.js";

self.onmessage = ({ data }) => {
  try {
    const plan = remix(data.mono, data.rate, data.total, (label, f) => self.postMessage({ type: "progress", label, f }));
    self.postMessage({ type: "done", plan });
  } catch (e) {
    const plain = e instanceof UserError;  // a reason to give the person, not a fault to log
    self.postMessage({ type: "error", message: plain ? e.message : null, detail: plain ? null : String((e && e.stack) || e) });
  }
};
