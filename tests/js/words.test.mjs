/* What the page says about a result (src/markovinoff/static/words.js). */
import assert from "node:assert/strict";
import { test } from "node:test";
import { factsText, mmss } from "../../src/markovinoff/static/words.js";

test("times read as minutes and seconds", () => {
  assert.equal(mmss(0), "0:00");
  assert.equal(mmss(59.6), "1:00");
  assert.equal(mmss(619.2), "10:19");
});

test("the facts give the jumps, the new length and the original's", () => {
  assert.equal(factsText({ jumps: [{}, {}, {}, {}, {}, {}], length: 196, total: 155 }),
               "6 jumps  ·  3:16 long  ·  the original is 2:35");
  assert.equal(factsText({ jumps: [{}], length: 200, total: 155 }), "1 jump  ·  3:20 long  ·  the original is 2:35");
});

test("a result made from the beginning of a long video says how much it used", () => {
  assert.equal(factsText({ jumps: [{}, {}, {}], length: 704, total: 600, cropped_from: 1394 }),
               "3 jumps  ·  11:44 long  ·  made from the first 10:00 of a 23:14 video");
});

test("a result with no jumps says why, and what was used of a long video", () => {
  assert.equal(factsText({ jumps: [], length: 155, total: 155 }),
               "No two moments sounded close enough to jump between, so this is the original as it was.");
  assert.equal(factsText({ jumps: [], length: 600, total: 600, cropped_from: 1394 }),
               "No two moments sounded close enough to jump between, so this is the first 10:00 as it was.");
});
