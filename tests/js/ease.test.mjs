/* How the waiting indicator's "about N seconds" follows the estimates (src/markovinoff/static/ease.js): a number a
   person watches should only go down, unless the estimate before was far too low. */
import assert from "node:assert/strict";
import { test } from "node:test";
import { follow } from "../../src/markovinoff/static/ease.js";

test("the first estimate is shown as it is", () => {
  assert.equal(follow(null, 50, 0.016), 50);
});

test("a lower estimate is eased toward", () => {
  const s = follow(46, 36, 0.1);
  assert.ok(s < 46 && s > 36, String(s));
});

test("a modest rise is held, not shown", () => {
  assert.equal(follow(46, 62, 0.1), 46);  // a slower machine than the budget's: 62 after 46 counted down
  assert.equal(follow(5, 9, 0.1), 5);     // "almost done" stays almost done
});

test("a far higher estimate is shown, since the one before was far too low", () => {
  assert.ok(follow(46, 100, 0.1) > 46);
});
