/* How the waiting indicator's "about N seconds" follows the estimates as they come in: it counts down with the
   latest one and eases toward it, but holds rather than show a modest rise, so the number a person watches only
   goes down, unless the estimate before was far too low. */

/** shown: the seconds on screen (null before the first estimate); left: the latest estimate, counted down to now;
    dt: seconds since the last frame. Returns the seconds to show now. */
export function follow(shown, left, dt) {
  if (shown == null) return left;
  if (left >= shown && left <= 1.4 * shown + 5) return shown;
  return shown + (left - shown) * (1 - Math.exp(-dt / 1.2));
}
