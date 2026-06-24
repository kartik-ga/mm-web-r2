// Keyboard -> matcher. w/s speed +/-, a/d turn, j jump, c squat, space stop.
import type { Matcher } from "./matcher";

const DRIVE = new Set(["w", "a", "s", "d", "j", "c"]);

export function attachKeyboard(matcher: Matcher, onChange?: () => void): void {
  window.addEventListener("keydown", (e) => {
    if (e.repeat) return;
    const k = e.key === " " ? " " : e.key.toLowerCase();
    if (k === " " || DRIVE.has(k)) {
      matcher.feedKey(k);
      onChange?.();
      e.preventDefault();
    }
  });
}
