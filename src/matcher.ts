// TypeScript port of R2MotionMatcher + KeyboardCommand (src/ga_mjlab/eval/keyboard_motion_matcher_r2.py).
// Physics-independent: given the same keys, it must reproduce the Python animFrame sequence and
// future-joint-frame command (verified against tests/golden_trace.json). Exact brute-force NN
// (||x-q||^2 = ||x||^2 - 2 x·q + ||q||^2, argmin on squared dist) over the flat searchable set.

import type { MotionDb } from "./types";
import { SKILL_JUMP, SKILL_SQUAT } from "./types";

const TURN_STEP = (30 * Math.PI) / 180; // radians per a/d press
const SPEED_STEP = 0.5;                  // m/s per w/s press

function wrap(a: number): number {
  return ((a + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
}

export class KeyboardCommand {
  speed = 0;
  yaw = 0;
  constructor(public maxSpeed: number) {}
  process(key: string): void {
    if (key === " " || key === "x") { this.speed = 0; return; }
    const k = key.toLowerCase();
    if (k === "w") this.speed = Math.min(this.maxSpeed, this.speed + SPEED_STEP);
    else if (k === "s") this.speed = Math.max(-this.maxSpeed, this.speed - SPEED_STEP);
    else if (k === "a") this.yaw = wrap(this.yaw + TURN_STEP);
    else if (k === "d") this.yaw = wrap(this.yaw - TURN_STEP);
  }
}

export class Matcher {
  private F: number;        // feature dim (27)
  private NJ: number;       // joints (12)
  private H: number[];      // feature horizons (3)
  private cmd: KeyboardCommand;

  // state
  animFrame = 0;
  animRange = 0;
  rootPos = [0, 0];
  rootYaw = 0;
  private searchTimer = 0;
  skillLocked = 0;
  private offDof: Float32Array;
  private Tpos: number[][]; // [K][2] world xy
  private Tdir: number[][]; // [K][2]

  constructor(private db: MotionDb) {
    this.F = db.m.feature_dim;
    this.NJ = db.m.n_joints;
    this.H = db.m.horizons;
    this.offDof = new Float32Array(this.NJ);
    this.Tpos = this.H.map(() => [0, 0]);
    this.Tdir = this.H.map(() => [0, 0]);
    this.cmd = new KeyboardCommand(db.m.max_speed);
    this.reset();
  }

  get command(): KeyboardCommand { return this.cmd; }

  /** Name of the motion clip currently being tracked. */
  get currentClipName(): string { return this.db.m.clip_names[this.animRange]; }

  private clipOf(frame: number): number {
    const s = this.db.m.clip_starts;
    let lo = 0, hi = s.length - 1, ans = 0;
    while (lo <= hi) { const mid = (lo + hi) >> 1; if (s[mid] <= frame) { ans = mid; lo = mid + 1; } else hi = mid - 1; }
    return ans;
  }

  reset(startFrame?: number): void {
    const m = this.db.m;
    const start = startFrame ?? m.clip_starts[0];
    this.animFrame = start;
    this.animRange = this.clipOf(start);
    this.rootPos = [this.db.simPos[start * 3], this.db.simPos[start * 3 + 1]];
    this.rootYaw = this.db.simTheta[start];
    this.searchTimer = 0;
    this.skillLocked = 0;
    this.offDof.fill(0);
    for (let k = 0; k < this.H.length; k++) {
      this.Tpos[k] = [this.rootPos[0], this.rootPos[1]];
      this.Tdir[k] = [Math.cos(this.rootYaw), Math.sin(this.rootYaw)];
    }
    this.cmd.speed = 0;
    this.cmd.yaw = this.rootYaw; // start going straight, not toward 0
  }

  // j/c are triggered skills; everything else is a continuous drive command.
  feedKey(key: string): void {
    const k = key.toLowerCase();
    if (k === "j") this.triggerSkill(this.db.m.skill_ids.jump);
    else if (k === "c") this.triggerSkill(this.db.m.skill_ids.squat);
    else this.cmd.process(key);
  }

  stepCommand(): void { this.step(this.cmd.speed, this.cmd.yaw); }

  private predict(speed: number, yaw: number): void {
    const dt = this.db.m.dt, maxDyaw = this.db.m.turn_rate * dt;
    const maxH = this.H[this.H.length - 1];
    let px = this.rootPos[0], py = this.rootPos[1], y = this.rootYaw, hi = 0;
    for (let f = 1; f <= maxH; f++) {
      let dy = wrap(yaw - y);
      if (dy > maxDyaw) dy = maxDyaw; else if (dy < -maxDyaw) dy = -maxDyaw;
      y += dy;
      px += Math.cos(y) * speed * dt;
      py += Math.sin(y) * speed * dt;
      if (hi < this.H.length && f === this.H[hi]) {
        this.Tpos[hi] = [px, py];
        this.Tdir[hi] = [Math.cos(y), Math.sin(y)];
        hi++;
      }
    }
  }

  private runtimeFeatures(out: Float32Array): void {
    const m = this.db.m, X = this.db.X, F = this.F, pd = m.pose_dim;
    const off = m.Xoffset, sc = m.Xscale;
    const base = this.animFrame * F;
    // pose block: de-normalize the stored frame's pose features
    for (let k = 0; k < pd; k++) out[k] = X[base + k] * sc[k] + off[k];
    const c = Math.cos(this.rootYaw), s = Math.sin(this.rootYaw);
    let i = pd;
    // trajPos (rotate (Tpos-root) into root-yaw frame, xy)
    for (let h = 0; h < this.H.length; h++) {
      const dx = this.Tpos[h][0] - this.rootPos[0], dy = this.Tpos[h][1] - this.rootPos[1];
      out[i++] = c * dx + s * dy;
      out[i++] = -s * dx + c * dy;
    }
    // trajDir
    for (let h = 0; h < this.H.length; h++) {
      const dx = this.Tdir[h][0], dy = this.Tdir[h][1];
      out[i++] = c * dx + s * dy;
      out[i++] = -s * dx + c * dy;
    }
    // normalize the whole vector
    for (let k = 0; k < F; k++) out[k] = (out[k] - off[k]) / sc[k];
  }

  private l2ToFrame(q: Float32Array, frame: number): number {
    const X = this.db.X, F = this.F, b = frame * F;
    let s = 0;
    for (let k = 0; k < F; k++) { const d = q[k] - X[b + k]; s += d * d; }
    return Math.sqrt(s);
  }

  private _q = new Float32Array(0);

  step(speed: number, yaw: number): void {
    const m = this.db.m, dt = m.dt, F = this.F, NJ = this.NJ;
    this.predict(speed, yaw);

    if (this._q.length !== F) this._q = new Float32Array(F);
    const M = m.search_frames.length;
    if (this.skillLocked === 0 && this.searchTimer <= 0 && M > 0) {
      this.runtimeFeatures(this._q);
      const Xq = this._q;
      const re0 = m.clip_stops[this.animRange];
      const cur = this.animFrame < re0 - m.search_tail
        ? this.l2ToFrame(Xq, this.animFrame) - m.current_bias : Infinity;
      let qsq = 0; for (let k = 0; k < F; k++) qsq += Xq[k] * Xq[k];
      const sX = this.db.searchX, sSq = this.db.searchSq;
      let bestD2 = Infinity, j = -1;
      for (let i = 0; i < M; i++) {
        let dot = 0; const bi = i * F;
        for (let k = 0; k < F; k++) dot += sX[bi + k] * Xq[k];
        const d2 = sSq[i] - 2 * dot;
        if (d2 < bestD2) { bestD2 = d2; j = i; }
      }
      const bestDist = Math.sqrt(bestD2 + qsq);
      if (bestDist < cur) {
        const bestFrame = m.search_frames[j], bestRange = m.search_clip[j];
        const jp = this.db.joint_pos;
        for (let d = 0; d < NJ; d++)
          this.offDof[d] = jp[this.animFrame * NJ + d] + this.offDof[d] - jp[bestFrame * NJ + d];
        this.animFrame = bestFrame; this.animRange = bestRange;
      }
      this.searchTimer = m.search_time;
    }

    // advance playhead within the matched clip
    const rs = m.clip_starts[this.animRange], re = m.clip_stops[this.animRange];
    this.animFrame = Math.min(Math.max(this.animFrame + 1, rs), re - 1);
    this.searchTimer -= dt;
    if (this.skillLocked > 0) {
      this.skillLocked--;
      if (this.skillLocked === 0 || this.animFrame >= re - 2) { this.skillLocked = 0; this.searchTimer = 0; }
    } else if (this.animFrame >= re - 2) {
      this.searchTimer = 0;
    }

    // integrate controller root from the matched clip's planar motion
    const f = this.animFrame;
    const cs0 = this.db.simVel[f * 3], cs1 = this.db.simVel[f * 3 + 1], th = this.db.simTheta[f];
    const lx = Math.cos(th) * cs0 + Math.sin(th) * cs1;
    const ly = -Math.sin(th) * cs0 + Math.cos(th) * cs1;
    const c = Math.cos(this.rootYaw), s = Math.sin(this.rootYaw);
    this.rootPos[0] += (c * lx - s * ly) * dt;
    this.rootPos[1] += (s * lx + c * ly) * dt;
    this.rootYaw = wrap(this.rootYaw + this.db.yawRate[f] * dt);

    for (let d = 0; d < NJ; d++) this.offDof[d] *= m.blend_decay;
  }

  triggerSkill(skillId: number): boolean {
    const m = this.db.m, F = this.F, NJ = this.NJ;
    const pool = skillId === SKILL_JUMP ? m.skill_pool_jump
      : skillId === SKILL_SQUAT ? m.skill_pool_squat : [];
    if (this.skillLocked > 0 || pool.length === 0) return false;
    const X = this.db.X, ab = this.animFrame * F;
    let best = Infinity, entry = pool[0];
    for (const p of pool) {
      let d2 = 0; const pb = p * F;
      for (let k = 0; k < F; k++) { const d = X[pb + k] - X[ab + k]; d2 += d * d; }
      if (d2 < best) { best = d2; entry = p; }
    }
    const rng = this.clipOf(entry), jp = this.db.joint_pos;
    for (let d = 0; d < NJ; d++)
      this.offDof[d] = jp[this.animFrame * NJ + d] + this.offDof[d] - jp[entry * NJ + d];
    this.animFrame = entry; this.animRange = rng;
    const re = m.clip_stops[rng];
    this.skillLocked = Math.max(1, Math.min(re - entry - 1, m.max_skill_frames));
    return true;
  }

  // Future reference command the policy reads (physical, MuJoCo joint order), with the
  // decaying clip-switch cross-fade applied so the command window is continuous at switches.
  futureJointFrames(offsets: number[], jpOut: Float32Array, jvOut: Float32Array): void {
    const m = this.db.m, NJ = this.NJ;
    const re = m.clip_stops[this.animRange];
    const jp = this.db.joint_pos, jv = this.db.joint_vel;
    for (let n = 0; n < offsets.length; n++) {
      const idx = Math.min(this.animFrame + offsets[n], re - 1);
      const decay = Math.pow(m.blend_decay, offsets[n]);
      for (let d = 0; d < NJ; d++) {
        jpOut[n * NJ + d] = jp[idx * NJ + d] + this.offDof[d] * decay;
        jvOut[n * NJ + d] = jv[idx * NJ + d];
      }
    }
  }

  currentJointPos(out: Float32Array): void {
    const NJ = this.NJ, jp = this.db.joint_pos, b = this.animFrame * NJ;
    for (let d = 0; d < NJ; d++) out[d] = jp[b + d] + this.offDof[d];
  }

  // Aligned root pose for robot init / markers (z from the frame, yaw-only quat) -- mirrors
  // the Python keyboard reference's current_root_pose.
  currentRootPose(): { pos: Float32Array; quat: Float32Array } {
    const z = this.db.rootZ[this.animFrame];
    const h = this.rootYaw * 0.5;
    return {
      pos: Float32Array.from([this.rootPos[0], this.rootPos[1], z]),
      quat: Float32Array.from([Math.cos(h), 0, 0, Math.sin(h)]), // wxyz
    };
  }
}
