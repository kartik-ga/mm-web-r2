// TypeScript port of DeployablePolicyAgentR2's observation packing
// (src/ga_mjlab/eval/deployable_policy_agent_r2.py). Builds the 660-d actor obs and maps the
// raw action to joint targets. All joint constants come from db.m.obs_meta (exported, not
// transcribed). Verified against tests/golden_trace.json (teacher-forced obs parity).
//
// obs layout (PolicyCfg field order):
//   command_multi_future (2*K*N) = [jp(K frames) | jv(K frames)], isaac order, sign-flipped
//   then history blocks (each H frames, newest-last), in obs_meta.history_blocks order:
//     base_ang_vel(3) | joint_pos(N) | joint_vel(N) | actions(N) | gravity_dir(3)

import type { Matcher } from "./matcher";
import type { ObsMeta } from "./types";

class History {
  private buf: Float32Array[]; // H frames, oldest-first
  constructor(private width: number, private len: number) {
    this.buf = Array.from({ length: len }, () => new Float32Array(width));
  }
  reset(frame: Float32Array) { for (let i = 0; i < this.len; i++) this.buf[i] = frame.slice(); }
  push(frame: Float32Array) { this.buf.shift(); this.buf.push(frame.slice()); }
  writeFlat(out: Float32Array, at: number): number {
    for (let i = 0; i < this.len; i++) { out.set(this.buf[i], at); at += this.width; }
    return at;
  }
}

export interface Proprio {
  gyro: Float32Array;        // (3) base angular velocity, body frame
  qpos: Float32Array;        // (12) tracking joint pos, MuJoCo order
  qvel: Float32Array;        // (12) tracking joint vel, MuJoCo order
  anchorQuat: Float32Array;  // (4) base body quat [w,x,y,z]
}

export class ObsBuilder {
  private meta: ObsMeta;
  private N: number; private H: number; private K: number;
  private offsets: number[];
  private hist: Record<string, History> = {};
  private primed = false;
  lastActionIsaac: Float32Array;
  private fjp: Float32Array; private fjv: Float32Array;  // future frames (K*N)
  readonly obsDim: number;

  constructor(meta: ObsMeta) {
    this.meta = meta;
    this.N = meta.n_joints; this.H = meta.history_len; this.K = meta.num_future;
    this.offsets = meta.future_offsets;
    this.lastActionIsaac = new Float32Array(this.N);
    this.fjp = new Float32Array(this.K * this.N);
    this.fjv = new Float32Array(this.K * this.N);
    for (const [name, w] of meta.history_blocks) this.hist[name] = new History(w, this.H);
    let dim = 2 * this.K * this.N;
    for (const [, w] of meta.history_blocks) dim += w * this.H;
    this.obsDim = dim;
  }

  reset() { this.primed = false; this.lastActionIsaac.fill(0); }

  private gravityDir(q: Float32Array, out: Float32Array) {
    // R(q)^T @ [0,0,-1] = [-R20, -R21, -R22], q = [w,x,y,z]
    const w = q[0], x = q[1], y = q[2], z = q[3];
    out[0] = -(2 * (x * z - w * y));
    out[1] = -(2 * (y * z + w * x));
    out[2] = -(1 - 2 * (x * x + y * y));
  }

  /** Build the 660-d obs for the current step (uses the PREVIOUS action in history). */
  build(matcher: Matcher, p: Proprio): Float32Array {
    const m = this.meta, N = this.N, K = this.K;
    const obs = new Float32Array(this.obsDim);
    let o = 0;

    // --- command_multi_future: sign-flip (mj order) then reorder to isaac ---
    matcher.futureJointFrames(this.offsets, this.fjp, this.fjv);
    // jp block (all K frames), then jv block
    for (let n = 0; n < K; n++)
      for (let a = 0; a < N; a++) {
        const d = m.mj_to_isaac[a];
        obs[o++] = this.fjp[n * N + d] * m.signs_tracking[d];
      }
    for (let n = 0; n < K; n++)
      for (let a = 0; a < N; a++) {
        const d = m.mj_to_isaac[a];
        obs[o++] = this.fjv[n * N + d] * m.signs_tracking[d];
      }

    // --- per-frame history terms (isaac order for joint terms) ---
    const grav = new Float32Array(3); this.gravityDir(p.anchorQuat, grav);
    const jpos = new Float32Array(N), jvel = new Float32Array(N);
    for (let a = 0; a < N; a++) {
      const d = m.mj_to_isaac[a];
      jpos[a] = p.qpos[d] - m.default_isaac[a];
      jvel[a] = p.qvel[d];
    }
    const frames: Record<string, Float32Array> = {
      base_ang_vel: p.gyro,
      joint_pos: jpos,
      joint_vel: jvel,
      actions: this.lastActionIsaac,
      gravity_dir: grav,
    };
    if (!this.primed) { for (const [name] of m.history_blocks) this.hist[name].reset(frames[name]); this.primed = true; }
    else { for (const [name] of m.history_blocks) this.hist[name].push(frames[name]); }
    for (const [name] of m.history_blocks) o = this.hist[name].writeFlat(obs, o);

    return obs;
  }

  /** After running the policy: record the raw action and map it to MuJoCo-order targets. */
  applyAction(rawIsaac: Float32Array): Float32Array {
    const m = this.meta, N = this.N;
    this.lastActionIsaac = rawIsaac.slice();
    const targetMj = new Float32Array(N);
    for (let a = 0; a < N; a++) {
      const t = m.default_isaac[a] + m.action_scale_isaac[a] * rawIsaac[a]; // isaac order
      // NOTE: obs_meta's two index maps are named opposite to their contents — the field
      // `mj_to_isaac` actually holds isaac->mj (the mj slot for each isaac index), which is
      // exactly what we need to scatter isaac-order targets into MuJoCo actuator order.
      // (build() relies on the same array for the same reason; parity never exercised this.)
      targetMj[m.mj_to_isaac[a]] = t;
    }
    return targetMj;
  }
}
