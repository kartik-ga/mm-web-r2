// Parity test: the TS matcher + obs packing must reproduce the Python golden trace.
// Run with:  npx tsx tests/parity.ts   (after `npm install` + `npm i -D tsx`)
//
// Matcher parity is physics-independent (same keys -> same animFrame + future frames).
// Obs parity is teacher-forced: we feed the golden proprio + the golden PREVIOUS raw action
// into the actions-history term, so we test the 660-d packing without running the ONNX.

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { Matcher } from "../src/matcher";
import { ObsBuilder } from "../src/obs";
import type { DbManifest, MotionDb } from "../src/types";


const here = dirname(fileURLToPath(import.meta.url));
const pub = join(here, "..", "public");

function loadDb(): MotionDb {
  const m: DbManifest = JSON.parse(readFileSync(join(pub, "mm_db.json"), "utf8"));
  const raw = readFileSync(join(pub, m.bin_file));
  const buf = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
  const view = (n: string) => { const a = m.arrays[n]; return new Float32Array(buf, a.offset, a.bytes / 4); };
  const X = view("X"), F = m.feature_dim, sf = m.search_frames, M = sf.length;
  const searchX = new Float32Array(M * F), searchSq = new Float32Array(M);
  for (let i = 0; i < M; i++) { const s = sf[i] * F; let q = 0; for (let k = 0; k < F; k++) { const v = X[s + k]; searchX[i * F + k] = v; q += v * v; } searchSq[i] = q; }
  return { m, X, joint_pos: view("joint_pos"), joint_vel: view("joint_vel"), simPos: view("simPos"),
    simVel: view("simVel"), simTheta: view("simTheta"), yawRate: view("yawRate"),
    rootZ: view("rootZ"), searchX, searchSq };
}

const db = loadDb();
const golden = JSON.parse(readFileSync(join(here, "golden_trace.json"), "utf8"));
const offsets: number[] = db.m.obs_meta.future_offsets;
const N = db.m.n_joints;

const matcher = new Matcher(db);
const obs = new ObsBuilder(db.m.obs_meta);
const fjp = new Float32Array(offsets.length * N), fjv = new Float32Array(offsets.length * N);

let maxFrameErr = 0, maxFutErr = 0, maxObsErr = 0, frameMis = 0, maxCtrlErr = 0;
for (let i = 0; i < golden.steps; i++) {
  const g = golden.trace[i];
  if (g.key) matcher.feedKey(g.key);
  matcher.stepCommand();

  if (matcher.animFrame !== g.animFrame) frameMis++;
  maxFrameErr = Math.max(maxFrameErr, Math.abs(matcher.animFrame - g.animFrame));

  matcher.futureJointFrames(offsets, fjp, fjv);
  for (let k = 0; k < fjp.length; k++) maxFutErr = Math.max(maxFutErr, Math.abs(fjp[k] - g.future_jp[k]));
  for (let k = 0; k < fjv.length; k++) maxFutErr = Math.max(maxFutErr, Math.abs(fjv[k] - g.future_jv[k]));

  // teacher-force the previous action, feed golden proprio
  obs.lastActionIsaac = Float32Array.from(i === 0 ? new Array(N).fill(0) : golden.trace[i - 1].raw_action);
  const o = obs.build(matcher, {
    gyro: Float32Array.from(g.gyro), qpos: Float32Array.from(g.qpos),
    qvel: Float32Array.from(g.qvel), anchorQuat: Float32Array.from(g.anchor_quat),
  });
  for (let k = 0; k < o.length; k++) maxObsErr = Math.max(maxObsErr, Math.abs(o[k] - g.obs[k]));

  // action path: applyAction(golden raw) must reproduce golden ctrl (MuJoCo-order targets)
  const targets = obs.applyAction(Float32Array.from(g.raw_action));
  for (let k = 0; k < targets.length; k++) maxCtrlErr = Math.max(maxCtrlErr, Math.abs(targets[k] - g.ctrl[k]));
}

console.log(`steps=${golden.steps}`);
console.log(`matcher animFrame: mismatches=${frameMis}, max|Δframe|=${maxFrameErr}`);
console.log(`future joint frames: max abs err=${maxFutErr.toExponential(2)}`);
console.log(`obs (660-d), teacher-forced: max abs err=${maxObsErr.toExponential(2)}`);
console.log(`action->ctrl mapping: max abs err=${maxCtrlErr.toExponential(2)}`);
const ok = frameMis === 0 && maxFutErr < 1e-4 && maxObsErr < 1e-4 && maxCtrlErr < 1e-4;
console.log(ok ? "PASS ✅" : "FAIL ❌");
process.exit(ok ? 0 : 1);
