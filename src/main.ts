// Wires the full loop: input -> matcher -> obs -> policy -> physics -> render, at 50 Hz.
// Runs once sim.ts + viewer.ts are implemented (mujoco_wasm + three.js vendored).

import { loadMotionDb } from "./dataLoader";
import { Matcher } from "./matcher";
import { ObsBuilder, type Proprio } from "./obs";
import { Policy } from "./policy";
import { attachKeyboard } from "./input";
import { createSim } from "./sim";
import { createViewer } from "./viewer";

// Matches the eval: 0.002 physics dt x10 decimation = 50 Hz control. (mujoco-js stability is
// handled in sim.ts by moving actuator damping into joint damping, not by shrinking dt.)
const PHYSICS_DT = 0.002;
const DECIMATION = 10;
const CONTROL_DT = PHYSICS_DT * DECIMATION; // 0.02 s -> 50 Hz

async function main() {
  const status = document.getElementById("status")!;
  const hud = document.getElementById("hud")!;
  const set = (s: string) => (status.textContent = s);

  set("loading motion DB…");
  const db = await loadMotionDb(".");
  const matcher = new Matcher(db);
  const obs = new ObsBuilder(db.m.obs_meta);

  set("loading policy…");
  const policy = await Policy.load("./policy.onnx", obs.obsDim);

  set("starting physics…");
  const sim = await createSim("./model", {
    trackingJointOrder: db.m.obs_meta.tracking_joint_order, timestep: PHYSICS_DT,
    frictionRange: [0.5, 1.5], pushMagnitude: 8 });
  const viewer = createViewer(document.getElementById("app")!, sim);

  // Seed the robot on the matcher's start frame: root xy + yaw from the matcher, a nominal
  // stand height, and the current reference joints.
  const jp0 = new Float32Array(db.m.n_joints);
  matcher.currentJointPos(jp0);
  const rp = matcher.currentRootPose();
  sim.setInitialPose(rp.pos, rp.quat, jp0);

  attachKeyboard(matcher);
  // R: re-roll ground friction (domain randomization). P: random impulsive push.
  window.addEventListener("keydown", (e) => {
    const k = e.key.toLowerCase();
    if (k === "r") console.log(`[dr] friction x${sim.randomizeFriction().toFixed(2)}`);
    else if (k === "p") { const j = sim.applyRandomPush(); console.log(`[dr] push`, [...j].map((v) => v.toFixed(1))); }
  });
  set("ready — WASD / J / C   ·   R friction · P push");

  let acc = 0, last = performance.now() / 1000, dbg = 0;
  const proprio: Proprio = {
    gyro: new Float32Array(3), qpos: new Float32Array(db.m.n_joints),
    qvel: new Float32Array(db.m.n_joints), anchorQuat: new Float32Array(4),
  };

  async function tick() {
    const now = performance.now() / 1000;
    acc = Math.min(acc + (now - last), 5 * CONTROL_DT); last = now; // cap catch-up (no spiral)
    while (acc >= CONTROL_DT) {
      matcher.stepCommand();                 // advance reference
      const st = sim.state();
      proprio.gyro = st.gyro; proprio.qpos = st.qpos; proprio.qvel = st.qvel;
      proprio.anchorQuat = st.anchorQuat;
      const o = obs.build(matcher, proprio);  // 660-d
      const raw = await policy.run(o);        // 12 raw actions
      const targets = obs.applyAction(raw);   // -> MuJoCo-order targets
      sim.setCtrl(targets);
      sim.step(DECIMATION);
      acc -= CONTROL_DT;

      // --- diagnostics (first few control steps) ---
      if (dbg < 3) {
        const stat = (a: ArrayLike<number>) => {
          let mn = Infinity, mx = -Infinity, nan = false;
          for (let i = 0; i < a.length; i++) { const v = a[i]; if (!Number.isFinite(v)) nan = true; mn = Math.min(mn, v); mx = Math.max(mx, v); }
          return `[${mn.toFixed(3)},${mx.toFixed(3)}]${nan ? " NaN!" : ""}`;
        };
        console.log(`step ${dbg}: obs${stat(o)} gyro${stat(proprio.gyro)} qpos${stat(proprio.qpos)} ` +
          `qvel${stat(proprio.qvel)} quat[${[...proprio.anchorQuat].map((v) => v.toFixed(2))}] ` +
          `raw${stat(raw)} targets${stat(targets)} rootz=${sim.state().rootPos[2].toFixed(3)}`);
        dbg++;
      }
    }
    viewer.sync();
    viewer.render();
    const c = matcher.command;
    hud.textContent = `speed ${c.speed.toFixed(2)} m/s   yaw ${(c.yaw * 180 / Math.PI).toFixed(0)}°` +
      `   clip ${matcher.currentClipName}` +
      `   µ×${sim.frictionScale.toFixed(2)}` +
      (matcher.skillLocked > 0 ? `   SKILL (${matcher.skillLocked})` : "");
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

main().catch((e) => {
  document.getElementById("status")!.textContent = "error: " + e.message;
  console.error(e);
});
