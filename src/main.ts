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
  // stand height, and the current reference joints. Reused by the reset key (Enter).
  const jp0 = new Float32Array(db.m.n_joints);
  const respawn = () => {
    matcher.reset();    // restore spawn frame / pose / zero command
    obs.reset();        // clear the policy's observation history
    matcher.currentJointPos(jp0);
    const rp = matcher.currentRootPose();
    sim.setInitialPose(rp.pos, rp.quat, jp0);  // zeroes qvel too
  };
  respawn();

  attachKeyboard(matcher);
  // R: re-roll ground friction (DR). P: random push. Enter: respawn at start pose.
  let lastPushMag = 0, pushShownUntil = 0; // HUD readout of the most recent push
  window.addEventListener("keydown", (e) => {
    const k = e.key.toLowerCase();
    if (k === "r") console.log(`[dr] friction x${sim.randomizeFriction().toFixed(2)}`);
    else if (k === "enter") { respawn(); console.log("[reset] respawned at start pose"); }
    else if (k === "p") {
      const mag = 10 + Math.random() * 15;   // random impulse in [10, 25] N·s
      const j = sim.applyRandomPush(mag);
      lastPushMag = mag; pushShownUntil = performance.now() / 1000 + 2.5; // show ~2.5 s
      console.log(`[dr] push ${mag.toFixed(1)} N·s`, [...j].map((v) => v.toFixed(1)));
    }
  });
  set("ready — WASD / J / C   ·   R friction · P push · Enter reset");

  let acc = 0, last = performance.now() / 1000, dbg = 0;
  let fps = 0, fpsAccum = 0, fpsFrames = 0; // smoothed FPS for the HUD
  const proprio: Proprio = {
    gyro: new Float32Array(3), qpos: new Float32Array(db.m.n_joints),
    qvel: new Float32Array(db.m.n_joints), anchorQuat: new Float32Array(4),
  };

  async function tick() {
    const now = performance.now() / 1000;
    const dt = now - last;
    acc = Math.min(acc + dt, 5 * CONTROL_DT); last = now; // cap catch-up (no spiral)
    // smoothed FPS, refreshed ~4×/s
    fpsAccum += dt; fpsFrames++;
    if (fpsAccum >= 0.25) { fps = fpsFrames / fpsAccum; fpsAccum = 0; fpsFrames = 0; }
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
    hud.textContent = `${fps.toFixed(0)} fps   speed ${c.speed.toFixed(2)} m/s   yaw ${(c.yaw * 180 / Math.PI).toFixed(0)}°` +
      `   clip ${matcher.currentClipName}` +
      `   µ×${sim.frictionScale.toFixed(2)}` +
      (matcher.skillLocked > 0 ? `   SKILL (${matcher.skillLocked})` : "") +
      (now < pushShownUntil ? `   PUSH ${lastPushMag.toFixed(1)} N·s` : "");
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

main().catch((e) => {
  document.getElementById("status")!.textContent = "error: " + e.message;
  console.error(e);
});
