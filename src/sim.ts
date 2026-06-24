// MuJoCo physics via mujoco_wasm. STUB / integration point.
//
// mujoco_wasm is NOT a clean npm package -- vendor a build (e.g. from the community
// github.com/zalo/mujoco_wasm release: the generated `mujoco_wasm.js` + `mujoco_wasm.wasm`)
// into ./vendor/mujoco/ and import it here. Load the model from public/model/ via the
// Emscripten virtual FS (write atom_r2dot0.xml + meshes_r2dot0/*.stl into MEMFS, then
// mujoco.Model.load_from_xml).
//
// CONTRACT the rest of the app expects (must match eval_deployable_r2.py):
//   - timestep 0.002, decimation 10 -> setCtrl(targets) then step(10) per 50 Hz control tick
//   - joint order: TRACKING_JOINT_ORDER (== db.m.obs_meta.tracking_joint_order)
//   - targets are MuJoCo-order position-actuator commands (12)
//   - ankle PD gains already patched to TRAIN_PD_GAINS in public/model/atom_r2dot0.xml
//
// Implement against this interface so main.ts needs no changes when the wasm is wired.

export interface SimState {
  gyro: Float32Array;        // (3) base angular velocity, body frame
  qpos: Float32Array;        // (12) tracking joints, MuJoCo order
  qvel: Float32Array;        // (12)
  anchorQuat: Float32Array;  // (4) base body quat [w,x,y,z]
  rootPos: Float32Array;     // (3) base world pos (for camera)
  // plus whatever viewer.ts needs to draw bodies (xpos/xquat per geom)
}

export interface Sim {
  setCtrl(targetsMj: Float32Array): void;
  step(n: number): void;
  state(): SimState;
  setInitialPose(rootPos: Float32Array, rootQuat: Float32Array, jointPos: Float32Array): void;
}

export async function createSim(_modelBase = "./model"): Promise<Sim> {
  throw new Error(
    "sim.ts: mujoco_wasm not vendored yet. Drop a mujoco_wasm build into ./vendor/mujoco/ " +
    "and implement createSim() against the Sim interface (see comments)."
  );
}
