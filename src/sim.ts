// MuJoCo physics via the official DeepMind WASM bindings (npm `mujoco-js`, MuJoCo 3.3.8).
// Single self-contained mujoco_wasm.js (wasm inlined) — no separate .wasm to serve.
//
// Mirrors eval_deployable_r2.py's sim contract: timestep 0.002 × decimation 10 = 50 Hz;
// position actuators (gains from atom_constants, baked into public/model/atom_r2dot0.xml);
// gyro/qpos/qvel/anchor-quat read for the actor obs; ctrl written in actuator order.

import load_mujoco from "mujoco-js";

// MuJoCo object-type ids (mjtObj) — stable enum values.
const OBJ_BODY = 1, OBJ_JOINT = 3, OBJ_ACTUATOR = 19, OBJ_SENSOR = 20;

export interface SimState {
  gyro: Float32Array;        // (3) base angular velocity, body frame (gyro sensor)
  qpos: Float32Array;        // (12) tracking joints, MuJoCo order
  qvel: Float32Array;        // (12)
  anchorQuat: Float32Array;  // (4) base body quat [w,x,y,z]
  rootPos: Float32Array;     // (3) base world pos (camera)
}

export interface Sim {
  readonly mujoco: any;
  readonly model: any;
  readonly data: any;
  setCtrl(targetsMj: Float32Array): void;   // targets in tracking-joint order
  step(n: number): void;
  state(): SimState;
  setInitialPose(rootPos: Float32Array, rootQuat: Float32Array, jointPos: Float32Array): void;
}

export interface SimOpts {
  trackingJointOrder: string[];  // == db.m.obs_meta.tracking_joint_order
  anchorBodyName?: string;       // default "robot_base_link"
  gyroSensor?: string;           // default "gyro"
  timestep?: number;             // physics dt (default 0.001). Finer than the eval's 0.002
                                 // to keep the stiff PD actuators stable under mujoco-js
                                 // 3.3.8 (which under-damps them at 0.002 vs desktop 3.9).
                                 // Control rate stays 50 Hz via the matching decimation.
}

export async function createSim(modelBase: string, opts: SimOpts): Promise<Sim> {
  const mujoco = await load_mujoco();

  // --- write the model + meshes into Emscripten's virtual FS ---
  try { mujoco.FS.mkdir("/work"); } catch { /* exists */ }
  try { mujoco.FS.mkdir("/work/meshes_r2dot0"); } catch { /* exists */ }
  const xml = await (await fetch(`${modelBase}/atom_r2dot0.xml`)).text();
  mujoco.FS.writeFile("/work/atom_r2dot0.xml", xml);
  // STL filenames referenced by the XML (file="...stl"); fetch + write each.
  const files = [...new Set([...xml.matchAll(/file="([^"]+\.stl)"/gi)].map((m) => m[1]))];
  await Promise.all(files.map(async (f) => {
    const buf = await (await fetch(`${modelBase}/meshes_r2dot0/${f}`)).arrayBuffer();
    mujoco.FS.writeFile(`/work/meshes_r2dot0/${f}`, new Uint8Array(buf));
  }));

  const model = mujoco.MjModel.loadFromXML("/work/atom_r2dot0.xml");

  // Force the physics options the policy was trained with. Some mujoco-wasm loads don't
  // honor the XML <option> (falling back to the Euler integrator), which destabilizes the
  // stiff position actuators (kp 90-100) -> joints oscillate and the robot twists/falls.
  // implicitfast is required here. (mjtIntegrator: EULER=0 RK4=1 IMPLICIT=2 IMPLICITFAST=3)
  console.log("[sim] opt BEFORE force:", "timestep", model.opt.timestep,
    "integrator", model.opt.integrator, "iterations", model.opt.iterations,
    "ls_iterations", model.opt.ls_iterations);
  model.opt.timestep = opts.timestep ?? 0.002;
  model.opt.integrator = 3;     // implicitfast
  model.opt.iterations = 10;
  model.opt.ls_iterations = 20;
  console.log("[sim] opt AFTER force:", "timestep", model.opt.timestep,
    "integrator", model.opt.integrator);

  // STABILITY FIX for mujoco-js 3.3.8: it integrates the position actuators' velocity
  // damping (-kd*qvel, in biasprm) EXPLICITLY, which under-damps the stiff servos (kp 90-100)
  // -> joints oscillate, robot twists & falls. Desktop MuJoCo 3.9 does it implicitly. Joint
  // damping (dof_damping) is integrated implicitly in ALL versions, so move kd there: it's
  // the SAME damping torque (verified byte-identical in 3.9), just integrated stably here.
  const NB = model.actuator_biasprm.length / model.nu;   // mjNBIAS
  const NT = model.actuator_trnid.length / model.nu;     // 2
  for (let a = 0; a < model.nu; a++) {
    const kd = -model.actuator_biasprm[a * NB + 2];
    const jid = model.actuator_trnid[a * NT] as number;
    if (jid >= 0 && kd !== 0) {
      model.dof_damping[model.jnt_dofadr[jid]] += kd;
      model.actuator_biasprm[a * NB + 2] = 0;
    }
  }

  const data = new mujoco.MjData(model);

  // --- resolve index maps by name (joints / actuators / sensor / anchor body) ---
  const jOrder = opts.trackingJointOrder;
  const jid = jOrder.map((n) => mujoco.mj_name2id(model, OBJ_JOINT, n));
  const qadr = jid.map((i) => model.jnt_qposadr[i] as number);
  const dadr = jid.map((i) => model.jnt_dofadr[i] as number);
  const aid = jOrder.map((n) => mujoco.mj_name2id(model, OBJ_ACTUATOR, n));
  const gyroSid = mujoco.mj_name2id(model, OBJ_SENSOR, opts.gyroSensor ?? "gyro");
  const gyroAdr = model.sensor_adr[gyroSid] as number;
  const anchorBid = mujoco.mj_name2id(model, OBJ_BODY, opts.anchorBodyName ?? "robot_base_link");
  const N = jOrder.length;
  if ([...jid, ...aid, gyroSid, anchorBid].some((i) => i < 0))
    throw new Error("sim.ts: a joint/actuator/sensor/body name was not found in the model");

  // One-time dynamics dump to compare against desktop MuJoCo (armature/damping/friction/opt).
  const pick = (arr: any, idx: number[]) => idx.map((a) => Math.round(arr[a] * 1e4) / 1e4);
  console.log("[sim] dof_armature(12):", pick(model.dof_armature, dadr));
  console.log("[sim] dof_damping(12):", pick(model.dof_damping, dadr));
  console.log("[sim] dof_frictionloss(12):", pick(model.dof_frictionloss, dadr));
  console.log("[sim] opt: impratio", model.opt.impratio, "tol", model.opt.tolerance,
    "cone", model.opt.cone, "jacobian", model.opt.jacobian, "solver", model.opt.solver);
  console.log("[sim] act0 gainprm", model.actuator_gainprm[0], "biasprm",
    model.actuator_biasprm[1], model.actuator_biasprm[2], "| body_mass nbody", model.nbody);

  mujoco.mj_forward(model, data);

  return {
    mujoco, model, data,

    setCtrl(targetsMj: Float32Array) {
      const ctrl = data.ctrl; // live HEAP view (typed_memory_view)
      for (let k = 0; k < N; k++) ctrl[aid[k]] = targetsMj[k];
    },

    step(n: number) {
      for (let i = 0; i < n; i++) mujoco.mj_step(model, data);
    },

    state(): SimState {
      const qp = data.qpos, qv = data.qvel, sd = data.sensordata, xq = data.xquat, xp = data.xpos;
      const gyro = new Float32Array(3), qpos = new Float32Array(N), qvel = new Float32Array(N);
      for (let i = 0; i < 3; i++) gyro[i] = sd[gyroAdr + i];
      for (let k = 0; k < N; k++) { qpos[k] = qp[qadr[k]]; qvel[k] = qv[dadr[k]]; }
      const anchorQuat = Float32Array.from([xq[anchorBid * 4], xq[anchorBid * 4 + 1],
        xq[anchorBid * 4 + 2], xq[anchorBid * 4 + 3]]);
      const rootPos = Float32Array.from([xp[anchorBid * 3], xp[anchorBid * 3 + 1], xp[anchorBid * 3 + 2]]);
      return { gyro, qpos, qvel, anchorQuat, rootPos };
    },

    setInitialPose(rootPos: Float32Array, rootQuat: Float32Array, jointPos: Float32Array) {
      const qp = data.qpos, qv = data.qvel;
      qp[0] = rootPos[0]; qp[1] = rootPos[1]; qp[2] = rootPos[2];
      qp[3] = rootQuat[0]; qp[4] = rootQuat[1]; qp[5] = rootQuat[2]; qp[6] = rootQuat[3];
      for (let k = 0; k < N; k++) qp[qadr[k]] = jointPos[k];
      for (let i = 0; i < model.nv; i++) qv[i] = 0;
      mujoco.mj_forward(model, data);
    },
  };
}
