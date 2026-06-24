// Shared types for the motion-matching DB bundle and obs metadata.
// Mirrors what `ga_mjlab.eval.mm_web_export` writes (mm_db.json + mm_db.bin).

export interface ArrayMeta { offset: number; bytes: number; shape: number[]; dtype: "float32"; }

export interface ObsMeta {
  n_joints: number;
  history_len: number;
  history_newest_last: boolean;
  num_future: number;
  frame_skip: number;
  future_offsets: number[];
  history_blocks: [string, number][]; // [name, width], in concat order
  tracking_joint_order: string[];
  isaac_joint_order: string[];
  mj_to_isaac: number[];
  isaac_to_mj: number[];
  default_qpos_mj: number[];
  default_isaac: number[];
  signs_tracking: number[];
  action_scale_isaac: number[];
  gravity_vec: [number, number, number];
}

export interface DbManifest {
  format_version: number;
  fps: number; dt: number;
  n_frames: number; n_joints: number; pose_dim: number; feature_dim: number;
  horizons: number[]; search_tail: number;
  max_speed: number; turn_rate: number; search_time: number;
  current_bias: number; blend_decay: number; max_skill_frames: number;
  Xoffset: number[]; Xscale: number[];
  clip_names: string[]; clip_starts: number[]; clip_stops: number[]; clip_skill: number[];
  search_frames: number[]; search_clip: number[];
  skill_pool_jump: number[]; skill_pool_squat: number[];
  skill_ids: { jump: number; squat: number };
  obs_meta: ObsMeta;
  bin_file: string;
  arrays: Record<string, ArrayMeta>;
}

// Float32 views into mm_db.bin, plus the manifest.
export interface MotionDb {
  m: DbManifest;
  X: Float32Array;          // (T*27)
  joint_pos: Float32Array;  // (T*12)
  joint_vel: Float32Array;  // (T*12)
  simPos: Float32Array;     // (T*3)
  simVel: Float32Array;     // (T*3)
  simTheta: Float32Array;   // (T,)
  yawRate: Float32Array;    // (T,)
  rootZ: Float32Array;      // (T,) anchor world height (for robot init)
  body_pos_w?: Float32Array; // (T*7*3) if exported --with_markers
  // derived at load:
  searchX: Float32Array;    // (M*27) = X[search_frames]
  searchSq: Float32Array;   // (M,)   = ||searchX_i||^2
}

export const SKILL_LOCO = 0, SKILL_JUMP = 1, SKILL_SQUAT = 2;
