// Load mm_db.json + mm_db.bin and wrap the big float arrays as zero-copy Float32Array views,
// then derive the brute-force search matrix (searchX) and its squared norms (searchSq).

import type { DbManifest, MotionDb } from "./types";

export async function loadMotionDb(base = "."): Promise<MotionDb> {
  const m: DbManifest = await (await fetch(`${base}/mm_db.json`)).json();
  const buf = await (await fetch(`${base}/${m.bin_file}`)).arrayBuffer();

  const view = (name: string): Float32Array => {
    const a = m.arrays[name];
    if (!a) throw new Error(`mm_db.bin missing array '${name}'`);
    // byteOffset must be 4-aligned (it is: every prior blob is float32 with whole shapes).
    return new Float32Array(buf, a.offset, a.bytes / 4);
  };

  const X = view("X");
  const joint_pos = view("joint_pos");
  const joint_vel = view("joint_vel");
  const simPos = view("simPos");
  const simVel = view("simVel");
  const simTheta = view("simTheta");
  const yawRate = view("yawRate");
  const rootZ = view("rootZ");
  const body_pos_w = m.arrays["body_pos_w"] ? view("body_pos_w") : undefined;

  // Derive the search matrix X[search_frames] (M,27) and squared norms.
  const F = m.feature_dim;
  const sf = m.search_frames;
  const M = sf.length;
  const searchX = new Float32Array(M * F);
  const searchSq = new Float32Array(M);
  for (let i = 0; i < M; i++) {
    const src = sf[i] * F;
    let s = 0;
    for (let k = 0; k < F; k++) {
      const v = X[src + k];
      searchX[i * F + k] = v;
      s += v * v;
    }
    searchSq[i] = s;
  }

  return { m, X, joint_pos, joint_vel, simPos, simVel, simTheta, yawRate, rootZ,
           body_pos_w, searchX, searchSq };
}
