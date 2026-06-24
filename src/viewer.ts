// three.js renderer for the R2 + ground + follow camera + (optional) reference markers.
// STUB: build the scene from the MuJoCo model geometry (mujoco_wasm exposes geom xpos/xquat
// per step; the zalo mujoco_wasm demo has a reference three.js builder to adapt). Keep the
// public surface below so main.ts is stable.

export interface Viewer {
  // Update body transforms from the sim each frame.
  sync(): void;
  // Optional translucent reference-marker spheres (TRACKING_BODY_NAMES world positions).
  setReferenceMarkers(positions: Float32Array | null): void;
  render(): void;
}

export function createViewer(_container: HTMLElement /*, sim */): Viewer {
  throw new Error("viewer.ts: implement three.js scene from the mujoco_wasm model (stub).");
}
