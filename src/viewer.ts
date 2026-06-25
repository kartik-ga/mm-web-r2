// three.js renderer for the R2: builds geometry from the COMPILED MuJoCo model (mesh geoms),
// syncs body transforms each frame from data.xpos/xquat, with a follow + orbit camera.
//
// Coordinate frames: MuJoCo is z-up, three.js is y-up. Everything robot-related lives under
// `root`, a group rotated -90° about X — equivalent to zalo's per-element swizzle but applied
// once globally, so raw MuJoCo xpos/xquat/vertices stay consistent under it.

import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { Sim } from "./sim";

const GEOM_MESH = 7;

export interface Viewer {
  sync(): void;
  setReferenceMarkers(positions: Float32Array | null): void;
  render(): void;
}

export function createViewer(container: HTMLElement, sim: Sim): Viewer {
  const { model, data } = sim;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0b0d10);
  const camera = new THREE.PerspectiveCamera(50, container.clientWidth / container.clientHeight, 0.01, 100);
  camera.position.set(2.2, 1.6, 2.2);

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  // Cap pixel ratio: on HiDPI/retina screens the native ratio (2–3×) quadruples shading +
  // shadow cost for little visible gain. 1.5 keeps it crisp without tanking FPS.
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
  renderer.setSize(container.clientWidth, container.clientHeight);
  renderer.shadowMap.enabled = true;
  container.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(0, 0.7, 0);

  scene.add(new THREE.HemisphereLight(0xffffff, 0x444466, 1.0));
  const sun = new THREE.DirectionalLight(0xffffff, 2.0);
  sun.position.set(3, 6, 4); sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  scene.add(sun);

  // Ground (three world, y-up) — independent of the model's plane geom. The MuJoCo plane is
  // already infinite for physics; here we make the *visuals* feel endless by recentring a
  // large patch + grid under the robot each frame (grid snapped to its 1-unit cells so the
  // lines appear stationary rather than sliding). See sync().
  const GROUND_SIZE = 400, GRID_CELLS = 200; // grid spans 200 units at 1 unit/cell
  const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(GROUND_SIZE, GROUND_SIZE),
    new THREE.MeshStandardMaterial({ color: 0x20242b, roughness: 1 }));
  ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true;
  scene.add(ground);
  const grid = new THREE.GridHelper(GRID_CELLS, GRID_CELLS, 0x335577, 0x223344);
  scene.add(grid);

  // Robot under a -90°X group (MuJoCo z-up -> three y-up).
  const root = new THREE.Group();
  root.rotation.x = -Math.PI / 2;
  scene.add(root);

  // Build one Object3D per body, mesh geoms as children at their local geom pose.
  const bodies: Record<number, THREE.Object3D> = {};
  const meshCache: Record<number, THREE.BufferGeometry> = {};
  const wxyz2three = (q: any, i: number) =>
    new THREE.Quaternion(q[i * 4 + 1], q[i * 4 + 2], q[i * 4 + 3], q[i * 4 + 0]);

  for (let g = 0; g < model.ngeom; g++) {
    if (model.geom_group[g] >= 3) continue;        // skip collision-only groups
    if (model.geom_type[g] !== GEOM_MESH) continue; // R2 visuals are meshes; skip plane/etc.
    const b = model.geom_bodyid[g] as number;
    if (!(b in bodies)) { bodies[b] = new THREE.Object3D(); root.add(bodies[b]); }

    const meshID = model.geom_dataid[g] as number;
    if (!(meshID in meshCache)) {
      const va = model.mesh_vertadr[meshID] as number, vn = model.mesh_vertnum[meshID] as number;
      const fa = model.mesh_faceadr[meshID] as number, fn = model.mesh_facenum[meshID] as number;
      const verts = (model.mesh_vert as Float32Array).subarray(va * 3, (va + vn) * 3);
      const faces = (model.mesh_face as Int32Array).subarray(fa * 3, (fa + fn) * 3);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(Float32Array.from(verts), 3));
      geo.setIndex(new THREE.BufferAttribute(Uint32Array.from(faces), 1));
      geo.computeVertexNormals();
      meshCache[meshID] = geo;
    }
    const rgba = model.geom_rgba;
    const mat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(rgba[g * 4], rgba[g * 4 + 1], rgba[g * 4 + 2]),
      metalness: 0.6, roughness: 0.4,
    });
    const mesh = new THREE.Mesh(meshCache[meshID], mat);
    mesh.castShadow = true; mesh.receiveShadow = true;
    mesh.position.set(model.geom_pos[g * 3], model.geom_pos[g * 3 + 1], model.geom_pos[g * 3 + 2]);
    mesh.quaternion.copy(wxyz2three(model.geom_quat, g));
    bodies[b].add(mesh);
  }

  // Reference markers (optional; spheres at tracked-body world positions).
  const markerGroup = new THREE.Group(); root.add(markerGroup);

  const followTarget = new THREE.Vector3();
  const tmp = new THREE.Vector3();

  function onResize() {
    camera.aspect = container.clientWidth / container.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(container.clientWidth, container.clientHeight);
  }
  window.addEventListener("resize", onResize);

  return {
    sync() {
      const xp = data.xpos, xq = data.xquat;
      for (const k in bodies) {
        const b = +k;
        bodies[b].position.set(xp[b * 3], xp[b * 3 + 1], xp[b * 3 + 2]);
        bodies[b].quaternion.copy(wxyz2three(xq, b));
      }
      // follow camera: keep orbit target near the robot root (body 1), smoothed
      tmp.set(xp[3], xp[4], xp[5]).applyEuler(root.rotation); // into three world
      // endless floor: recentre ground under the robot; snap grid to integer cells so the
      // lines look fixed in the world instead of sliding with the robot.
      ground.position.set(tmp.x, 0, tmp.z);
      // lift the grid 2 mm above the ground so the two coplanar surfaces don't z-fight
      // (the flicker that looks like jitter), and snap to whole cells so lines stay put.
      grid.position.set(Math.round(tmp.x), 0.002, Math.round(tmp.z));
      followTarget.lerp(tmp, 0.1);
      const delta = tmp.clone().sub(controls.target);
      controls.target.copy(followTarget);
      camera.position.add(delta.multiplyScalar(0.1));
    },
    setReferenceMarkers(positions: Float32Array | null) {
      markerGroup.clear();
      if (!positions) return;
      const geo = new THREE.SphereGeometry(0.04);
      const mat = new THREE.MeshBasicMaterial({ color: 0xff5544, transparent: true, opacity: 0.6 });
      for (let i = 0; i < positions.length; i += 3) {
        const s = new THREE.Mesh(geo, mat);
        s.position.set(positions[i], positions[i + 1], positions[i + 2]);
        markerGroup.add(s);
      }
    },
    render() {
      controls.update();
      renderer.render(scene, camera);
    },
  };
}
