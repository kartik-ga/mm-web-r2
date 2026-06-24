# Atom R2 — Keyboard Motion Matching in the browser (policy + physics in-loop)

Steer the Atom R2 humanoid around with the keyboard. A motion-matching search stitches
retargeted clips into a live **reference** motion; the **deployable tracking policy** (ONNX)
follows it inside a **MuJoCo physics** sim — all client-side in the browser.

```
W / S   speed +/- 0.5 m/s (S reverses)      J   jump
A / D   turn left / right                    C   squat
Space   stop      drag orbit · scroll zoom
```

This is the browser port of `ga_mjlab`'s `eval_deployable_r2.py --keyboard`.

## Status

| piece | file | state |
|---|---|---|
| Motion DB loader | `src/dataLoader.ts` | ✅ implemented |
| Motion matcher (brute-force NN) | `src/matcher.ts` | ✅ ported (verify via parity test) |
| 660-d obs packing | `src/obs.ts` | ✅ ported (verify via parity test) |
| Policy (onnxruntime-web) | `src/policy.ts` | ✅ implemented |
| Keyboard input | `src/input.ts` | ✅ implemented |
| **Physics (mujoco_wasm)** | `src/sim.ts` | ⛔ **stub — vendor mujoco_wasm** |
| **Renderer (three.js)** | `src/viewer.ts` | ⛔ stub |
| Main loop | `src/main.ts` | ✅ wired (runs once sim/viewer done) |

## Assets (already generated, in `public/`)

- `policy.onnx` — deployable actor (obs 660 → 12 actions), `model_step_077900`.
- `model/atom_r2dot0.xml` + `model/meshes_r2dot0/` — R2 model, self-contained.
  **Ankle PD gains patched to the training values (kp100/kv3)** and `timestep=0.002` set,
  to match `eval_deployable_r2.py --match_train_gains`.
- `mm_db.bin` + `mm_db.json` — the motion-matching database (120 clips, 35.7k frames) +
  `obs_meta` (joint orders / signs / scales / future offsets, exported, not transcribed).

Regenerate from `ga_mjlab`:
```
python -m ga_mjlab.eval.mm_web_export --mm_lib <.../soma_oracle17k_keep150/50hz> \
    --out public/mm_db --max_clips 120          # add --with_markers for reference spheres
```

## Verify the risky ports (no browser needed)

`tests/golden_trace.json` is a deterministic Python rollout (matcher + real ONNX). The
parity test replays it through the TS matcher + obs packing:
```
npm install && npm i -D tsx
npx tsx tests/parity.ts        # expects PASS: animFrame mismatches 0, obs err < 1e-4
```

## Run (after wiring physics)

```
npm install
npm run dev
```

## Remaining work

1. **Vendor mujoco_wasm** into `vendor/mujoco/` (e.g. a github.com/zalo/mujoco_wasm build:
   `mujoco_wasm.js` + `.wasm`) and implement `createSim()` in `src/sim.ts` against the `Sim`
   interface (load `public/model/` into MEMFS; timestep 0.002 × decimation 10 = 50 Hz).
2. Implement `src/viewer.ts` (three.js scene from the MuJoCo geometry; follow camera).
3. Run `tests/parity.ts` → green, then `npm run dev`.
4. (Optional) reference-marker overlay (regen DB `--with_markers`, feed `viewer.setReferenceMarkers`).

## Provenance / fidelity notes

- Sim contract mirrors `eval_deployable_r2.py`: 0.002 timestep, decimation 10 → 50 Hz; the
  deployable actor reads the reference only as future joint angles+velocities.
- Matcher excludes injured/limping clips, uses brute-force NN, stay-on-clip bias 0.25,
  skills (jump/squat) entered near clip start and ridden ≤2.5 s. See `ga_mjlab` memory.
