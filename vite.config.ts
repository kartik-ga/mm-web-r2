import { defineConfig } from "vite";

// Static, fully client-side. base "./" so it works on GitHub Pages / any subpath.
// onnxruntime-web ships its own .wasm; `exclude` keeps Vite from pre-bundling it so the
// runtime can fetch the wasm next to the bundle. Large assets (policy.onnx, mm_db.bin)
// live in public/ and are served verbatim.
export default defineConfig({
  base: "./",
  optimizeDeps: { exclude: ["onnxruntime-web"] },
  server: { fs: { allow: [".."] } },
});
