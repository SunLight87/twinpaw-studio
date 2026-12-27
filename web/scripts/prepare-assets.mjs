/**
 * Copies unmodified onnxruntime-web WASM + Emscripten pthread glue (.mjs) into
 * web/public/ort/ so Vite production builds never fail to locate worker scripts
 * under numThreads > 1 or dedicated module workers.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const srcDir = path.join(root, "node_modules", "onnxruntime-web", "dist");
const outDir = path.join(root, "public", "ort");

fs.mkdirSync(outDir, { recursive: true });
for (const fname of ["ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]) {
  const src = path.join(srcDir, fname);
  const dst = path.join(outDir, fname);
  if (!fs.existsSync(src)) {
    throw new Error(`Missing required ORT asset: ${src}`);
  }
  fs.copyFileSync(src, dst);
}
console.log("[prepare-assets] Synced ort-wasm-simd-threaded.{mjs,wasm} -> public/ort/");
