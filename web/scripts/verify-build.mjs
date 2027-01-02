/**
 * Post-build verification gate:
 * 1) Every file in dist/ is strictly < 25 MiB (Cloudflare Pages hard single-file limit).
 * 2) dist/ort/ort-wasm-simd-threaded.{mjs,wasm} exist (prevents Vite worker crash).
 * 3) dist/_headers exists with explicit /widget/* detachment.
 * 4) dist/widget/twinpaw-widget.js exists and contains ZERO innerHTML assignments.
 * 5) Main entry JS chunk does NOT eagerly bundle onnxruntime-web (verifies lazy split).
 * 6) Reports dist/models/ presence (warns if Kaggle artifacts are still syncing).
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const dist = path.join(root, "dist");
const MAX_BYTES = 25 * 1024 * 1024;
const errors = [];

function walk(dir) {
  const out = [];
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, ent.name);
    if (ent.isDirectory()) out.push(...walk(p));
    else out.push(p);
  }
  return out;
}

const files = walk(dist);
for (const f of files) {
  const sz = fs.statSync(f).size;
  if (sz >= MAX_BYTES) {
    errors.push(`File exceeds Cloudflare 25 MiB cap: ${path.relative(dist, f)} (${(sz / 1048576).toFixed(2)} MiB)`);
  }
}

for (const req of [
  "ort/ort-wasm-simd-threaded.mjs",
  "ort/ort-wasm-simd-threaded.wasm",
  "_headers",
  "widget/twinpaw-widget.js",
  "models/u2netp.onnx",
]) {
  if (!fs.existsSync(path.join(dist, req))) {
    errors.push(`Missing required dist asset: ${req}`);
  }
}

const widgetPath = path.join(dist, "widget/twinpaw-widget.js");
if (fs.existsSync(widgetPath)) {
  const wtxt = fs.readFileSync(widgetPath, "utf8");
  if (wtxt.includes("innerHTML")) {
    errors.push("Security gate failed: dist/widget/twinpaw-widget.js contains innerHTML!");
  }
}

const headersPath = path.join(dist, "_headers");
if (fs.existsSync(headersPath)) {
  const htxt = fs.readFileSync(headersPath, "utf8");
  if (!htxt.includes("! Cross-Origin-Resource-Policy") || !htxt.includes("Cross-Origin-Resource-Policy: cross-origin")) {
    errors.push("_headers missing explicit '!' detachment + cross-origin override for /widget/*");
  }
}

const dupWasm = fs.readdirSync(path.join(dist, "assets")).filter((f) => /^ort-wasm-.*\.wasm$/.test(f));
if (dupWasm.length > 0) {
  errors.push(`Duplicate ORT WASM bloat in dist/assets/: ${dupWasm.join(", ")} (already served via dist/ort/)`);
}

const entryJs = fs.readdirSync(path.join(dist, "assets")).find((f) => /^index-.*\.js$/.test(f));
if (entryJs) {
  const txt = fs.readFileSync(path.join(dist, "assets", entryJs), "utf8");
  if (txt.includes("ort-wasm-simd-threaded")) {
    errors.push(`Code-split gate failed: main entry ${entryJs} eagerly bundles onnxruntime-web!`);
  }
}

const missingModels = [
  "vision_meta.json",
  "adoption_compact_model.json",
  "rescue_twin_index.json",
  "validation_metrics.json",
].filter((f) => !fs.existsSync(path.join(dist, "models", f)));

if (errors.length > 0) {
  console.error("[verify-build] FAIL:\n  - " + errors.join("\n  - "));
  process.exit(1);
}
console.log(`[verify-build] PASS: ${files.length} files verified (<25 MiB, ORT worker assets ready, widget XSS-free, lazy entry split).`);
if (missingModels.length > 0) {
  console.warn(`[verify-build] PENDING Kaggle model sync: ${missingModels.join(", ")}`);
}
