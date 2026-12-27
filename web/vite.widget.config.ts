import { defineConfig } from "vite";
import { resolve } from "node:path";

export default defineConfig({
  publicDir: false,
  build: {
    outDir: "public/widget",
    emptyOutDir: true,
    lib: {
      entry: resolve(__dirname, "widget/twinpaw-widget.ts"),
      name: "TwinPawWidget",
      formats: ["iife"],
      fileName: () => "twinpaw-widget.js",
    },
    minify: true,
  },
});
