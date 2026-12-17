import { defineConfig } from "vite";
import { copyFileSync, mkdirSync } from "node:fs";
import { resolve } from "node:path";

export default defineConfig({
  publicDir: "../public",
  build: { outDir: "dist" },
  plugins: [
    {
      name: "local-onnx-runtime",
      closeBundle() {
        const output = resolve("dist/runtime");
        mkdirSync(output, { recursive: true });
        for (const ext of ["mjs", "wasm"]) {
          const name = "ort-wasm-simd-threaded." + ext;
          copyFileSync(
            resolve("node_modules/onnxruntime-web/dist", name),
            resolve(output, name),
          );
        }
        copyFileSync(
          resolve("licenses/onnxruntime.txt"),
          resolve(output, "LICENSE.txt"),
        );
      },
    },
  ],
});
