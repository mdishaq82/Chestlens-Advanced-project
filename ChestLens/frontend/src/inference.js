import * as ort from "onnxruntime-web/wasm";

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = {
  mjs: new URL("/runtime/ort-wasm-simd-threaded.mjs", location.href).href,
  wasm: new URL("/runtime/ort-wasm-simd-threaded.wasm", location.href).href,
};
let modelPromise;

export async function readJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw Error("Could not load " + url);
  return response.json();
}

async function loadModel() {
  const config = await readJSON("/research/model.json");
  const files = await Promise.all(
    config.parts.map(async (name) => {
      const r = await fetch("/research/" + name);
      if (!r.ok) throw Error("Could not load model weights.");
      return r.arrayBuffer();
    }),
  );
  const stream = new Blob(files)
    .stream()
    .pipeThrough(new DecompressionStream("gzip"));
  const bytes = await new Response(stream).arrayBuffer();
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  const hex = Array.from(new Uint8Array(digest), (x) =>
    x.toString(16).padStart(2, "0"),
  ).join("");
  if (hex !== config.sha256) throw Error("Model integrity check failed.");
  return ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
}
export async function analyze(file, mode, canvas) {
  if (mode === "api") {
    const r = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": file.type },
      body: file,
    });
    if (!r.ok) {
      const body = await r.json().catch(() => ({}));
      throw Error(body.detail || "Prediction failed.");
    }
    return r.json();
  }
  if (!modelPromise)
    modelPromise = loadModel().catch((e) => {
      modelPromise = undefined;
      throw e;
    });
  const session = await modelPromise;
  const n = canvas.width,
    pix = canvas.getContext("2d").getImageData(0, 0, n, n).data;
  const gray = new Float32Array(n * n);
  for (let i = 0; i < gray.length; i++)
    gray[i] =
      Math.round(
        0.299 * pix[4 * i] + 0.587 * pix[4 * i + 1] + 0.114 * pix[4 * i + 2],
      ) / 255;
  const out = await session.run({
    gray: new ort.Tensor("float32", gray, [1, 1, n, n]),
  });
  const [, , h, w] = out.maps.dims;
  const maps = Array.from({ length: out.scores.data.length }, (_, k) =>
    Array.from({ length: h }, (_, y) =>
      Array.from(out.maps.data.slice((k * h + y) * w, (k * h + y + 1) * w)),
    ),
  );
  return { scores: Array.from(out.scores.data), maps };
}
