/**
 * Dedicated Vite ES Module Worker for ALL ONNX Runtime Web inference.
 * - Eliminates main-thread UI freezing (0 ms Long Tasks on the UI thread).
 * - Sets `ort.env.wasm.proxy = false` and `wasmPaths = origin + "/ort/"` so ORT
 *   never attempts to self-re-execute a DOM-dependent Vite bundle in a worker.
 * - Serializes all init/run requests via a single Promise queue to make
 *   "multiple calls to initWasm()" and concurrent session races impossible.
 */
import * as ort from "onnxruntime-web/wasm";

interface VisionRunReq {
  id: number;
  type: "vision";
  modelUrl: string;
  imageData: Float32Array;
  imgSize: number;
  geomData: Float32Array;
}

interface U2NetRunReq {
  id: number;
  type: "u2net";
  modelUrl: string;
  imageData: Float32Array;
  releaseAfter?: boolean;
}

interface WarmupReq {
  id: number;
  type: "warmup";
  modelUrl: string;
}

type WorkerReq = VisionRunReq | U2NetRunReq | WarmupReq;

const workerGlobal = globalThis as unknown as {
  location: Location;
  navigator?: Navigator & { deviceMemory?: number };
  crossOriginIsolated?: boolean;
  postMessage: (msg: unknown, transfer?: Transferable[]) => void;
  onmessage: ((ev: MessageEvent<WorkerReq>) => void) | null;
};

let ortConfigured = false;
let activeBackendLabel = "onnxruntime-web Worker (WASM SIMD)";
let isLowMemoryDevice = false;

let visionSession: ort.InferenceSession | null = null;
let loadedVisionUrl = "";
let u2netSession: ort.InferenceSession | null = null;
let loadedU2NetUrl = "";

// Strict single-lane execution queue prevents initWasm / WASM heap races
let queue: Promise<void> = Promise.resolve();

function configureOrtOnce(): void {
  if (ortConfigured) return;
  ortConfigured = true;

  const ua = workerGlobal.navigator?.userAgent || "";
  const isMobile = /Android|iPhone|iPad|iPod/i.test(ua);
  const devMem = workerGlobal.navigator?.deviceMemory;
  const hw = workerGlobal.navigator?.hardwareConcurrency || 4;
  isLowMemoryDevice = isMobile || (devMem !== undefined && devMem <= 4);

  const isolated = Boolean(workerGlobal.crossOriginIsolated);
  let threads = 1;
  if (isolated) {
    if (devMem !== undefined && devMem <= 2) threads = 1;
    else if (isLowMemoryDevice) threads = 2;
    else threads = Math.min(4, Math.max(1, hw));
  }

  ort.env.wasm.wasmPaths = `${workerGlobal.location.origin}/ort/`;
  ort.env.wasm.simd = true;
  ort.env.wasm.proxy = false;
  ort.env.wasm.numThreads = threads;
  activeBackendLabel = `WASM SIMD Worker (${threads}t${isolated ? ", COOP/COEP" : ""})`;
}

async function getVisionSession(modelUrl: string): Promise<ort.InferenceSession> {
  configureOrtOnce();
  if (visionSession && loadedVisionUrl === modelUrl) return visionSession;
  if (visionSession) {
    await visionSession.release().catch(() => {});
    visionSession = null;
  }
  visionSession = await ort.InferenceSession.create(modelUrl, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
    enableCpuMemArena: !isLowMemoryDevice,
  });
  loadedVisionUrl = modelUrl;
  return visionSession;
}

async function getU2NetSession(modelUrl: string): Promise<ort.InferenceSession> {
  configureOrtOnce();
  if (u2netSession && loadedU2NetUrl === modelUrl) return u2netSession;
  if (u2netSession) {
    await u2netSession.release().catch(() => {});
    u2netSession = null;
  }
  u2netSession = await ort.InferenceSession.create(modelUrl, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
    enableCpuMemArena: !isLowMemoryDevice,
  });
  loadedU2NetUrl = modelUrl;
  return u2netSession;
}

async function handleRequest(req: WorkerReq): Promise<void> {
  try {
    if (req.type === "warmup") {
      await getVisionSession(req.modelUrl);
      workerGlobal.postMessage({ id: req.id, ok: true, backend: activeBackendLabel });
      return;
    }

    if (req.type === "vision") {
      const sess = await getVisionSession(req.modelUrl);
      const imageTensor = new ort.Tensor("float32", req.imageData, [1, 3, req.imgSize, req.imgSize]);
      const geomTensor = new ort.Tensor("float32", req.geomData, [1, 4]);
      const feeds: Record<string, ort.Tensor> = { image: imageTensor };
      if (sess.inputNames.includes("geom")) {
        feeds.geom = geomTensor;
      }
      const out = await sess.run(feeds);

      const pawLogit = (out.paw_logit.data as Float32Array)[0];
      const flagLogits = new Float32Array(out.flag_logits.data as Float32Array);
      const speciesLogits = new Float32Array(out.species_logits.data as Float32Array);
      const minProtoDist = (out.min_proto_dist.data as Float32Array)[0];
      const embedding = new Float32Array(out.embedding.data as Float32Array);
      const imagenetPetProb = out.imagenet_pet_prob
        ? (out.imagenet_pet_prob.data as Float32Array)[0]
        : null;

      workerGlobal.postMessage(
        {
          id: req.id,
          ok: true,
          backend: activeBackendLabel,
          pawLogit,
          flagLogits,
          speciesLogits,
          minProtoDist,
          embedding,
          imagenetPetProb,
        },
        [flagLogits.buffer, speciesLogits.buffer, embedding.buffer]
      );
      return;
    }

    if (req.type === "u2net") {
      const sess = await getU2NetSession(req.modelUrl);
      const inputName = sess.inputNames[0];
      const results = await sess.run({
        [inputName]: new ort.Tensor("float32", req.imageData, [1, 3, 320, 320]),
      });
      const rawOut = results[sess.outputNames[0]].data as Float32Array;
      const area = 320 * 320;
      let lo = Infinity;
      let hi = -Infinity;
      for (let i = 0; i < area; i++) {
        const v = rawOut[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      const mask320 = new Float32Array(area);
      const span = hi - lo;
      let fgCnt = 0;
      for (let i = 0; i < area; i++) {
        const v = span > 1e-6 ? (rawOut[i] - lo) / span : 0;
        mask320[i] = v;
        if (v > 0.45) fgCnt++;
      }

      if (req.releaseAfter || isLowMemoryDevice) {
        await u2netSession?.release().catch(() => {});
        u2netSession = null;
        loadedU2NetUrl = "";
      }

      workerGlobal.postMessage(
        {
          id: req.id,
          ok: true,
          backend: activeBackendLabel,
          mask320,
          fgAreaRatio: fgCnt / area,
        },
        [mask320.buffer]
      );
    }
  } catch (err) {
    workerGlobal.postMessage({
      id: req.id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    });
  }
}

workerGlobal.onmessage = (ev: MessageEvent<WorkerReq>) => {
  const req = ev.data;
  queue = queue.then(() => handleRequest(req));
};
