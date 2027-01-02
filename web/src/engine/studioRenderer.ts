import smartcrop from "smartcrop";
import { drawQrCodeOnCanvas } from "./qrCanvas";
import { computeContentKey, runU2NetMatting } from "./visionEngine";
import type { AdoptionProfileInput, CareMilestone, RescueTwinMatch, StudioPresetId, StudioResult } from "./types";

const PRESET_BACKDROPS: Record<
  StudioPresetId,
  { name: string; bgTop: string; bgBottom: string; accent: string; bokehAlpha: number }
> = {
  magazine: {
    name: "Warm Editorial Cover",
    bgTop: "#EFE5D6",
    bgBottom: "#DFCEB7",
    accent: "#C85531",
    bokehAlpha: 0.28,
  },
  bokeh: {
    name: "Sunlit Studio Bokeh",
    bgTop: "#F6EFE4",
    bgBottom: "#E7DFD2",
    accent: "#1B6655",
    bokehAlpha: 0.62,
  },
  cream: {
    name: "Gallery Cream Portrait",
    bgTop: "#FAF7F2",
    bgBottom: "#F1E9DD",
    accent: "#1C1917",
    bokehAlpha: 0.14,
  },
  sticker: {
    name: "Transparent Chat Sticker",
    bgTop: "transparent",
    bgBottom: "transparent",
    accent: "#C85531",
    bokehAlpha: 0,
  },
};

export const STUDIO_PRESETS = PRESET_BACKDROPS;

// Lightweight content-keyed LRU cache for 320x320 matting masks ONLY (~409 KB per entry, max 3 entries).
// Never retains HTMLCanvasElements (protects iOS Safari canvas budget) or aspect-locked crops.
interface CachedMaskEntry {
  mask320: Float32Array;
  fgAreaRatio: number;
  mattingMs: number;
}
const maskCache = new Map<string, CachedMaskEntry>();
const MAX_MASK_CACHE = 3;

function getCachedMask(key: string): CachedMaskEntry | undefined {
  const hit = maskCache.get(key);
  if (!hit) return undefined;
  maskCache.delete(key);
  maskCache.set(key, hit);
  return hit;
}

function setCachedMask(key: string, entry: CachedMaskEntry): void {
  if (maskCache.has(key)) maskCache.delete(key);
  maskCache.set(key, entry);
  while (maskCache.size > MAX_MASK_CACHE) {
    const oldest = maskCache.keys().next().value;
    if (oldest !== undefined) maskCache.delete(oldest);
    else break;
  }
}

export function clearStudioCache(): void {
  maskCache.clear();
}

function getSourceDims(source: HTMLImageElement | HTMLCanvasElement): { w: number; h: number } {
  if (source instanceof HTMLImageElement) {
    return { w: source.naturalWidth, h: source.naturalHeight };
  }
  return { w: source.width, h: source.height };
}

/**
 * Safari/iOS-safe 3x3 separable box blur directly on a 320x320 Float32Array mask (< 0.5 ms).
 * Replaces `ctx.filter = "blur(1.5px)"`, which is silently ignored on Safari & iOS WebKit.
 */
function smoothMask320(mask: Float32Array): Float32Array {
  const N = 320;
  const tmp = new Float32Array(N * N);
  const out = new Float32Array(N * N);
  for (let y = 0; y < N; y++) {
    const row = y * N;
    for (let x = 0; x < N; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x < N - 1 ? x + 1 : N - 1;
      tmp[row + x] = (mask[row + xm] + mask[row + x] + mask[row + xp]) / 3;
    }
  }
  for (let y = 0; y < N; y++) {
    const ym = y > 0 ? (y - 1) * N : 0;
    const y0 = y * N;
    const yp = y < N - 1 ? (y + 1) * N : (N - 1) * N;
    for (let x = 0; x < N; x++) {
      out[y0 + x] = (tmp[ym + x] + tmp[y0 + x] + tmp[yp + x]) / 3;
    }
  }
  return out;
}

/**
 * Safari/iOS-safe hardware bilinear downscale/upscale blur pyramid (< 1.5 ms).
 * Replaces `ctx.filter = "blur(20px)"`, preventing sharp kennel ghosting on iOS Safari.
 */
function drawPyramidBlurredBackdrop(
  ctx: CanvasRenderingContext2D,
  source: HTMLImageElement | HTMLCanvasElement,
  crop: { x: number; y: number; w: number; h: number },
  outW: number,
  outH: number,
  alpha: number
): void {
  const s1 = document.createElement("canvas");
  s1.width = 48;
  s1.height = 60;
  const c1 = s1.getContext("2d")!;
  c1.imageSmoothingEnabled = true;
  c1.imageSmoothingQuality = "high";
  c1.drawImage(source, crop.x, crop.y, crop.w, crop.h, 0, 0, 48, 60);

  const s2 = document.createElement("canvas");
  s2.width = 20;
  s2.height = 25;
  const c2 = s2.getContext("2d")!;
  c2.imageSmoothingEnabled = true;
  c2.imageSmoothingQuality = "high";
  c2.drawImage(s1, 0, 0, 20, 25);

  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(s2, -24, -24, outW + 48, outH + 48);
  ctx.restore();

  s1.width = 0;
  s1.height = 0;
  s2.width = 0;
  s2.height = 0;
}

function computeSaliencyCrop(
  mask320: Float32Array,
  origW: number,
  origH: number,
  targetRatio = 4 / 5
): { x: number; y: number; w: number; h: number; validMask: boolean } {
  let minX = 320;
  let maxX = 0;
  let minY = 320;
  let maxY = 0;
  let sumW = 0;
  let cxSum = 0;
  let cySum = 0;
  let fgCount = 0;

  for (let y = 0; y < 320; y++) {
    for (let x = 0; x < 320; x++) {
      const m = mask320[y * 320 + x];
      if (m > 0.42) {
        fgCount++;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        cxSum += x * m;
        cySum += y * m;
        sumW += m;
      }
    }
  }

  const fgRatio = fgCount / (320 * 320);
  if (fgCount < 60 || fgRatio < 0.04 || fgRatio > 0.94) {
    const cropW = Math.min(origW, Math.round(origH * targetRatio));
    const cropH = Math.min(origH, Math.round(cropW / targetRatio));
    return {
      x: Math.max(0, Math.round((origW - cropW) / 2)),
      y: Math.max(0, Math.round((origH - cropH) / 2)),
      w: Math.max(1, cropW),
      h: Math.max(1, cropH),
      validMask: false,
    };
  }

  const sx = origW / 320;
  const sy = origH / 320;
  const bw = (maxX - minX) * sx;
  const bh = (maxY - minY) * sy;
  const cx = (cxSum / sumW) * sx;
  const cy = (cySum / sumW) * sy;

  let cropW = Math.min(origW, Math.max(bw * 1.45, Math.min(origW, origH) * 0.62));
  let cropH = cropW / targetRatio;
  if (cropH < bh * 1.32) {
    cropH = Math.min(origH, bh * 1.38);
    cropW = Math.min(origW, cropH * targetRatio);
  }
  if (cropH > origH) {
    cropH = origH;
    cropW = Math.min(origW, cropH * targetRatio);
  }

  const left = Math.max(0, Math.min(origW - cropW, cx - cropW * 0.5));
  const top = Math.max(0, Math.min(origH - cropH, cy - cropH * 0.46));

  return {
    x: Math.round(left),
    y: Math.round(top),
    w: Math.max(1, Math.round(cropW)),
    h: Math.max(1, Math.round(cropH)),
    validMask: true,
  };
}

function buildCroppedMaskCanvas(
  smoothMask: Float32Array,
  origW: number,
  origH: number,
  crop: { x: number; y: number; w: number; h: number },
  outW: number,
  outH: number
): HTMLCanvasElement {
  const fullMask = document.createElement("canvas");
  fullMask.width = 320;
  fullMask.height = 320;
  const fctx = fullMask.getContext("2d")!;
  const imgData = fctx.createImageData(320, 320);
  for (let i = 0; i < 320 * 320; i++) {
    const a = Math.max(0, Math.min(1, (smoothMask[i] - 0.18) / 0.62));
    const byte = Math.round(a * 255);
    const p = i * 4;
    imgData.data[p] = 255;
    imgData.data[p + 1] = 255;
    imgData.data[p + 2] = 255;
    imgData.data[p + 3] = byte;
  }
  fctx.putImageData(imgData, 0, 0);

  const out = document.createElement("canvas");
  out.width = outW;
  out.height = outH;
  const octx = out.getContext("2d")!;
  octx.imageSmoothingEnabled = true;
  octx.imageSmoothingQuality = "high";
  octx.drawImage(
    fullMask,
    (crop.x / origW) * 320,
    (crop.y / origH) * 320,
    (crop.w / origW) * 320,
    (crop.h / origH) * 320,
    0,
    0,
    outW,
    outH
  );
  fullMask.width = 0;
  fullMask.height = 0;
  return out;
}

function canvasToBlobUrl(canvas: HTMLCanvasElement, mime: "image/jpeg" | "image/png", quality?: number): Promise<string> {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (!blob) {
          reject(new Error("Canvas export failed"));
          return;
        }
        resolve(URL.createObjectURL(blob));
      },
      mime,
      quality
    );
  });
}

/**
 * Safari/iOS-safe 2D separable circular-approx morphological dilation on a 320x320 Float32Array mask (< 2 ms).
 * Creates a smooth continuous vinyl die-cut white sticker border (512x512 WhatsApp/Telegram spec).
 */
function dilateMask320(mask: Float32Array, radius = 6): Float32Array {
  const N = 320;
  const tmp = new Float32Array(N * N);
  const out = new Float32Array(N * N);
  for (let y = 0; y < N; y++) {
    const row = y * N;
    for (let x = 0; x < N; x++) {
      let mx = 0;
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(N - 1, x + radius);
      for (let k = x0; k <= x1; k++) {
        const v = mask[row + k];
        if (v > mx) mx = v;
      }
      tmp[row + x] = mx;
    }
  }
  for (let y = 0; y < N; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(N - 1, y + radius);
    for (let x = 0; x < N; x++) {
      let mx = 0;
      for (let k = y0; k <= y1; k++) {
        const v = tmp[k * N + x];
        if (v > mx) mx = v;
      }
      out[y * N + x] = mx;
    }
  }
  return smoothMask320(out);
}

function renderStudioCanvas(
  source: HTMLImageElement | HTMLCanvasElement,
  smoothMask: Float32Array | null,
  crop: { x: number; y: number; w: number; h: number },
  preset: StudioPresetId,
  outW: number,
  outH: number,
  useMatting: boolean,
  watermark: boolean,
  petNameLabel?: string
): HTMLCanvasElement {
  const { w: origW, h: origH } = getSourceDims(source);
  const canvas = document.createElement("canvas");
  canvas.width = outW;
  canvas.height = outH;
  const ctx = canvas.getContext("2d")!;
  const style = PRESET_BACKDROPS[preset];

  const fgCanvas = document.createElement("canvas");
  fgCanvas.width = outW;
  fgCanvas.height = outH;
  const fgCtx = fgCanvas.getContext("2d")!;
  fgCtx.imageSmoothingEnabled = true;
  fgCtx.imageSmoothingQuality = "high";
  fgCtx.drawImage(source, crop.x, crop.y, crop.w, crop.h, 0, 0, outW, outH);

  if (useMatting && smoothMask) {
    const maskCanvas = buildCroppedMaskCanvas(smoothMask, origW, origH, crop, outW, outH);
    fgCtx.globalCompositeOperation = "destination-in";
    fgCtx.drawImage(maskCanvas, 0, 0);
    fgCtx.globalCompositeOperation = "source-over";
    maskCanvas.width = 0;
    maskCanvas.height = 0;
  }

  if (preset === "sticker") {
    ctx.clearRect(0, 0, outW, outH);
    const pad = Math.round(outW * 0.07);
    if (useMatting && smoothMask) {
      // Smooth continuous vinyl die-cut sticker border via morphological Float32Array mask dilation
      const dilated = dilateMask320(smoothMask, 7);
      const borderMask = buildCroppedMaskCanvas(dilated, origW, origH, crop, outW - pad * 2, outH - pad * 2);
      ctx.save();
      ctx.shadowColor = "rgba(28, 25, 23, 0.22)";
      ctx.shadowBlur = Math.round(outW * 0.028);
      ctx.shadowOffsetY = Math.round(outH * 0.012);
      ctx.drawImage(borderMask, pad, pad);
      ctx.restore();
      borderMask.width = 0;
      borderMask.height = 0;
      ctx.drawImage(fgCanvas, pad, pad, outW - pad * 2, outH - pad * 2);
    } else {
      ctx.drawImage(fgCanvas, pad, pad, outW - pad * 2, outH - pad * 2);
    }
  } else {
    const grad = ctx.createLinearGradient(0, 0, 0, outH);
    grad.addColorStop(0, style.bgTop);
    grad.addColorStop(1, style.bgBottom);
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, outW, outH);

    const rad = ctx.createRadialGradient(
      outW * 0.5,
      outH * 0.38,
      outW * 0.05,
      outW * 0.5,
      outH * 0.45,
      outW * 0.72
    );
    rad.addColorStop(0, "rgba(255, 255, 255, 0.55)");
    rad.addColorStop(1, "rgba(255, 255, 255, 0)");
    ctx.fillStyle = rad;
    ctx.fillRect(0, 0, outW, outH);

    if (useMatting && smoothMask) {
      drawPyramidBlurredBackdrop(ctx, source, crop, outW, outH, style.bokehAlpha);
      ctx.drawImage(fgCanvas, 0, 0);
    } else {
      ctx.drawImage(fgCanvas, 0, 0);
    }

    if (preset === "magazine") {
      ctx.save();
      ctx.fillStyle = "rgba(28, 25, 23, 0.86)";
      ctx.font = `600 ${Math.round(outW * 0.11)}px Fraunces, Georgia, serif`;
      ctx.textAlign = "center";
      ctx.fillText("PAW EDITION", outW / 2, Math.round(outH * 0.135));

      ctx.fillStyle = style.accent;
      ctx.fillRect(outW * 0.36, Math.round(outH * 0.155), outW * 0.28, Math.max(2, Math.round(outH * 0.004)));

      const stripH = Math.round(outH * 0.13);
      const bGrad = ctx.createLinearGradient(0, outH - stripH * 1.4, 0, outH);
      bGrad.addColorStop(0, "rgba(28,25,23,0)");
      bGrad.addColorStop(1, "rgba(28,25,23,0.72)");
      ctx.fillStyle = bGrad;
      ctx.fillRect(0, outH - stripH * 1.4, outW, stripH * 1.4);

      ctx.fillStyle = "#FAF7F2";
      ctx.textAlign = "left";
      ctx.font = `600 ${Math.round(outW * 0.044)}px "Plus Jakarta Sans", sans-serif`;
      ctx.fillText(petNameLabel || "Studio Portrait", Math.round(outW * 0.06), Math.round(outH * 0.925));
      ctx.font = `400 ${Math.round(outW * 0.026)}px "Plus Jakarta Sans", sans-serif`;
      ctx.fillStyle = "rgba(250, 247, 242, 0.85)";
      ctx.fillText("Digital foster keepsake for overlooked rescue twins · TwinPaw", Math.round(outW * 0.06), Math.round(outH * 0.962));
      ctx.restore();
    }
  }

  fgCanvas.width = 0;
  fgCanvas.height = 0;

  if (watermark) {
    ctx.save();
    ctx.translate(outW / 2, outH / 2);
    ctx.rotate(-0.35);
    ctx.fillStyle = "rgba(28, 25, 23, 0.20)";
    ctx.font = `600 ${Math.round(outW * 0.055)}px "Plus Jakarta Sans", sans-serif`;
    ctx.textAlign = "center";
    ctx.fillText("TwinPaw Preview · Unlock HD", 0, 0);
    ctx.restore();
  }

  return canvas;
}

export async function runStudioMakeover(
  source: HTMLImageElement | HTMLCanvasElement,
  beforePaw: number,
  preset: StudioPresetId,
  options?: {
    unlocked?: boolean;
    petName?: string;
    cacheKeyHint?: string;
    skipMatting?: boolean;
    includeSticker?: boolean;
  }
): Promise<StudioResult> {
  const tRender0 = performance.now();
  const { w: origW, h: origH } = getSourceDims(source);
  const targetRatio = preset === "sticker" ? 1 : 4 / 5;

  let smoothMask: Float32Array | null = null;
  let fgAreaRatio = 0;
  let mattingMs = 0;
  let cacheHit = false;
  let crop: { x: number; y: number; w: number; h: number; validMask: boolean };

  if (!options?.skipMatting) {
    const cacheKey = computeContentKey(source, options?.cacheKeyHint);
    const cached = getCachedMask(cacheKey);
    if (cached) {
      smoothMask = cached.mask320;
      fgAreaRatio = cached.fgAreaRatio;
      mattingMs = 0;
      cacheHit = true;
    } else {
      const m = await runU2NetMatting(source);
      smoothMask = smoothMask320(m.mask320);
      fgAreaRatio = m.fgAreaRatio;
      mattingMs = m.mattingMs;
      setCachedMask(cacheKey, { mask320: smoothMask, fgAreaRatio, mattingMs });
    }
    crop = computeSaliencyCrop(smoothMask, origW, origH, targetRatio);
  } else {
    crop = {
      x: 0,
      y: 0,
      w: origW,
      h: origH,
      validMask: false,
    };
  }

  // Fallback to MIT smartcrop.js framing when matting is skipped or mask confidence is weak
  if (!crop.validMask) {
    try {
      const sc = await smartcrop.crop(source, { width: 400, height: Math.round(400 / targetRatio) });
      if (sc?.topCrop) {
        crop = {
          x: Math.round(sc.topCrop.x),
          y: Math.round(sc.topCrop.y),
          w: Math.max(1, Math.round(sc.topCrop.width)),
          h: Math.max(1, Math.round(sc.topCrop.height)),
          validMask: false,
        };
      }
    } catch {
      const cw = Math.min(origW, Math.round(origH * targetRatio));
      const ch = Math.min(origH, Math.round(cw / targetRatio));
      crop = {
        x: Math.max(0, Math.round((origW - cw) / 2)),
        y: Math.max(0, Math.round((origH - ch) / 2)),
        w: Math.max(1, cw),
        h: Math.max(1, ch),
        validMask: false,
      };
    }
  }

  const outW = preset === "sticker" ? 512 : 640;
  const outH = preset === "sticker" ? 512 : 800;

  const beforeCanvas = document.createElement("canvas");
  beforeCanvas.width = outW;
  beforeCanvas.height = outH;
  const bctx = beforeCanvas.getContext("2d")!;
  bctx.fillStyle = "#E7DFD3";
  bctx.fillRect(0, 0, outW, outH);
  const fitScale = Math.min(outW / origW, outH / origH);
  const dw = origW * fitScale;
  const dh = origH * fitScale;
  bctx.drawImage(source, (outW - dw) / 2, (outH - dh) / 2, dw, dh);

  const useMatting = Boolean(smoothMask && crop.validMask && !options?.skipMatting);
  const usedFallback = !options?.skipMatting && !crop.validMask;
  const fallbackReason = usedFallback
    ? "Low foreground separation detected. Applied non-destructive smartcrop framing."
    : null;

  const finalDisplayCanvas = renderStudioCanvas(
    source,
    smoothMask,
    crop,
    preset,
    outW,
    outH,
    useMatting,
    !options?.unlocked,
    options?.petName
  );

  // Use lightweight JPEG Blob ObjectURLs for non-transparent portraits (~58 KB vs ~497 KB PNG Base64)
  const beforeUrl = await canvasToBlobUrl(beforeCanvas, "image/jpeg", 0.9);
  const afterUrl = await canvasToBlobUrl(
    finalDisplayCanvas,
    preset === "sticker" ? "image/png" : "image/jpeg",
    preset === "sticker" ? undefined : 0.92
  );

  beforeCanvas.width = 0;
  beforeCanvas.height = 0;
  finalDisplayCanvas.width = 0;
  finalDisplayCanvas.height = 0;

  // Lazy sticker export: only render the 640x640 transparent PNG when explicitly requested
  let stickerUrl: string | null = null;
  if (preset === "sticker") {
    stickerUrl = afterUrl;
  } else if (options?.includeSticker) {
    const stickerCrop = smoothMask
      ? computeSaliencyCrop(smoothMask, origW, origH, 1)
      : crop;
    const stickerCanvas = renderStudioCanvas(
      source,
      smoothMask,
      stickerCrop,
      "sticker",
      512,
      512,
      Boolean(smoothMask && stickerCrop.validMask),
      !options?.unlocked,
      options?.petName
    );
    stickerUrl = await canvasToBlobUrl(stickerCanvas, "image/png");
    stickerCanvas.width = 0;
    stickerCanvas.height = 0;
  }

  return {
    preset,
    beforeUrl,
    afterUrl,
    stickerUrl,
    beforePaw,
    afterPaw: beforePaw,
    deltaPaw: 0,
    fgAreaRatio,
    usedFallback,
    fallbackReason,
    cropBox: { x: crop.x, y: crop.y, w: crop.w, h: crop.h },
    mattingMs,
    renderMs: Math.round(performance.now() - tRender0),
    cacheHit,
  };
}

/** Generate downloadable Side-by-Side Rescue Twin Impact Keepsake Card (user's photo + stylized anonymized twin emblem; zero raw PetFinder photos redistributed). */
export async function renderImpactKeepsakeCard(
  userStudioUrl: string,
  match: RescueTwinMatch,
  userPetName: string,
  amountRm: number,
  shelterNetRm: number
): Promise<string> {
  const c = document.createElement("canvas");
  c.width = 1200;
  c.height = 675;
  const ctx = c.getContext("2d")!;

  ctx.fillStyle = "#FAF7F2";
  ctx.fillRect(0, 0, 1200, 675);
  ctx.strokeStyle = "#E5DCCF";
  ctx.lineWidth = 2;
  ctx.strokeRect(24, 24, 1152, 627);

  const userImg = new Image();
  await new Promise<void>((res, rej) => {
    userImg.onload = () => res();
    userImg.onerror = rej;
    userImg.src = userStudioUrl;
  });
  ctx.drawImage(userImg, 56, 62, 420, 525);

  const rx = 524;
  ctx.fillStyle = "#1B6655";
  ctx.font = '600 18px "Plus Jakarta Sans", sans-serif';
  ctx.fillText("TwinPaw Studio · Digital Foster Keepsake (Simulated Demo)", rx, 98);

  ctx.fillStyle = "#1C1917";
  ctx.font = "600 42px Fraunces, Georgia, serif";
  ctx.fillText(`${userPetName || "Your Pet"} × ${match.pet.name}`, rx, 158);

  ctx.fillStyle = "#57534E";
  ctx.font = '400 20px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(
    `${(match.visualSimilarity * 100).toFixed(0)}% visual twin match · ${match.pet.breed} (${match.pet.state})`,
    rx,
    198
  );

  ctx.fillStyle = match.pet.coat_hex;
  ctx.beginPath();
  ctx.roundRect(rx, 232, 600, 168, 16);
  ctx.fill();
  ctx.fillStyle = "rgba(250, 247, 242, 0.94)";
  ctx.beginPath();
  ctx.roundRect(rx + 18, 250, 564, 132, 12);
  ctx.fill();

  ctx.fillStyle = "#1C1917";
  ctx.font = '600 22px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(match.pet.milestone.label, rx + 40, 294);
  ctx.fillStyle = "#57534E";
  ctx.font = '400 18px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(match.pet.milestone.impact_line, rx + 40, 328);
  ctx.fillStyle = "#C85531";
  ctx.font = '600 18px "JetBrains Mono", monospace';
  ctx.fillText(
    `Simulated Pledge: RM ${amountRm.toFixed(2)}  |  Verified Shelter Pool: RM ${shelterNetRm.toFixed(2)}`,
    rx + 40,
    364
  );

  ctx.fillStyle = "#57534E";
  ctx.font = '400 17px "Plus Jakarta Sans", sans-serif';
  ctx.fillText("Disbursed via KYC-verified partner shelters & direct vet care vouchers", rx, 456);
  ctx.fillText("Processed 100% in-browser via ONNX Runtime Web ($0.00 AI server cost)", rx, 488);

  const shareUrl = `${window.location.origin}/#/?twin=${encodeURIComponent(match.pet.id)}`;
  drawQrCodeOnCanvas(ctx, shareUrl, 1004, 442, 128, "#1C1917", "#FFFFFF");
  ctx.fillStyle = "#57534E";
  ctx.font = '500 13px "Plus Jakarta Sans", sans-serif';
  ctx.fillText("Scan to match", 1018, 588);

  ctx.fillStyle = "#78716C";
  ctx.font = '400 14px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(
    "Anonymized holdout metadata derived from PetFinder.my Kaggle datasets (no raw profile redistribution).",
    rx,
    588
  );

  const blobUrl = await canvasToBlobUrl(c, "image/png");
  c.width = 0;
  c.height = 0;
  return blobUrl;
}

/**
 * Generates a free, zero-CAC Viral 9:16 "Rescue Twin Reveal" Story Card (WhatsApp / IG / TikTok)
 * complete with a live scannable QR code deep-linking back to `#/?twin=<petId>`.
 */
export async function renderViralStoryCard(
  userStudioUrl: string,
  match: RescueTwinMatch,
  userPetName: string
): Promise<string> {
  const W = 720;
  const H = 1280;
  const c = document.createElement("canvas");
  c.width = W;
  c.height = H;
  const ctx = c.getContext("2d")!;

  ctx.fillStyle = "#FAF7F2";
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = "#C85531";
  ctx.fillRect(0, 0, W, 10);

  ctx.fillStyle = "#1B6655";
  ctx.font = '600 20px "Plus Jakarta Sans", sans-serif';
  ctx.fillText("TWINPAW STUDIO · MY SHELTER TWIN MATCH", 48, 66);

  ctx.fillStyle = "#1C1917";
  ctx.font = "600 42px Fraunces, Georgia, serif";
  ctx.fillText(`${userPetName || "My Pet"} found a twin!`, 48, 124);

  const img = new Image();
  await new Promise<void>((res, rej) => {
    img.onload = () => res();
    img.onerror = rej;
    img.src = userStudioUrl;
  });
  ctx.save();
  ctx.beginPath();
  ctx.roundRect(48, 154, 624, 720, 22);
  ctx.clip();
  ctx.drawImage(img, 48, 154, 624, 720);
  ctx.restore();

  // Rescue Twin info box + QR viral footer
  ctx.fillStyle = "#FFFFFF";
  ctx.strokeStyle = "#E5DCCF";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.roundRect(48, 902, 624, 326, 20);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#C85531";
  ctx.font = '600 18px "JetBrains Mono", monospace';
  ctx.fillText(
    `${(match.visualSimilarity * 100).toFixed(0)}% VISUAL TWIN  ·  ${Math.round(match.pet.calibrated_long_stay_risk * 100)}% WAIT RISK`,
    76,
    946
  );

  ctx.fillStyle = "#1C1917";
  ctx.font = "600 32px Fraunces, Georgia, serif";
  ctx.fillText(match.pet.name, 76, 992);

  ctx.fillStyle = "#57534E";
  ctx.font = '400 19px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(`${match.pet.breed} · ${match.pet.age_label} · ${match.pet.state}`, 76, 1026);
  ctx.fillText(match.pet.milestone.label, 76, 1064);

  ctx.fillStyle = "#1B6655";
  ctx.font = '600 17px "Plus Jakarta Sans", sans-serif';
  ctx.fillText("Scan to create your pet's free portrait", 76, 1136);
  ctx.fillStyle = "#78716C";
  ctx.font = '400 15px "Plus Jakarta Sans", sans-serif';
  ctx.fillText("100% browser AI ($0 server cost) · DuitNow RM 10", 76, 1166);
  ctx.fillText("supports verified Malaysian shelter pools", 76, 1190);

  const shareUrl = `${window.location.origin}/#/?twin=${encodeURIComponent(match.pet.id)}`;
  drawQrCodeOnCanvas(ctx, shareUrl, 504, 1054, 144, "#1C1917", "#FFFFFF");

  const blobUrl = await canvasToBlobUrl(c, "image/png");
  c.width = 0;
  c.height = 0;
  return blobUrl;
}

/**
 * Generates a truthful B-End Printable/Shareable Shelter Adoption & Micro-Fundraising Poster PNG
 * using the rescuer's top-ranked natural photo (zero fake backgrounds) + calibrated care voucher QR.
 */
export async function renderShelterAdoptionFlyer(
  photoUrl: string | null,
  profile: AdoptionProfileInput,
  milestone: CareMilestone,
  waitRiskProb: number,
  goalRm: number
): Promise<string> {
  const W = 900;
  const H = 1125;
  const c = document.createElement("canvas");
  c.width = W;
  c.height = H;
  const ctx = c.getContext("2d")!;

  ctx.fillStyle = "#FAF7F2";
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = "#1B6655";
  ctx.fillRect(0, 0, W, 14);

  ctx.fillStyle = "#C85531";
  ctx.font = '600 19px "Plus Jakarta Sans", sans-serif';
  ctx.fillText("ADOPTION & CARE VOUCHER FLYER · PETFINDER.MY PARTNER TOOL", 52, 68);

  ctx.fillStyle = "#1C1917";
  ctx.font = "600 50px Fraunces, Georgia, serif";
  ctx.fillText(`Meet ${profile.name || "Our Rescue Pet"}`, 52, 130);

  ctx.fillStyle = "#57534E";
  ctx.font = '500 22px "Plus Jakarta Sans", sans-serif';
  const spLabel = profile.species === "cat" ? "Cat" : "Dog";
  const ageLabel = profile.ageMonths < 18 ? `${profile.ageMonths} months` : `${(profile.ageMonths / 12).toFixed(1)} years`;
  const medBadges = [
    profile.vaccinated === 1 ? "Vaccinated" : "Needs Vaccine",
    profile.sterilized === 1 ? "Sterilized" : "Needs Spay/Neuter",
  ].join("  ·  ");
  ctx.fillText(`${spLabel}  ·  ${ageLabel}  ·  ${medBadges}`, 52, 170);

  // Best ranked natural photo (or clean placeholder card if no photo uploaded yet)
  if (photoUrl) {
    const img = new Image();
    await new Promise<void>((res, rej) => {
      img.onload = () => res();
      img.onerror = rej;
      img.src = photoUrl;
    });
    ctx.save();
    ctx.beginPath();
    ctx.roundRect(52, 200, 796, 560, 20);
    ctx.clip();
    const scale = Math.max(796 / img.naturalWidth, 560 / img.naturalHeight);
    const dw = img.naturalWidth * scale;
    const dh = img.naturalHeight * scale;
    ctx.drawImage(img, 52 + (796 - dw) / 2, 200 + (560 - dh) / 2, dw, dh);
    ctx.restore();
  } else {
    ctx.fillStyle = "#EDE6DA";
    ctx.beginPath();
    ctx.roundRect(52, 200, 796, 560, 20);
    ctx.fill();
    ctx.fillStyle = "#57534E";
    ctx.font = '500 24px "Plus Jakarta Sans", sans-serif';
    ctx.textAlign = "center";
    ctx.fillText("Upload listing photos in Rescuer Workbench to place best cover here", W / 2, 480);
    ctx.textAlign = "left";
  }

  // Bottom details + QR code card
  ctx.fillStyle = "#FFFFFF";
  ctx.strokeStyle = "#E5DCCF";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.roundRect(52, 788, 796, 286, 20);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#1B6655";
  ctx.font = '600 20px "JetBrains Mono", monospace';
  ctx.fillText(`CALIBRATED WAIT RISK: ${(waitRiskProb * 100).toFixed(1)}%  ·  GOAL: RM ${goalRm}`, 84, 836);

  ctx.fillStyle = "#1C1917";
  ctx.font = '600 26px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(milestone.label, 84, 880);

  ctx.fillStyle = "#57534E";
  ctx.font = '400 18px "Plus Jakarta Sans", sans-serif';
  const descClean = (profile.description || "").replace(/\s+/g, " ").trim().slice(0, 145);
  ctx.fillText(descClean.slice(0, 62), 84, 922);
  if (descClean.length > 62) {
    ctx.fillText(descClean.slice(62, 124) + (descClean.length > 124 ? "..." : ""), 84, 950);
  }

  ctx.fillStyle = "#C85531";
  ctx.font = '600 18px "Plus Jakarta Sans", sans-serif';
  ctx.fillText("Scan to sponsor an RM 10 care voucher (DuitNow QR)", 84, 1008);
  ctx.fillStyle = "#78716C";
  ctx.font = '400 15px "Plus Jakarta Sans", sans-serif';
  ctx.fillText("Natural unedited photo · Locally generated at $0 AI server cost", 84, 1038);

  const flyerUrl = `${window.location.origin}/#/`;
  drawQrCodeOnCanvas(ctx, flyerUrl, 668, 848, 152, "#1C1917", "#FFFFFF");

  const blobUrl = await canvasToBlobUrl(c, "image/png");
  c.width = 0;
  c.height = 0;
  return blobUrl;
}
