/**
 * Pure-TS, zero-dependency ISO/IEC 18004 QR Code encoder (Byte mode, ECC Level L, Versions 1..6, up to 134 UTF-8 bytes).
 * MIT Licensed — enables RM 0 CAC scannable Viral Story Cards and B-End Shelter Adoption Flyers 100% locally in-browser.
 */

const GF_EXP = new Uint8Array(512);
const GF_LOG = new Uint8Array(256);
(() => {
  let x = 1;
  for (let i = 0; i < 255; i++) {
    GF_EXP[i] = x;
    GF_LOG[x] = i;
    x <<= 1;
    if (x & 0x100) x ^= 0x11d;
  }
  for (let i = 255; i < 512; i++) GF_EXP[i] = GF_EXP[i - 255];
})();

function gfMul(a: number, b: number): number {
  return a === 0 || b === 0 ? 0 : GF_EXP[GF_LOG[a] + GF_LOG[b]];
}

function rsGenerator(degree: number): Uint8Array {
  let poly = new Uint8Array([1]);
  for (let i = 0; i < degree; i++) {
    const next = new Uint8Array(poly.length + 1);
    const root = GF_EXP[i];
    for (let j = 0; j < poly.length; j++) {
      next[j] ^= poly[j];
      next[j + 1] ^= gfMul(poly[j], root);
    }
    poly = next;
  }
  return poly;
}

function rsRemainder(data: Uint8Array, ecCount: number): Uint8Array {
  const gen = rsGenerator(ecCount);
  const rem = new Uint8Array(ecCount);
  for (let i = 0; i < data.length; i++) {
    const factor = data[i] ^ rem[0];
    for (let j = 0; j < ecCount - 1; j++) rem[j] = rem[j + 1];
    rem[ecCount - 1] = 0;
    if (factor !== 0) {
      for (let j = 0; j < ecCount; j++) rem[j] ^= gfMul(gen[j + 1], factor);
    }
  }
  return rem;
}

// Versions 1..6 ECC-L specifications (single-block RS for V1..V5, 2 blocks for V6)
interface QrVersionSpec {
  ver: number;
  size: number;
  dataBytes: number;
  ecPerBlock: number;
  blocks: number;
  align: number[];
}

const QR_SPECS: QrVersionSpec[] = [
  { ver: 1, size: 21, dataBytes: 19, ecPerBlock: 7, blocks: 1, align: [] },
  { ver: 2, size: 25, dataBytes: 34, ecPerBlock: 10, blocks: 1, align: [6, 18] },
  { ver: 3, size: 29, dataBytes: 55, ecPerBlock: 15, blocks: 1, align: [6, 22] },
  { ver: 4, size: 33, dataBytes: 80, ecPerBlock: 20, blocks: 1, align: [6, 26] },
  { ver: 5, size: 37, dataBytes: 108, ecPerBlock: 26, blocks: 1, align: [6, 30] },
  { ver: 6, size: 41, dataBytes: 136, ecPerBlock: 18, blocks: 2, align: [6, 34] },
];

// Precomputed 15-bit BCH format info for ECC-L (01) and masks 0..7 (XORed with 0x5412)
const FORMAT_BITS_L = [0x77c4, 0x72f3, 0x7daa, 0x789d, 0x662f, 0x6318, 0x6c41, 0x6976];

export function encodeQrMatrix(text: string): { size: number; modules: Uint8Array } {
  const bytes = new TextEncoder().encode(text.slice(0, 132));
  const spec = QR_SPECS.find((s) => bytes.length + 2 <= s.dataBytes) ?? QR_SPECS[QR_SPECS.length - 1];
  const payload = bytes.slice(0, spec.dataBytes - 2);

  // Build Byte-mode bit stream: 0100 (4b) + len (8b) + data + terminator + pad bytes
  const bits: number[] = [];
  const pushBits = (val: number, len: number) => {
    for (let i = len - 1; i >= 0; i--) bits.push((val >> i) & 1);
  };
  pushBits(0b0100, 4);
  pushBits(payload.length, 8);
  for (let i = 0; i < payload.length; i++) pushBits(payload[i], 8);
  const capBits = spec.dataBytes * 8;
  for (let i = 0; i < 4 && bits.length < capBits; i++) bits.push(0);
  while (bits.length % 8 !== 0) bits.push(0);
  const padBytes = [0xec, 0x11];
  let pi = 0;
  while (bits.length < capBits) {
    pushBits(padBytes[pi & 1], 8);
    pi++;
  }

  const dataCW = new Uint8Array(spec.dataBytes);
  for (let i = 0; i < spec.dataBytes; i++) {
    let b = 0;
    for (let k = 0; k < 8; k++) b = (b << 1) | bits[i * 8 + k];
    dataCW[i] = b;
  }

  // Split into RS blocks & interleave
  const blockDataLen = Math.floor(spec.dataBytes / spec.blocks);
  const dBlocks: Uint8Array[] = [];
  const eBlocks: Uint8Array[] = [];
  for (let b = 0; b < spec.blocks; b++) {
    const slice = dataCW.slice(b * blockDataLen, (b + 1) * blockDataLen);
    dBlocks.push(slice);
    eBlocks.push(rsRemainder(slice, spec.ecPerBlock));
  }
  const stream: number[] = [];
  for (let i = 0; i < blockDataLen; i++) {
    for (let b = 0; b < spec.blocks; b++) stream.push(dBlocks[b][i]);
  }
  for (let i = 0; i < spec.ecPerBlock; i++) {
    for (let b = 0; b < spec.blocks; b++) stream.push(eBlocks[b][i]);
  }

  const N = spec.size;
  const mod = new Uint8Array(N * N);
  const isFunc = new Uint8Array(N * N);
  const setFunc = (r: number, c: number, dark: boolean) => {
    if (r < 0 || c < 0 || r >= N || c >= N) return;
    mod[r * N + c] = dark ? 1 : 0;
    isFunc[r * N + c] = 1;
  };

  // Finder patterns + separators
  const drawFinder = (r0: number, c0: number) => {
    for (let dr = -1; dr <= 7; dr++) {
      for (let dc = -1; dc <= 7; dc++) {
        const r = r0 + dr;
        const c = c0 + dc;
        if (r < 0 || c < 0 || r >= N || c >= N) continue;
        const inOuter = dr >= 0 && dr <= 6 && dc >= 0 && dc <= 6;
        const dark =
          inOuter &&
          (dr === 0 || dr === 6 || dc === 0 || dc === 6 || (dr >= 2 && dr <= 4 && dc >= 2 && dc <= 4));
        setFunc(r, c, dark);
      }
    }
  };
  drawFinder(0, 0);
  drawFinder(0, N - 7);
  drawFinder(N - 7, 0);

  // Timing patterns
  for (let i = 8; i < N - 8; i++) {
    setFunc(6, i, (i & 1) === 0);
    setFunc(i, 6, (i & 1) === 0);
  }

  // Alignment patterns (V2..V6)
  for (const ar of spec.align) {
    for (const ac of spec.align) {
      if (isFunc[ar * N + ac]) continue;
      for (let dr = -2; dr <= 2; dr++) {
        for (let dc = -2; dc <= 2; dc++) {
          const dark = Math.max(Math.abs(dr), Math.abs(dc)) !== 1;
          setFunc(ar + dr, ac + dc, dark);
        }
      }
    }
  }

  // Reserve format info cells + dark module
  for (let i = 0; i <= 8; i++) {
    if (!isFunc[8 * N + i]) setFunc(8, i, false);
    if (!isFunc[i * N + 8]) setFunc(i, 8, false);
  }
  for (let i = N - 8; i < N; i++) {
    setFunc(8, i, false);
    setFunc(i, 8, false);
  }
  setFunc(N - 8, 8, true);

  // Zigzag data placement
  let bitIdx = 0;
  const totalBits = stream.length * 8;
  for (let right = N - 1; right >= 1; right -= 2) {
    if (right === 6) right = 5;
    const upward = (((right + 1) >> 1) & 1) === 0;
    for (let step = 0; step < N; step++) {
      const r = upward ? N - 1 - step : step;
      for (let dx = 0; dx < 2; dx++) {
        const c = right - dx;
        if (isFunc[r * N + c]) continue;
        let bit = 0;
        if (bitIdx < totalBits) {
          bit = (stream[bitIdx >> 3] >> (7 - (bitIdx & 7))) & 1;
          bitIdx++;
        }
        mod[r * N + c] = bit;
      }
    }
  }

  // Pick lowest-penalty mask (0..7)
  const maskFns: ((r: number, c: number) => boolean)[] = [
    (r, c) => (r + c) % 2 === 0,
    (r) => r % 2 === 0,
    (_, c) => c % 3 === 0,
    (r, c) => (r + c) % 3 === 0,
    (r, c) => (Math.floor(r / 2) + Math.floor(c / 3)) % 2 === 0,
    (r, c) => ((r * c) % 2) + ((r * c) % 3) === 0,
    (r, c) => (((r * c) % 2) + ((r * c) % 3)) % 2 === 0,
    (r, c) => (((r + c) % 2) + ((r * c) % 3)) % 2 === 0,
  ];

  let bestMask = 0;
  let bestScore = Infinity;
  let bestModules = new Uint8Array(N * N);

  for (let m = 0; m < 8; m++) {
    const cand = new Uint8Array(mod);
    const fn = maskFns[m];
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        if (!isFunc[r * N + c] && fn(r, c)) cand[r * N + c] ^= 1;
      }
    }
    // Apply format bits
    const fb = FORMAT_BITS_L[m];
    const fmtBit = (i: number) => (fb >> i) & 1;
    for (let i = 0; i <= 5; i++) cand[8 * N + i] = fmtBit(14 - i);
    cand[8 * N + 7] = fmtBit(8);
    cand[8 * N + 8] = fmtBit(7);
    cand[7 * N + 8] = fmtBit(6);
    for (let i = 0; i <= 5; i++) cand[(5 - i) * N + 8] = fmtBit(5 - i);
    for (let i = 0; i < 8; i++) cand[8 * N + (N - 1 - i)] = fmtBit(i);
    for (let i = 0; i < 7; i++) cand[(N - 7 + i) * N + 8] = fmtBit(14 - i);

    // Quick penalty evaluation (runs + 2x2 blocks + balance)
    let score = 0;
    let darkCnt = 0;
    for (let r = 0; r < N; r++) {
      let run = 1;
      for (let c = 0; c < N; c++) {
        const v = cand[r * N + c];
        darkCnt += v;
        if (c > 0 && v === cand[r * N + c - 1]) {
          run++;
          if (run === 5) score += 3;
          else if (run > 5) score += 1;
        } else {
          run = 1;
        }
        if (r > 0 && c > 0 && v === cand[(r - 1) * N + c] && v === cand[r * N + c - 1] && v === cand[(r - 1) * N + c - 1]) {
          score += 3;
        }
      }
    }
    const pct = (darkCnt * 100) / (N * N);
    score += Math.floor(Math.abs(pct - 50) / 5) * 10;
    if (score < bestScore) {
      bestScore = score;
      bestMask = m;
      bestModules = cand;
    }
  }
  void bestMask;
  return { size: N, modules: bestModules };
}

export function drawQrCodeOnCanvas(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  boxPx: number,
  fgColor = "#1C1917",
  bgColor = "#FFFFFF"
): void {
  const { size, modules } = encodeQrMatrix(text);
  const quiet = 2;
  const totalMods = size + quiet * 2;
  const cell = boxPx / totalMods;

  ctx.save();
  ctx.fillStyle = bgColor;
  ctx.fillRect(x, y, boxPx, boxPx);
  ctx.fillStyle = fgColor;
  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      if (modules[r * size + c]) {
        const px = Math.floor(x + (c + quiet) * cell);
        const py = Math.floor(y + (r + quiet) * cell);
        const pw = Math.ceil(x + (c + quiet + 1) * cell) - px;
        const ph = Math.ceil(y + (r + quiet + 1) * cell) - py;
        ctx.fillRect(px, py, pw, ph);
      }
    }
  }
  ctx.restore();
}
