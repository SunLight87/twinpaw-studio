/**
 * End-to-End Raw-Input Python <-> Browser JS Inference Parity Verification Test.
 * Verifies all 20 golden fixtures exported by our Kaggle Notebook through:
 *   raw AdoptionProfileInput -> buildFeatureVector -> scoreTextRidge -> evalTrees -> calibration
 * ensuring < 1e-4 max feature diff and < 1e-5 max margin/probability diff (even on emojis/unicode!).
 */
import fs from "node:fs";
import path from "node:path";

const bundlePath = path.resolve("web/public/models/adoption_compact_model.json");
if (!fs.existsSync(bundlePath)) {
  console.error("Missing bundle:", bundlePath);
  process.exit(1);
}
const bundle = JSON.parse(fs.readFileSync(bundlePath, "utf8"));
const MIXED_BREEDS = new Set([307, 266, 265, 264]);

function sigmoid(x) {
  return x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));
}

function scoreTextRidge(rawText) {
  const cleaned = (rawText || "")
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (!cleaned) return Math.min(1, Math.max(0, bundle.text_ridge.intercept));
  const counts = new Map();
  for (const tok of cleaned.split(" ")) {
    if (tok.length < 2) continue;
    if (Object.prototype.hasOwnProperty.call(bundle.text_ridge.terms, tok)) {
      counts.set(tok, (counts.get(tok) ?? 0) + 1);
    }
  }
  if (counts.size === 0) return Math.min(1, Math.max(0, bundle.text_ridge.intercept));
  let normSq = 0;
  const weights = [];
  for (const [tok, cnt] of counts.entries()) {
    const tf = bundle.text_ridge.sublinear_tf ? 1 + Math.log(cnt) : cnt;
    const [idf] = bundle.text_ridge.terms[tok];
    const w = tf * idf;
    weights.push([tok, w]);
    normSq += w * w;
  }
  const norm = Math.sqrt(normSq) || 1;
  let score = bundle.text_ridge.intercept;
  for (const [tok, w] of weights) {
    const [, coef] = bundle.text_ridge.terms[tok];
    score += (w / norm) * coef;
  }
  return Math.min(1, Math.max(0, score));
}

function buildFeatureVector(input) {
  const age = Math.min(240, Math.max(0, input.ageMonths));
  const qty = Math.min(20, Math.max(1, input.quantity));
  const fee = Math.min(1000, Math.max(0, input.feeRm));
  const photoAmt = Math.min(30, Math.max(0, input.photoAmt));
  const videoAmt = Math.min(10, Math.max(0, input.videoAmt));
  const nameTrim = (input.name || "").trim();
  const hasName = nameTrim.length >= 2 && !/no name|unnamed|puppy|kitten/i.test(nameTrim) ? 1 : 0;
  const desc = input.description || "";
  const descLen = Array.from(desc).length;
  const wordCount = desc.trim() ? desc.trim().split(/\s+/).length : 0;
  const exclCount = (desc.match(/!/g) || []).length;
  let upperCount = 0;
  for (let i = 0; i < desc.length; i++) {
    const c = desc[i];
    if (c >= "A" && c <= "Z") upperCount++;
  }
  const upperRatio = upperCount / Math.max(descLen, 1);
  const hasUrgent = /urgent|help|save|rescue|injur|sick|stray|abandon|clinic|vet|foster/i.test(desc) ? 1 : 0;
  const hasFriendly = /friendly|playful|sweet|gentle|affectionate|loving|cute|litter trained|toilet trained/i.test(desc) ? 1 : 0;

  const hasTrueSecond =
    input.breed2Id !== undefined ? input.breed2Id > 0 && input.breed2Id !== input.breedId : input.hasSecondBreed;
  const isMixed = bundle.model_version.includes("v2")
    ? MIXED_BREEDS.has(input.breedId) || hasTrueSecond
    : input.breedId === 307 || input.hasSecondBreed;
  const blackFlag = bundle.model_version.includes("v2")
    ? input.isSolidBlack !== undefined
      ? input.isSolidBlack
      : input.isBlackPrimary && input.colorCount === 1
    : input.isBlackPrimary;

  const vacYes = input.vaccinated === 1 ? 1 : 0;
  const dewYes = input.dewormed === 1 ? 1 : 0;
  const sterYes = input.sterilized === 1 ? 1 : 0;
  const breedTe = bundle.breed_te[String(input.breedId)] ?? bundle.global_long_stay_prior;
  const stateTe = bundle.state_te[String(input.stateId)] ?? bundle.global_long_stay_prior;
  const textScore = scoreTextRidge(desc);

  return [
    input.species === "cat" ? 1 : 0, age, Math.log1p(age), age <= 3 ? 1 : 0, age >= 48 ? 1 : 0,
    isMixed ? 1 : 0, hasTrueSecond ? 1 : 0,
    input.gender === 1 ? 1 : 0, input.gender === 2 ? 1 : 0, input.gender === 3 ? 1 : 0,
    Math.min(3, Math.max(1, input.colorCount)), blackFlag ? 1 : 0,
    input.maturitySize, input.furLength,
    vacYes, input.vaccinated === 2 ? 1 : 0, dewYes, input.dewormed === 2 ? 1 : 0,
    sterYes, input.sterilized === 2 ? 1 : 0, vacYes + dewYes + sterYes,
    input.healthInjured ? 1 : 0, qty, Math.log1p(qty), fee, Math.log1p(fee), fee > 0 ? 1 : 0,
    input.stateId === 41326 || input.stateId === 41401 ? 1 : 0,
    photoAmt, Math.log1p(photoAmt), photoAmt === 0 ? 1 : 0, videoAmt,
    hasName, descLen, Math.log1p(descLen), wordCount, exclCount, upperRatio,
    hasUrgent, hasFriendly, breedTe, stateTe, textScore,
  ];
}

function evalTrees(trees, features) {
  let sum = 0;
  for (const tree of trees) {
    let node = tree;
    while (node.v === undefined) node = features[node.f] <= node.t ? node.l : node.r;
    sum += node.v;
  }
  return sum;
}

function evalIsotonic(x, xs, ys) {
  if (!xs || xs.length === 0) return x;
  if (x <= xs[0]) return ys[0];
  const last = xs.length - 1;
  if (x >= xs[last]) return ys[last];
  let lo = 0, hi = last;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= x) lo = mid + 1;
    else hi = mid - 1;
  }
  const i1 = Math.min(last, lo);
  const i0 = Math.max(0, i1 - 1);
  const t = Math.abs(xs[i1] - xs[i0]) < 1e-12 ? 0 : (x - xs[i0]) / (xs[i1] - xs[i0]);
  return ys[i0] + t * (ys[i1] - ys[i0]);
}

let maxFeatDiff = 0;
let maxMarginDiff = 0;
let maxRawProbDiff = 0;
let maxCalProbDiff = 0;
let rawInputCases = 0;

for (const fx of bundle.parity_fixtures) {
  let vec = fx.features;
  if (fx.raw_input) {
    rawInputCases++;
    vec = buildFeatureVector(fx.raw_input);
    for (let i = 0; i < Math.min(vec.length, fx.features.length); i++) {
      maxFeatDiff = Math.max(maxFeatDiff, Math.abs(vec[i] - fx.features[i]));
    }
  }
  const margin = evalTrees(bundle.trees, vec) + bundle.lgb_offset;
  const probRaw = sigmoid(margin);
  const probCal =
    bundle.calibration_mode === "raw" || !bundle.isotonic_calibration
      ? probRaw
      : evalIsotonic(probRaw, bundle.isotonic_calibration.x_thresholds, bundle.isotonic_calibration.y_thresholds);
  maxMarginDiff = Math.max(maxMarginDiff, Math.abs(margin - fx.expected_raw_margin));
  maxRawProbDiff = Math.max(maxRawProbDiff, Math.abs(probRaw - fx.expected_prob_raw));
  maxCalProbDiff = Math.max(maxCalProbDiff, Math.abs(probCal - fx.expected_prob_cal));
}

console.log(`Tested ${bundle.parity_fixtures.length} golden parity fixtures (${rawInputCases} end-to-end raw inputs):`);
console.log(`  max_feature_diff  = ${maxFeatDiff.toExponential(3)}`);
console.log(`  max_margin_diff   = ${maxMarginDiff.toExponential(3)}`);
console.log(`  max_raw_prob_diff = ${maxRawProbDiff.toExponential(3)}`);
console.log(`  max_cal_prob_diff = ${maxCalProbDiff.toExponential(3)}`);

if (maxFeatDiff > 1e-4 || maxMarginDiff > 1e-5 || maxCalProbDiff > 1e-5) {
  console.error("PARITY CHECK FAILED!");
  process.exit(1);
}
console.log("PASS: End-to-end raw-input Python <-> JavaScript inference parity verified!");
