/**
 * End-to-End Raw-Input Python <-> Browser JS Inference Parity Verification Test (V2 & V3 Unified Multimodal).
 * Verifies all 20 golden fixtures exported by our Kaggle Notebook through:
 *   raw AdoptionProfileInput (+ optional 128-d vision embedding) -> buildFeatureVector ->
 *   scoreTextRidgePair (1,2-gram binary + ordinal) -> evalTrees -> temperature/raw calibration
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

function scoreTextRidgePair(rawText) {
  const defaultBin = Math.min(1, Math.max(0, bundle.text_ridge.intercept));
  const defaultOrd = Math.min(1, Math.max(0, bundle.text_ridge.ord_intercept ?? 0.5));
  const cleaned = (rawText || "")
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (!cleaned) return { binScore: defaultBin, ordScore: defaultOrd };

  const tokens = cleaned.split(" ").filter((t) => t.length >= 2);
  const terms = bundle.text_ridge.terms;
  const ngramMax = bundle.text_ridge.ngram_max ?? 1;
  const counts = new Map();
  for (let i = 0; i < tokens.length; i++) {
    const uni = tokens[i];
    if (Object.prototype.hasOwnProperty.call(terms, uni)) {
      counts.set(uni, (counts.get(uni) ?? 0) + 1);
    }
    if (ngramMax >= 2 && i + 1 < tokens.length) {
      const bi = `${uni} ${tokens[i + 1]}`;
      if (Object.prototype.hasOwnProperty.call(terms, bi)) {
        counts.set(bi, (counts.get(bi) ?? 0) + 1);
      }
    }
  }
  if (counts.size === 0) return { binScore: defaultBin, ordScore: defaultOrd };

  let normSq = 0;
  const weights = [];
  for (const [tok, cnt] of counts.entries()) {
    const tf = bundle.text_ridge.sublinear_tf ? 1 + Math.log(cnt) : cnt;
    const idf = terms[tok][0];
    const w = tf * idf;
    weights.push([tok, w]);
    normSq += w * w;
  }
  const norm = Math.sqrt(normSq) || 1;
  let binScore = bundle.text_ridge.intercept;
  let ordScore = bundle.text_ridge.ord_intercept ?? 0.5;
  for (const [tok, w] of weights) {
    const entry = terms[tok];
    const nw = w / norm;
    binScore += nw * entry[1];
    if (entry.length >= 3) ordScore += nw * entry[2];
  }
  return {
    binScore: Math.min(1, Math.max(0, binScore)),
    ordScore: Math.min(1, Math.max(0, ordScore)),
  };
}

function buildFeatureVector(input) {
  const isV3 = bundle.model_version.includes("v3");
  const isV2Plus = isV3 || bundle.model_version.includes("v2");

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
  const isMixed = isV2Plus
    ? MIXED_BREEDS.has(input.breedId) || hasTrueSecond
    : input.breedId === 307 || input.hasSecondBreed;
  const blackFlag = isV2Plus
    ? input.isSolidBlack !== undefined
      ? input.isSolidBlack
      : input.isBlackPrimary && input.colorCount === 1
    : input.isBlackPrimary;

  const isCat = input.species === "cat" ? 1 : 0;
  const logAge = Math.log1p(age);
  const logPhoto = Math.log1p(photoAmt);
  const vacYes = input.vaccinated === 1 ? 1 : 0;
  const dewYes = input.dewormed === 1 ? 1 : 0;
  const sterYes = input.sterilized === 1 ? 1 : 0;
  const breedTe = bundle.breed_te[String(input.breedId)] ?? bundle.global_long_stay_prior;
  const stateTe = bundle.state_te[String(input.stateId)] ?? bundle.global_long_stay_prior;
  const { binScore, ordScore } = scoreTextRidgePair(desc);

  const base = [
    isCat, age, logAge, age <= 3 ? 1 : 0, age >= 48 ? 1 : 0,
    isMixed ? 1 : 0, hasTrueSecond ? 1 : 0,
    input.gender === 1 ? 1 : 0, input.gender === 2 ? 1 : 0, input.gender === 3 ? 1 : 0,
    Math.min(3, Math.max(1, input.colorCount)), blackFlag ? 1 : 0,
    input.maturitySize, input.furLength,
    vacYes, input.vaccinated === 2 ? 1 : 0, dewYes, input.dewormed === 2 ? 1 : 0,
    sterYes, input.sterilized === 2 ? 1 : 0, vacYes + dewYes + sterYes,
    input.healthInjured ? 1 : 0, qty, Math.log1p(qty), fee, Math.log1p(fee), fee > 0 ? 1 : 0,
    input.stateId === 41326 || input.stateId === 41401 ? 1 : 0,
    photoAmt, logPhoto, photoAmt === 0 ? 1 : 0, videoAmt,
    hasName, descLen, Math.log1p(descLen), wordCount, exclCount, upperRatio,
    hasUrgent, hasFriendly,
  ];

  if (!isV3) {
    base.push(breedTe, stateTe, binScore);
    return base;
  }

  const isUnsterAdult = input.sterilized === 2 && age >= 6 ? 1 : 0;
  const isBatchLitter = qty >= 2 ? 1 : 0;
  const ageXCat = logAge * isCat;
  const photoXAge = logPhoto * logAge;
  const feePerPet = Math.min(1000, Math.max(0, fee / Math.max(qty, 1)));
  const hasContact = /whatsapp|wa\.me|call|sms|contact|01[0-9]|email|@/i.test(desc) ? 1 : 0;
  const hasMalay = /kucing|anjing|tolong|bantu|percuma|makan|rumah|comel|manja|anak/i.test(desc) ? 1 : 0;
  const ordPrior = bundle.global_ord_wait_prior ?? 0.5;
  const breedOrdTe = bundle.breed_ord_te?.[String(input.breedId)] ?? ordPrior;
  const stateOrdTe = bundle.state_ord_te?.[String(input.stateId)] ?? ordPrior;

  base.push(
    isUnsterAdult, isBatchLitter, ageXCat, photoXAge, feePerPet, hasContact, hasMalay,
    breedTe, stateTe, breedOrdTe, stateOrdTe, binScore, ordScore
  );

  const svdSpec = bundle.vision_svd;
  const nComp = svdSpec?.n_components ?? 12;
  if (input.vision && input.vision.embedding && svdSpec && svdSpec.components.length === nComp) {
    base.push(1, input.vision.pawpularity);
    for (let k = 0; k < nComp; k++) {
      const comp = svdSpec.components[k];
      let dot = 0;
      for (let j = 0; j < comp.length; j++) dot += comp[j] * input.vision.embedding[j];
      base.push(dot);
    }
  } else {
    base.push(0, svdSpec?.default_pawpularity ?? 38.0);
    for (let k = 0; k < nComp; k++) base.push(0);
  }
  return base;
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
let multimodalCases = 0;

for (const fx of bundle.parity_fixtures) {
  let vec = fx.features;
  if (fx.raw_input) {
    rawInputCases++;
    if (fx.raw_input.vision) multimodalCases++;
    vec = buildFeatureVector(fx.raw_input);
    for (let i = 0; i < Math.min(vec.length, fx.features.length); i++) {
      maxFeatDiff = Math.max(maxFeatDiff, Math.abs(vec[i] - fx.features[i]));
    }
  }
  const margin = evalTrees(bundle.trees, vec) + bundle.lgb_offset;
  const probRaw = sigmoid(margin);
  let probCal = probRaw;
  if (bundle.calibration_mode === "temperature" && bundle.temperature) {
    probCal = sigmoid(margin / bundle.temperature);
  } else if (bundle.calibration_mode !== "raw" && bundle.isotonic_calibration) {
    probCal = evalIsotonic(probRaw, bundle.isotonic_calibration.x_thresholds, bundle.isotonic_calibration.y_thresholds);
  }
  maxMarginDiff = Math.max(maxMarginDiff, Math.abs(margin - fx.expected_raw_margin));
  maxRawProbDiff = Math.max(maxRawProbDiff, Math.abs(probRaw - fx.expected_prob_raw));
  maxCalProbDiff = Math.max(maxCalProbDiff, Math.abs(probCal - fx.expected_prob_cal));
}

console.log(`Tested ${bundle.parity_fixtures.length} golden parity fixtures (${rawInputCases} raw inputs, ${multimodalCases} multimodal):`);
console.log(`  max_feature_diff  = ${maxFeatDiff.toExponential(3)}`);
console.log(`  max_margin_diff   = ${maxMarginDiff.toExponential(3)}`);
console.log(`  max_raw_prob_diff = ${maxRawProbDiff.toExponential(3)}`);
console.log(`  max_cal_prob_diff = ${maxCalProbDiff.toExponential(3)}`);

if (maxFeatDiff > 1e-4 || maxMarginDiff > 1e-5 || maxCalProbDiff > 1e-5) {
  console.error("PARITY CHECK FAILED!");
  process.exit(1);
}
console.log("PASS: End-to-end raw-input Python <-> JavaScript inference parity verified!");
