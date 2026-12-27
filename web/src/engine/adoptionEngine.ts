import type { AdoptionPrediction, AdoptionProfileInput, CareMilestone } from "./types";

interface TreeNode {
  v?: number;
  f?: number;
  t?: number;
  l?: TreeNode;
  r?: TreeNode;
}

export interface RawParityFixture {
  case_id: number;
  raw_input?: AdoptionProfileInput;
  features: number[];
  expected_raw_margin: number;
  expected_prob_raw: number;
  expected_prob_cal: number;
}

export interface AdoptionCompactBundle {
  model_version: string;
  license: string;
  feature_names: string[];
  global_long_stay_prior: number;
  breed_te: Record<string, number>;
  state_te: Record<string, number>;
  text_ridge: {
    intercept: number;
    sublinear_tf: boolean;
    terms: Record<string, [number, number]>;
  };
  lgb_offset: number;
  trees: TreeNode[];
  calibration_mode?: "raw" | "platt" | "isotonic";
  platt_calibration?: { coef: number; intercept: number } | null;
  isotonic_calibration?: {
    x_thresholds: number[];
    y_thresholds: number[];
  } | null;
  top_features: { feature: string; gain_share: number }[];
  parity_fixtures: RawParityFixture[];
}

let cachedBundle: AdoptionCompactBundle | null = null;
let bundlePromise: Promise<AdoptionCompactBundle> | null = null;

export async function loadAdoptionBundle(baseUrl = "/models"): Promise<AdoptionCompactBundle> {
  if (cachedBundle) return cachedBundle;
  if (!bundlePromise) {
    bundlePromise = fetch(`${baseUrl}/adoption_compact_model.json`)
      .then(async (resp) => {
        if (!resp.ok) throw new Error(`Failed to load adoption_compact_model.json (HTTP ${resp.status})`);
        const ctype = resp.headers.get("content-type") || "";
        if (!ctype.includes("application/json")) {
          throw new Error("adoption_compact_model.json is missing (received non-JSON response).");
        }
        cachedBundle = (await resp.json()) as AdoptionCompactBundle;
        return cachedBundle;
      })
      .catch((err) => {
        bundlePromise = null;
        throw err;
      });
  }
  return bundlePromise;
}

export function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

export function evalTrees(trees: TreeNode[], features: number[]): number {
  let sum = 0;
  for (let i = 0; i < trees.length; i++) {
    let node = trees[i];
    while (node.v === undefined) {
      const fVal = features[node.f!];
      node = fVal <= node.t! ? node.l! : node.r!;
    }
    sum += node.v;
  }
  return sum;
}

export function evalIsotonic(x: number, xs: number[], ys: number[]): number {
  if (xs.length === 0) return x;
  if (x <= xs[0]) return ys[0];
  const last = xs.length - 1;
  if (x >= xs[last]) return ys[last];
  let lo = 0;
  let hi = last;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= x) lo = mid + 1;
    else hi = mid - 1;
  }
  const i1 = Math.min(last, lo);
  const i0 = Math.max(0, i1 - 1);
  const x0 = xs[i0];
  const x1 = xs[i1];
  if (Math.abs(x1 - x0) < 1e-12) return ys[i0];
  const t = (x - x0) / (x1 - x0);
  return ys[i0] + t * (ys[i1] - ys[i0]);
}

export function scoreTextRidge(rawText: string, bundle: AdoptionCompactBundle): number {
  const cleaned = rawText
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (!cleaned) return Math.min(1, Math.max(0, bundle.text_ridge.intercept));

  const tokens = cleaned.split(" ");
  const counts = new Map<string, number>();
  for (const tok of tokens) {
    if (tok.length < 2) continue;
    if (Object.prototype.hasOwnProperty.call(bundle.text_ridge.terms, tok)) {
      counts.set(tok, (counts.get(tok) ?? 0) + 1);
    }
  }
  if (counts.size === 0) {
    return Math.min(1, Math.max(0, bundle.text_ridge.intercept));
  }

  let normSq = 0;
  const weights: [string, number][] = [];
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

const MIXED_OR_DOMESTIC_BREED_IDS = new Set([307, 266, 265, 264]);

export function buildFeatureVector(
  input: AdoptionProfileInput,
  bundle: AdoptionCompactBundle
): number[] {
  const age = Math.min(240, Math.max(0, Number.isFinite(input.ageMonths) ? input.ageMonths : 12));
  const qty = Math.min(20, Math.max(1, Number.isFinite(input.quantity) ? input.quantity : 1));
  const fee = Math.min(1000, Math.max(0, Number.isFinite(input.feeRm) ? input.feeRm : 0));
  const photoAmt = Math.min(30, Math.max(0, Number.isFinite(input.photoAmt) ? input.photoAmt : 0));
  const videoAmt = Math.min(10, Math.max(0, Number.isFinite(input.videoAmt) ? input.videoAmt : 0));

  const nameTrim = (input.name || "").trim();
  const hasName =
    nameTrim.length >= 2 && !/no name|unnamed|puppy|kitten/i.test(nameTrim) ? 1 : 0;

  const desc = input.description || "";
  // Codepoint length matches Python len(str) exactly even on astral emojis
  const descLen = Array.from(desc).length;
  const wordCount = desc.trim() ? desc.trim().split(/\s+/).length : 0;
  const exclCount = (desc.match(/!/g) || []).length;
  let upperCount = 0;
  for (let i = 0; i < desc.length; i++) {
    const c = desc[i];
    if (c >= "A" && c <= "Z") upperCount++;
  }
  const upperRatio = upperCount / Math.max(descLen, 1);
  const hasUrgent =
    /urgent|help|save|rescue|injur|sick|stray|abandon|clinic|vet|foster/i.test(desc) ? 1 : 0;
  const hasFriendly =
    /friendly|playful|sweet|gentle|affectionate|loving|cute|litter trained|toilet trained/i.test(desc)
      ? 1
      : 0;

  const hasTrueSecondBreed =
    input.breed2Id !== undefined
      ? input.breed2Id > 0 && input.breed2Id !== input.breedId
      : input.hasSecondBreed;
  const isMixed =
    bundle.model_version.includes("v2")
      ? MIXED_OR_DOMESTIC_BREED_IDS.has(input.breedId) || hasTrueSecondBreed
      : input.breedId === 307 || input.hasSecondBreed;

  const blackFlag =
    bundle.model_version.includes("v2")
      ? input.isSolidBlack !== undefined
        ? input.isSolidBlack
        : input.isBlackPrimary && input.colorCount === 1
      : input.isBlackPrimary;

  const vacYes = input.vaccinated === 1 ? 1 : 0;
  const dewYes = input.dewormed === 1 ? 1 : 0;
  const sterYes = input.sterilized === 1 ? 1 : 0;
  const breedTe = bundle.breed_te[String(input.breedId)] ?? bundle.global_long_stay_prior;
  const stateTe = bundle.state_te[String(input.stateId)] ?? bundle.global_long_stay_prior;
  const textScore = scoreTextRidge(desc, bundle);

  return [
    input.species === "cat" ? 1 : 0,
    age,
    Math.log1p(age),
    age <= 3 ? 1 : 0,
    age >= 48 ? 1 : 0,
    isMixed ? 1 : 0,
    hasTrueSecondBreed ? 1 : 0,
    input.gender === 1 ? 1 : 0,
    input.gender === 2 ? 1 : 0,
    input.gender === 3 ? 1 : 0,
    Math.min(3, Math.max(1, input.colorCount)),
    blackFlag ? 1 : 0,
    input.maturitySize,
    input.furLength,
    vacYes,
    input.vaccinated === 2 ? 1 : 0,
    dewYes,
    input.dewormed === 2 ? 1 : 0,
    sterYes,
    input.sterilized === 2 ? 1 : 0,
    vacYes + dewYes + sterYes,
    input.healthInjured ? 1 : 0,
    qty,
    Math.log1p(qty),
    fee,
    Math.log1p(fee),
    fee > 0 ? 1 : 0,
    input.stateId === 41326 || input.stateId === 41401 ? 1 : 0,
    photoAmt,
    Math.log1p(photoAmt),
    photoAmt === 0 ? 1 : 0,
    videoAmt,
    hasName,
    descLen,
    Math.log1p(descLen),
    wordCount,
    exclCount,
    upperRatio,
    hasUrgent,
    hasFriendly,
    breedTe,
    stateTe,
    textScore,
  ];
}

export function predictFromFeatureVector(
  features: number[],
  bundle: AdoptionCompactBundle
): { rawMargin: number; probRaw: number; probCalibrated: number } {
  const rawMargin = evalTrees(bundle.trees, features) + bundle.lgb_offset;
  const probRaw = sigmoid(rawMargin);

  let probCalibrated = probRaw;
  if (bundle.calibration_mode === "platt" && bundle.platt_calibration) {
    const pClip = Math.min(1 - 1e-6, Math.max(1e-6, probRaw));
    const logit = Math.log(pClip / (1 - pClip));
    probCalibrated = sigmoid(bundle.platt_calibration.coef * logit + bundle.platt_calibration.intercept);
  } else if (
    bundle.calibration_mode !== "raw" &&
    bundle.isotonic_calibration &&
    bundle.isotonic_calibration.x_thresholds.length > 0
  ) {
    probCalibrated = evalIsotonic(
      probRaw,
      bundle.isotonic_calibration.x_thresholds,
      bundle.isotonic_calibration.y_thresholds
    );
  }
  return { rawMargin, probRaw, probCalibrated };
}

function recommendMilestone(input: AdoptionProfileInput, risk: number): CareMilestone {
  if (input.healthInjured) {
    return {
      label: "Vet Recovery & Meds Pack",
      unit_rm: 10,
      goal_rm: 120,
      impact_line: "RM 10 funds 1 day of clinic medication and recovery nutrition",
    };
  }
  if (input.sterilized !== 1) {
    return {
      label: "Spay / Neuter Micro-Fund",
      unit_rm: 10,
      goal_rm: 100,
      impact_line: "RM 10 covers 10% of spay/neuter surgery via partner vet voucher",
    };
  }
  if (input.vaccinated !== 1) {
    return {
      label: "Core Vaccine Shield Pack",
      unit_rm: 10,
      goal_rm: 50,
      impact_line: "RM 10 funds 20% of core vaccination protection",
    };
  }
  if (input.dewormed !== 1) {
    return {
      label: "Deworming & 3-Day Kibble",
      unit_rm: 10,
      goal_rm: 30,
      impact_line: "RM 10 covers deworming plus 3 days of balanced kibble",
    };
  }
  if (risk >= 0.35) {
    return {
      label: "Long-Stay Weekly Food Bowl",
      unit_rm: 10,
      goal_rm: 60,
      impact_line: "RM 10 fills 3 days of shelter meals while waiting for adoption",
    };
  }
  return {
    label: "Shelter Care Essentials",
    unit_rm: 10,
    goal_rm: 40,
    impact_line: "RM 10 covers 3 days of food and shelter bedding",
  };
}

export function predictAdoptionRisk(
  input: AdoptionProfileInput,
  bundle: AdoptionCompactBundle,
  campaignGoalRm?: number,
  maxDupSimilarity = 0.15
): AdoptionPrediction {
  const vec = buildFeatureVector(input, bundle);
  const { rawMargin, probRaw, probCalibrated } = predictFromFeatureVector(vec, bundle);

  const riskTier =
    probCalibrated >= 0.35
      ? "High Wait Risk"
      : probCalibrated >= 0.22
        ? "Moderate Wait Risk"
        : "Faster Adoption Outlook";

  // Observational listing completeness sensitivity only.
  // Deliberately excludes confounded medical fields (sterilized/vaccinated correlate with longer
  // prior shelter stay in historical PetFinder logs and belong in CareMilestone, not causal What-Ifs).
  const sensitivitySpecs: { label: string; mod: Partial<AdoptionProfileInput> }[] = [];
  if (input.photoAmt < 5) {
    sensitivitySpecs.push({ label: "Upload 5 clear photos", mod: { photoAmt: 5 } });
  }
  if (Array.from(input.description || "").length < 160) {
    sensitivitySpecs.push({
      label: "Expand warm personality bio (220+ chars)",
      mod: {
        description: `${input.description} Friendly, affectionate, gentle with people, litter or house trained, and ready for a loving permanent home.`,
      },
    });
  }
  if (input.feeRm > 0) {
    sensitivitySpecs.push({ label: "Set adoption fee to RM 0", mod: { feeRm: 0 } });
  }
  if (!input.name || input.name.trim().length < 2) {
    sensitivitySpecs.push({ label: "Give the pet a clear name", mod: { name: "Mochi" } });
  }

  const whatIfDeltas = sensitivitySpecs.slice(0, 4).map((w) => {
    const modVec = buildFeatureVector({ ...input, ...w.mod }, bundle);
    const modPred = predictFromFeatureVector(modVec, bundle);
    return {
      label: w.label,
      newProb: modPred.probCalibrated,
      deltaProb: modPred.probCalibrated - probCalibrated,
    };
  });

  // Transparent rule-based campaign triage (aligned 1:1 with production audit policy)
  const milestone = recommendMilestone(input, probCalibrated);
  const askRm = campaignGoalRm ?? milestone.goal_rm;
  let anomalyScore = 0.08;
  const reasons: string[] = [];
  if (askRm > milestone.goal_rm * 2.8) {
    anomalyScore += 0.42;
    reasons.push(`Requested RM ${askRm} exceeds expected clinical tier (RM ${milestone.goal_rm})`);
  }
  if (maxDupSimilarity >= 0.84) {
    anomalyScore += 0.48;
    reasons.push(`Near-duplicate photo similarity ${(maxDupSimilarity * 100).toFixed(1)}% detected`);
  }
  if (input.description.trim().length < 25) {
    anomalyScore += 0.22;
    reasons.push("Sparse campaign description (< 25 chars)");
  }
  if (input.photoAmt === 0) {
    anomalyScore += 0.2;
    reasons.push("No verifiable pet photo attached");
  }
  anomalyScore = Math.min(0.99, anomalyScore);

  return {
    rawMargin,
    probRaw,
    probCalibrated,
    riskTier,
    recommendedMilestone: milestone,
    whatIfDeltas,
    anomalyFlag: {
      score: anomalyScore,
      status: anomalyScore >= 0.55 ? "Human Review Queue" : "Auto-Cleared",
      reasons:
        reasons.length > 0
          ? reasons
          : ["Clinical budget aligns with pet profile and zero duplicate photo signals detected."],
    },
  };
}

export function runParitySelfTest(bundle: AdoptionCompactBundle): {
  passed: boolean;
  casesTested: number;
  maxFeatureDiff: number;
  maxMarginDiff: number;
  maxCalProbDiff: number;
} {
  let maxFeatureDiff = 0;
  let maxMarginDiff = 0;
  let maxCalProbDiff = 0;
  for (const fx of bundle.parity_fixtures) {
    let vec = fx.features;
    if (fx.raw_input) {
      vec = buildFeatureVector(fx.raw_input, bundle);
      for (let i = 0; i < Math.min(vec.length, fx.features.length); i++) {
        maxFeatureDiff = Math.max(maxFeatureDiff, Math.abs(vec[i] - fx.features[i]));
      }
    }
    const out = predictFromFeatureVector(vec, bundle);
    maxMarginDiff = Math.max(maxMarginDiff, Math.abs(out.rawMargin - fx.expected_raw_margin));
    maxCalProbDiff = Math.max(maxCalProbDiff, Math.abs(out.probCalibrated - fx.expected_prob_cal));
  }
  return {
    passed: maxFeatureDiff < 1e-4 && maxMarginDiff < 1e-5 && maxCalProbDiff < 1e-5,
    casesTested: bundle.parity_fixtures.length,
    maxFeatureDiff,
    maxMarginDiff,
    maxCalProbDiff,
  };
}
