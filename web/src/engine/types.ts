export type Species = "dog" | "cat";

export type StudioPresetId = "magazine" | "bokeh" | "cream" | "sticker";

export type PaymentRail = "duitnow" | "tng" | "fpx" | "card";

export interface FundSplit {
  rail: PaymentRail;
  railLabel: string;
  baseRm: number;
  tipRm: number;
  totalRm: number;
  gatewayFeeRm: number;
  gatewayRateNote: string;
  shelterNetRm: number;
  platformNetRm: number;
  netPctOfTotal: number;
}

export interface CompositionFlag {
  name: string;
  prob: number;
  active: boolean;
  tip: string;
  direction: "positive" | "negative" | "context";
}

export interface OodDiagnostics {
  isPet: boolean;
  dismaxScore: number;
  triscoreFused: number;
  calibratedFusionScore?: number | null;
  usedCalibratedFusion?: boolean;
  imagenetPetProb: number | null;
  energy: number;
  minProtoDist: number;
  flipCosine: number | null;
  triggeredTriScore: boolean;
  threshold: number;
  reason: string;
}

export interface DuplicateCheck {
  dhashHex: string;
  maxSimilarity: number;
  matchedLabel: string | null;
  isDuplicateAlert: boolean;
  threshold: number;
}

export interface VisionAnalysis {
  pawpularity: number;
  species: Species;
  dogProb: number;
  catProb: number;
  flags: CompositionFlag[];
  top3Fixes: { title: string; detail: string; estGain: string }[];
  embedding: Float32Array;
  ood: OodDiagnostics;
  duplicate: DuplicateCheck;
  inferenceMs: number;
  backend: string;
}

export interface StudioResult {
  preset: StudioPresetId;
  beforeUrl: string;
  afterUrl: string;
  stickerUrl: string | null;
  beforePaw: number;
  afterPaw: number;
  deltaPaw: number;
  fgAreaRatio: number;
  usedFallback: boolean;
  fallbackReason: string | null;
  cropBox: { x: number; y: number; w: number; h: number };
  mattingMs: number;
  renderMs: number;
  cacheHit: boolean;
}

export interface CareMilestone {
  label: string;
  unit_rm: number;
  goal_rm: number;
  impact_line: string;
}

export interface RescueTwinPet {
  id: string;
  name: string;
  species: Species;
  breed: string;
  coat: string;
  coat_hex: string;
  accent_hex: string;
  age_months: number;
  age_label: string;
  state: string;
  vaccinated: boolean;
  dewormed: boolean;
  sterilized: boolean;
  health_flag: boolean;
  calibrated_long_stay_risk: number;
  predicted_photo_appeal: number;
  milestone: CareMilestone;
  source_credit: string;
  dhash_hex?: string;
  emb_scale: number;
  emb_q8: number[];
}

export type RoutingPolicyMode = "dynamic_deficit" | "greedy_similarity" | "static_risk_argmax";

export interface RescueTwinMatch {
  pet: RescueTwinPet;
  visualSimilarity: number;
  routingPolicy:
    | "stochastic_expected_exposure"
    | "dynamic_cumulative_deficit"
    | "preselected_widget"
    | "greedy_similarity"
    | "static_risk_argmax";
  candidatesConsidered: number;
  exposureCount: number;
  alternatives: { pet: RescueTwinPet; visualSimilarity: number }[];
}

export interface AdoptionProfileInput {
  species: Species;
  ageMonths: number;
  breedId: number;
  breed2Id?: number;
  hasSecondBreed: boolean;
  gender: 1 | 2 | 3;
  colorCount: number;
  isBlackPrimary: boolean;
  isSolidBlack?: boolean;
  maturitySize: 1 | 2 | 3 | 4;
  furLength: 1 | 2 | 3;
  vaccinated: 1 | 2 | 3;
  dewormed: 1 | 2 | 3;
  sterilized: 1 | 2 | 3;
  healthInjured: boolean;
  quantity: number;
  feeRm: number;
  stateId: number;
  photoAmt: number;
  videoAmt: number;
  name: string;
  description: string;
  vision?: {
    pawpularity: number;
    embedding: number[] | Float32Array;
  } | null;
}

export interface AdoptionPrediction {
  rawMargin: number;
  probRaw: number;
  probCalibrated: number;
  riskTier: "High Wait Risk" | "Moderate Wait Risk" | "Faster Adoption Outlook";
  recommendedMilestone: CareMilestone;
  whatIfDeltas: { label: string; newProb: number; deltaProb: number }[];
  anomalyFlag: {
    score: number;
    status: "Auto-Cleared" | "Human Review Queue";
    reasons: string[];
  };
}

export interface LedgerEntry {
  id: string;
  timestamp: string;
  petId: string;
  petName: string;
  state: string;
  milestoneLabel: string;
  amountRm: number;
  platformTipRm: number;
  gatewayFeeRm?: number;
  shelterNetRm: number;
  paymentMethod: string;
  mode: "simulated_local" | "simulated_d1";
  botCheckPassed: boolean;
}
