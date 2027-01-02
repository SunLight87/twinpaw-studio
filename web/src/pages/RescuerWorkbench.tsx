import React, { useEffect, useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, FileDown, ImagePlus, ShieldCheck, Sliders } from "lucide-react";
import {
  loadAdoptionBundle,
  predictAdoptionRisk,
  type AdoptionCompactBundle,
} from "../engine/adoptionEngine";
import type { AdoptionPrediction, AdoptionProfileInput } from "../engine/types";

interface RankedPhoto {
  id: string;
  label: string;
  previewUrl: string;
  appealScore: number;
  embedding: Float32Array;
  dupSim: number;
  topFix: string;
}

const DEFAULT_PROFILE: AdoptionProfileInput = {
  species: "cat",
  ageMonths: 24,
  breedId: 266,
  hasSecondBreed: false,
  gender: 1,
  colorCount: 2,
  isBlackPrimary: true,
  isSolidBlack: false,
  maturitySize: 2,
  furLength: 1,
  vaccinated: 2,
  dewormed: 2,
  sterilized: 2,
  healthInjured: false,
  quantity: 1,
  feeRm: 0,
  stateId: 41326,
  photoAmt: 1,
  videoAmt: 0,
  name: "Oyen",
  description: "Found near Puchong wet market. Gentle adult tabby cat looking for shelter care support and a forever home.",
};

export const RescuerWorkbench: React.FC = () => {
  const fileRef = useRef<HTMLInputElement | null>(null);
  const batchJobRef = useRef<number>(0);
  const ownedBlobUrlsRef = useRef<string[]>([]);

  const [bundle, setBundle] = useState<AdoptionCompactBundle | null>(null);
  const [bundleErr, setBundleErr] = useState<string | null>(null);
  const [profile, setProfile] = useState<AdoptionProfileInput>(DEFAULT_PROFILE);
  const [goalRm, setGoalRm] = useState<number>(100);
  const [pred, setPred] = useState<AdoptionPrediction | null>(null);
  const [tabOnlyProb, setTabOnlyProb] = useState<number | null>(null);
  const [photos, setPhotos] = useState<RankedPhoto[]>([]);
  const [processingPhotos, setProcessingPhotos] = useState(false);
  const [flyerBusy, setFlyerBusy] = useState(false);

  useEffect(() => {
    loadAdoptionBundle()
      .then(setBundle)
      .catch((e) => setBundleErr(e instanceof Error ? e.message : String(e)));
    return () => {
      for (const u of ownedBlobUrlsRef.current) {
        if (u.startsWith("blob:")) URL.revokeObjectURL(u);
      }
    };
  }, []);

  useEffect(() => {
    if (!bundle) return;
    const maxDup = photos.reduce((m, p) => Math.max(m, p.dupSim), 0.15);
    const bestPhoto = photos[0];
    const basePred = predictAdoptionRisk({ ...profile, vision: null }, bundle, goalRm, maxDup);
    setTabOnlyProb(basePred.probCalibrated);
    if (bestPhoto && bundle.vision_svd) {
      setPred(
        predictAdoptionRisk(
          {
            ...profile,
            vision: { pawpularity: bestPhoto.appealScore, embedding: bestPhoto.embedding },
          },
          bundle,
          goalRm,
          maxDup
        )
      );
    } else {
      setPred(basePred);
    }
  }, [bundle, profile, goalRm, photos]);

  const handleDownloadFlyer = async () => {
    if (!pred) return;
    setFlyerBusy(true);
    try {
      const studioMod = await import("../engine/studioRenderer");
      const url = await studioMod.renderShelterAdoptionFlyer(
        photos[0]?.previewUrl ?? null,
        profile,
        pred.recommendedMilestone,
        pred.probCalibrated,
        goalRm
      );
      const a = document.createElement("a");
      a.href = url;
      const slug = (profile.name || "rescue").toLowerCase().replace(/[^a-z0-9]+/g, "-");
      a.download = `${slug}-adoption-voucher-flyer-qr.png`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 4000);
    } finally {
      setFlyerBusy(false);
    }
  };

  const handleBatchUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const fileList = e.target.files;
    if (!fileList || fileList.length === 0) return;
    const files = Array.from(fileList).slice(0, 4);
    e.target.value = "";

    const jobId = ++batchJobRef.current;
    setProcessingPhotos(true);
    try {
      const [visionMod, studioMod] = await Promise.all([
        import("../engine/visionEngine"),
        import("../engine/studioRenderer"),
      ]);
      const ranked: RankedPhoto[] = [...photos];
      for (let i = 0; i < files.length; i++) {
        if (jobId !== batchJobRef.current) return;
        const f = files[i];
        try {
          const decoded = await visionMod.decodeCappedImage(f, 1280);
          try {
            const vis = await visionMod.analyzePetImage(decoded.canvas, {
              recordForDedupLabel: `Rescuer:${f.name}`,
              isBuiltInSample: false,
            });
            if (!vis.ood.isPet) continue;
            // Truthful B-end enhancement: non-destructive smartcrop framing (zero fake AI backdrop)
            const st = await studioMod.runStudioMakeover(decoded.canvas, vis.pawpularity, "cream", {
              unlocked: true,
              skipMatting: true,
              cacheKeyHint: `rescuer:${f.name}:${f.size}`,
            });
            if (st.beforeUrl.startsWith("blob:")) URL.revokeObjectURL(st.beforeUrl);
            ownedBlobUrlsRef.current.push(st.afterUrl);
            ranked.push({
              id: `${Date.now()}-${i}`,
              label: f.name,
              previewUrl: st.afterUrl,
              appealScore: vis.pawpularity,
              embedding: vis.embedding,
              dupSim: vis.duplicate.maxSimilarity,
              topFix: vis.top3Fixes[0]?.title || "Balanced framing",
            });
          } finally {
            decoded.canvas.width = 0;
            decoded.canvas.height = 0;
          }
        } catch {
          // skip unreadable image
        }
      }
      if (jobId !== batchJobRef.current) return;
      ranked.sort((a, b) => b.appealScore - a.appealScore);
      setPhotos(ranked);
      setProfile((prev) => ({ ...prev, photoAmt: Math.max(prev.photoAmt, ranked.length) }));
    } finally {
      if (jobId === batchJobRef.current) {
        setProcessingPhotos(false);
      }
    }
  };

  return (
    <div className="space-y-8">
      <div className="max-w-3xl space-y-2">
        <h1 className="text-3xl font-semibold">Free Rescuer and Shelter Workbench</h1>
        <p className="text-sm text-[var(--ink-secondary)]">
          Built for verified Malaysian shelters and rescuers. Rank candidate listing photos without fake backgrounds, compute GroupKFold-calibrated wait risk in under 1 ms, and auto-size transparent care vouchers.
        </p>
      </div>

      {bundleErr && (
        <div className="rounded-[var(--radius-md)] border border-[var(--accent-amber)]/35 bg-[var(--accent-amber-soft)] p-4 text-xs text-[var(--accent-amber)]">
          Compact adoption model is still syncing from Kaggle Notebook ({bundleErr}).
        </div>
      )}

      <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
        <div className="lg:col-span-7 rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-6 space-y-5">
          <div className="flex items-center gap-2 text-base font-semibold">
            <Sliders className="h-4 w-4 text-[var(--accent-primary)]" />
            Pet Intake Profile (Real-time Browser LightGBM + TF-IDF Ridge)
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <label className="text-xs space-y-1">
              <span className="text-[var(--ink-secondary)]">Pet Name</span>
              <input
                type="text"
                value={profile.name}
                onChange={(e) => setProfile({ ...profile, name: e.target.value })}
                className="w-full rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3 py-2 text-sm"
              />
            </label>
            <label className="text-xs space-y-1">
              <span className="text-[var(--ink-secondary)]">Species</span>
              <select
                value={profile.species}
                onChange={(e) => {
                  const sp = e.target.value as "dog" | "cat";
                  setProfile({ ...profile, species: sp, breedId: sp === "cat" ? 266 : 307 });
                }}
                className="w-full rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3 py-2 text-sm"
              >
                <option value="cat">Cat</option>
                <option value="dog">Dog</option>
              </select>
            </label>
            <label className="text-xs space-y-1">
              <span className="text-[var(--ink-secondary)]">Age (months)</span>
              <input
                type="number"
                min={0}
                max={240}
                value={profile.ageMonths}
                onChange={(e) => setProfile({ ...profile, ageMonths: Number(e.target.value) })}
                className="w-full rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3 py-2 text-sm font-mono-num"
              />
            </label>
            <label className="text-xs space-y-1">
              <span className="text-[var(--ink-secondary)]">Photos on Listing</span>
              <input
                type="number"
                min={0}
                max={30}
                value={profile.photoAmt}
                onChange={(e) => setProfile({ ...profile, photoAmt: Number(e.target.value) })}
                className="w-full rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3 py-2 text-sm font-mono-num"
              />
            </label>
            <label className="text-xs space-y-1">
              <span className="text-[var(--ink-secondary)]">Vaccinated</span>
              <select
                value={profile.vaccinated}
                onChange={(e) => setProfile({ ...profile, vaccinated: Number(e.target.value) as 1 | 2 | 3 })}
                className="w-full rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3 py-2 text-sm"
              >
                <option value={1}>Yes</option>
                <option value={2}>No</option>
                <option value={3}>Not sure</option>
              </select>
            </label>
            <label className="text-xs space-y-1">
              <span className="text-[var(--ink-secondary)]">Sterilized / Neutered</span>
              <select
                value={profile.sterilized}
                onChange={(e) => setProfile({ ...profile, sterilized: Number(e.target.value) as 1 | 2 | 3 })}
                className="w-full rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3 py-2 text-sm"
              >
                <option value={1}>Yes</option>
                <option value={2}>No</option>
                <option value={3}>Not sure</option>
              </select>
            </label>
            <label className="text-xs space-y-1">
              <span className="text-[var(--ink-secondary)]">Requested Micro-Goal (RM)</span>
              <input
                type="number"
                min={10}
                max={2000}
                value={goalRm}
                onChange={(e) => setGoalRm(Number(e.target.value))}
                className="w-full rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3 py-2 text-sm font-mono-num"
              />
            </label>
            <label className="flex items-center gap-2 pt-5 text-xs">
              <input
                type="checkbox"
                checked={profile.healthInjured}
                onChange={(e) => setProfile({ ...profile, healthInjured: e.target.checked })}
                className="h-4 w-4 accent-[var(--accent-primary)]"
              />
              Minor or serious injury / vet treatment needed
            </label>
          </div>

          <label className="block text-xs space-y-1">
            <span className="text-[var(--ink-secondary)]">Listing Description (scored locally by TF-IDF Ridge)</span>
            <textarea
              rows={3}
              value={profile.description}
              onChange={(e) => setProfile({ ...profile, description: e.target.value })}
              className="w-full rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-3 text-sm"
            />
          </label>

          <div className="border-t border-[var(--border-hairline)] pt-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-sm font-semibold">Truthful Multi-Photo Best-Cover Ranker</div>
              <input
                ref={fileRef}
                type="file"
                multiple
                accept="image/*"
                className="hidden"
                onChange={handleBatchUpload}
              />
              <button
                type="button"
                onClick={() => fileRef.current?.click()}
                disabled={processingPhotos}
                className="inline-flex whitespace-nowrap items-center gap-1.5 rounded-[var(--radius-sm)] bg-[var(--bg-ink)] px-3.5 py-2 text-xs font-semibold text-white hover:opacity-90 disabled:opacity-50"
              >
                <ImagePlus className="h-3.5 w-3.5" />
                {processingPhotos ? "Scoring photos..." : "Rank 1 to 4 listing photos"}
              </button>
            </div>
            <p className="text-[11px] text-[var(--ink-muted)]">
              Ranks natural photos by predicted appeal and framing clarity without artificial background swaps, preserving adopter trust.
            </p>
            {photos.length > 0 && (
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                {photos.map((ph, idx) => (
                  <div key={ph.id} className="rounded-[var(--radius-md)] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-3 space-y-2">
                    <div className="flex items-center justify-between text-xs font-semibold">
                      <span>{idx === 0 ? "Recommended Cover #1" : `Candidate #${idx + 1}`}</span>
                      <span className="font-mono-num text-[var(--accent-teal)]">
                        Appeal {ph.appealScore.toFixed(1)}
                      </span>
                    </div>
                    <img src={ph.previewUrl} alt={ph.label} className="h-44 w-full rounded object-cover" />
                    <div className="flex items-center justify-between text-[11px] text-[var(--ink-secondary)]">
                      <span>{ph.topFix}</span>
                      <a
                        href={ph.previewUrl}
                        download={`cover-${idx + 1}.jpg`}
                        className="font-semibold text-[var(--accent-primary)] underline"
                      >
                        Download cropped
                      </a>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>

        <div className="lg:col-span-5 space-y-5">
          {pred && (
            <>
              <div className="rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-6 space-y-4">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-[var(--ink-muted)]">
                    Calibrated P(Unadopted &gt; 100 days)
                  </span>
                  <span
                    className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                      pred.riskTier === "High Wait Risk"
                        ? "bg-[var(--accent-primary-soft)] text-[var(--accent-primary)]"
                        : pred.riskTier === "Moderate Wait Risk"
                          ? "bg-[var(--accent-amber-soft)] text-[var(--accent-amber)]"
                          : "bg-[var(--accent-teal-soft)] text-[var(--accent-teal)]"
                    }`}
                  >
                    {pred.riskTier}
                  </span>
                </div>

                <div className="flex items-baseline gap-3">
                  <span className="font-display text-5xl font-semibold text-[var(--ink-primary)] font-mono-num">
                    {(pred.probCalibrated * 100).toFixed(1)}%
                  </span>
                  <span className="text-xs text-[var(--ink-muted)] font-mono-num">
                    {photos.length > 0 && bundle?.vision_svd
                      ? `Unified Multimodal (+Vision ${tabOnlyProb !== null ? `${pred.probCalibrated >= tabOnlyProb ? "+" : ""}${((pred.probCalibrated - tabOnlyProb) * 100).toFixed(1)} pts` : ""})`
                      : "GroupKFold calibrated (Tabular + Bigram)"}
                  </span>
                </div>

                <div className="rounded-[var(--radius-md)] bg-[var(--bg-canvas)] p-4 text-xs space-y-2">
                  <div className="font-semibold text-[var(--ink-primary)]">
                    Recommended Care Voucher: {pred.recommendedMilestone.label}
                  </div>
                  <div className="text-[var(--ink-secondary)]">
                    Suggested Goal: <strong className="font-mono-num">RM {pred.recommendedMilestone.goal_rm}</strong> (pooled via verified partner shelters)
                  </div>
                  <div className="text-[var(--ink-muted)]">{pred.recommendedMilestone.impact_line}</div>
                  <button
                    type="button"
                    disabled={flyerBusy}
                    onClick={handleDownloadFlyer}
                    className="mt-1 inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] bg-[var(--accent-teal)] px-3 py-2 text-xs font-semibold text-white hover:opacity-90 disabled:opacity-50"
                  >
                    <FileDown className="h-3.5 w-3.5" />
                    {flyerBusy ? "Generating QR Flyer..." : "Download Shelter Adoption Flyer (QR PNG)"}
                  </button>
                </div>

                <div className="border-t border-[var(--border-hairline)] pt-4 space-y-2">
                  <div className="text-xs font-semibold text-[var(--ink-primary)]">
                    Observational listing sensitivity (live browser rerun)
                  </div>
                  {pred.whatIfDeltas.map((w) => (
                    <div key={w.label} className="flex items-center justify-between text-xs">
                      <span className="text-[var(--ink-secondary)]">{w.label}</span>
                      <span
                        className={`font-mono-num font-semibold ${
                          w.deltaProb < 0 ? "text-[var(--accent-teal)]" : "text-[var(--ink-muted)]"
                        }`}
                      >
                        {w.deltaProb >= 0 ? "+" : ""}
                        {(w.deltaProb * 100).toFixed(1)} pts → {(w.newProb * 100).toFixed(1)}%
                      </span>
                    </div>
                  ))}
                  <p className="text-[11px] text-[var(--ink-muted)]">
                    Reflects listing completeness associations only; medical fields drive voucher tiers rather than causal risk sliders.
                  </p>
                </div>
              </div>

              <div
                className={`rounded-[var(--radius-lg)] border p-5 space-y-2 ${
                  pred.anomalyFlag.status === "Auto-Cleared"
                    ? "border-[var(--accent-teal)]/35 bg-[var(--accent-teal-soft)]/60"
                    : "border-[var(--accent-danger)]/40 bg-[var(--accent-danger-soft)]"
                }`}
              >
                <div className="flex items-center justify-between text-sm font-semibold">
                  <span className="inline-flex items-center gap-2">
                    {pred.anomalyFlag.status === "Auto-Cleared" ? (
                      <ShieldCheck className="h-4 w-4 text-[var(--accent-teal)]" />
                    ) : (
                      <AlertTriangle className="h-4 w-4 text-[var(--accent-danger)]" />
                    )}
                    Anti-Fraud Triage: {pred.anomalyFlag.status}
                  </span>
                  <span className="font-mono-num text-xs">
                    Risk {(pred.anomalyFlag.score * 100).toFixed(0)}/100
                  </span>
                </div>
                <ul className="space-y-1 text-xs text-[var(--ink-secondary)]">
                  {pred.anomalyFlag.reasons.map((r, i) => (
                    <li key={i} className="flex items-start gap-1.5">
                      <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 opacity-70" />
                      <span>{r}</span>
                    </li>
                  ))}
                </ul>
                <p className="text-[11px] text-[var(--ink-muted)]">
                  Try setting Requested Micro-Goal to RM 900 to test the human-review fraud queue trigger live.
                </p>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
