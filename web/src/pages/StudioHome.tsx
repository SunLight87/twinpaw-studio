import React, { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  HeartHandshake,
  RefreshCw,
  Scissors,
  Share2,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Upload,
} from "lucide-react";
import { BeforeAfterSlider } from "../components/BeforeAfterSlider";
import { CheckoutModal, DownloadPackBar } from "../components/CheckoutModal";
import { TwinCoatAvatar } from "../components/TwinCoatAvatar";
import {
  fetchSimulatedLedger,
  loadRescueTwinIndex,
  matchRescueTwin,
  type RescueTwinIndex,
} from "../engine/fairRouter";
import type {
  FundSplit,
  LedgerEntry,
  RescueTwinMatch,
  RoutingPolicyMode,
  StudioPresetId,
  StudioResult,
  VisionAnalysis,
} from "../engine/types";

const PRESET_LABELS: Record<StudioPresetId, string> = {
  magazine: "Warm Editorial",
  bokeh: "Studio Bokeh",
  cream: "Gallery Cream",
  sticker: "Chat Sticker",
};

export const SAMPLE_IMAGES = [
  { id: "sample-cat", label: "Ginger tabby cat", url: "/samples/sample_cat.jpg", petName: "Marmalade" },
  { id: "sample-dog", label: "Golden shelter dog", url: "/samples/sample_dog.jpg", petName: "Sunny" },
  { id: "sample-kennel", label: "Cluttered kennel pup", url: "/samples/sample_kennel.jpg", petName: "Pebble" },
  { id: "sample-ood", label: "Receipt (OOD test)", url: "/samples/sample_ood_receipt.png", petName: "Receipt" },
];

interface StudioHomeProps {
  initialSampleId?: string;
  preselectedTwinId?: string | null;
  onClearPreselectedTwin?: () => void;
}

export const StudioHome: React.FC<StudioHomeProps> = ({
  initialSampleId,
  preselectedTwinId,
  onClearPreselectedTwin,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const activeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const activeCacheHintRef = useRef<string>("img");
  const lastRenderedNameRef = useRef<string>("Mochi");
  const jobIdRef = useRef<number>(0);
  const ledgerSectionRef = useRef<HTMLElement | null>(null);
  const ledgerLoadedRef = useRef<boolean>(false);

  // Track generated blob URLs so every replaced/unmounted URL is cleanly revoked (zero memory leak)
  const prevStudioUrlsRef = useRef<string[]>([]);
  const prevKeepsakeUrlRef = useRef<string | null>(null);

  const [petName, setPetName] = useState("Mochi");
  const [preset, setPreset] = useState<StudioPresetId>("magazine");
  const [mattingEnabled, setMattingEnabled] = useState<boolean>(true);
  const [routingMode, setRoutingMode] = useState<RoutingPolicyMode>("dynamic_deficit");
  const [busyStage, setBusyStage] = useState<string | null>(null);
  const [mattingUpgrading, setMattingUpgrading] = useState<boolean>(false);
  const [stickerBusy, setStickerBusy] = useState<boolean>(false);
  const [storyBusy, setStoryBusy] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [analysis, setAnalysis] = useState<VisionAnalysis | null>(null);
  const [studio, setStudio] = useState<StudioResult | null>(null);
  const [twinMatch, setTwinMatch] = useState<RescueTwinMatch | null>(null);
  const [twinIndex, setTwinIndex] = useState<RescueTwinIndex | null>(null);
  const [globalPetCounts, setGlobalPetCounts] = useState<Record<string, number>>({});

  const [checkoutOpen, setCheckoutOpen] = useState(false);
  const [unlocked, setUnlocked] = useState(false);
  const [paidSplit, setPaidSplit] = useState<FundSplit | null>(null);
  const [keepsakeUrl, setKeepsakeUrl] = useState<string | null>(null);
  const [ledger, setLedger] = useState<LedgerEntry[]>([]);
  const [ledgerBackend, setLedgerBackend] = useState<"d1" | "local">("local");

  const revokeStudioUrls = (urls: string[]) => {
    for (const u of urls) {
      if (u.startsWith("blob:")) URL.revokeObjectURL(u);
    }
  };

  const replaceStudio = (next: StudioResult | null) => {
    const oldUrls = prevStudioUrlsRef.current;
    const nextUrls = next
      ? Array.from(new Set([next.beforeUrl, next.afterUrl, ...(next.stickerUrl ? [next.stickerUrl] : [])]))
      : [];
    prevStudioUrlsRef.current = nextUrls;
    setStudio(next);
    // Delay revoke one frame so swapped <img> finishes painting cleanly
    if (oldUrls.length > 0) {
      window.setTimeout(() => {
        const keep = new Set(prevStudioUrlsRef.current);
        revokeStudioUrls(oldUrls.filter((u) => !keep.has(u)));
      }, 150);
    }
  };

  const replaceKeepsakeUrl = (next: string | null) => {
    const prev = prevKeepsakeUrlRef.current;
    prevKeepsakeUrlRef.current = next;
    setKeepsakeUrl(next);
    if (prev && prev !== next && prev.startsWith("blob:")) {
      window.setTimeout(() => URL.revokeObjectURL(prev), 150);
    }
  };

  useEffect(() => {
    return () => {
      revokeStudioUrls(prevStudioUrlsRef.current);
      if (prevKeepsakeUrlRef.current?.startsWith("blob:")) {
        URL.revokeObjectURL(prevKeepsakeUrlRef.current);
      }
      if (activeCanvasRef.current) {
        activeCanvasRef.current.width = 0;
        activeCanvasRef.current.height = 0;
        activeCanvasRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    loadRescueTwinIndex().then(setTwinIndex).catch(() => {});
    // Silent background Worker ONNX warmup after initial paint so first user upload runs in ~50 ms
    const ric = (window as unknown as { requestIdleCallback?: (cb: () => void, o?: { timeout: number }) => number })
      .requestIdleCallback;
    const warm = () => {
      import("../engine/visionEngine")
        .then((m) => m.warmupVisionWorker())
        .catch(() => {});
    };
    if (typeof ric === "function") {
      ric(warm, { timeout: 1500 });
    } else {
      window.setTimeout(warm, 900);
    }
  }, []);

  // Lazy-fetch optional /api/ledger only when the ledger scrolls near viewport (0 Worker hits on bounce)
  useEffect(() => {
    const el = ledgerSectionRef.current;
    if (!el || ledgerLoadedRef.current) return;
    const loadOnce = () => {
      if (ledgerLoadedRef.current) return;
      ledgerLoadedRef.current = true;
      fetchSimulatedLedger().then((res) => {
        setLedger(res.entries);
        setGlobalPetCounts(res.petCounts);
        setLedgerBackend(res.backend);
      });
    };
    if (typeof IntersectionObserver === "undefined") {
      loadOnce();
      return;
    }
    const io = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          io.disconnect();
          loadOnce();
        }
      },
      { rootMargin: "200px" }
    );
    io.observe(el);
    return () => io.disconnect();
  }, []);

  useEffect(() => {
    if (initialSampleId) {
      const s = SAMPLE_IMAGES.find((x) => x.id === initialSampleId);
      if (s) {
        setPetName(s.petName);
        void processInput(s.url, s.label, {
          nextPetName: s.petName,
          isBuiltInSample: true,
          cacheKeyHint: s.id,
        });
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialSampleId]);

  const processInput = async (
    input: File | string,
    label: string,
    opts: {
      nextPetName: string;
      isBuiltInSample: boolean;
      cacheKeyHint: string;
      overridePreset?: StudioPresetId;
      useMatting?: boolean;
    }
  ) => {
    const jobId = ++jobIdRef.current;
    lastRenderedNameRef.current = opts.nextPetName;
    setErrorMsg(null);
    setUnlocked(false);
    setPaidSplit(null);
    setMattingUpgrading(false);
    replaceKeepsakeUrl(null);
    setBusyStage("Loading browser worker AI and running OOD + visual analysis...");

    try {
      const [visionMod, studioMod] = await Promise.all([
        import("../engine/visionEngine"),
        import("../engine/studioRenderer"),
      ]);
      if (jobId !== jobIdRef.current) return;

      const decoded = await visionMod.decodeCappedImage(input, 1280);
      if (jobId !== jobIdRef.current) {
        decoded.canvas.width = 0;
        decoded.canvas.height = 0;
        return;
      }

      if (activeCanvasRef.current) {
        activeCanvasRef.current.width = 0;
        activeCanvasRef.current.height = 0;
      }
      activeCanvasRef.current = decoded.canvas;
      activeCacheHintRef.current = opts.cacheKeyHint;

      const idx = twinIndex ?? (await loadRescueTwinIndex());
      if (jobId !== jobIdRef.current) return;
      if (!twinIndex) setTwinIndex(idx);

      const vis = await visionMod.analyzePetImage(decoded.canvas, {
        recordForDedupLabel: label,
        isBuiltInSample: opts.isBuiltInSample,
        catalogPets: idx.pets,
      });
      if (jobId !== jobIdRef.current) return;
      setAnalysis(vis);

      if (!vis.ood.isPet) {
        replaceStudio(null);
        setTwinMatch(null);
        return;
      }

      const usePreset = opts.overridePreset ?? preset;
      const wantAutoMatte = opts.useMatting ?? (mattingEnabled || usePreset === "sticker");

      // Stage A (~50-90 ms): Instant smartcrop studio preview + Rescue Twin match
      setBusyStage("Composing instant studio preview locally...");
      const fastStudio = await studioMod.runStudioMakeover(decoded.canvas, vis.pawpularity, usePreset, {
        unlocked: false,
        petName: opts.nextPetName,
        cacheKeyHint: opts.cacheKeyHint,
        skipMatting: usePreset !== "sticker",
      });
      if (jobId !== jobIdRef.current) return;
      replaceStudio(fastStudio);

      const match = matchRescueTwin(vis.embedding, vis.species, idx, {
        useDynamicDeficit: true,
        policyOverride: routingMode,
        preselectedPetId: preselectedTwinId,
        globalCounts: globalPetCounts,
      });
      setTwinMatch(match);
      setBusyStage(null);

      // Stage B (~0.9-1.1 s in background Worker, 0 ms UI freeze): Seamless neural u2netp studio bokeh upgrade
      if (wantAutoMatte && usePreset !== "sticker") {
        setMattingUpgrading(true);
        try {
          const mattedStudio = await studioMod.runStudioMakeover(decoded.canvas, vis.pawpularity, usePreset, {
            unlocked: false,
            petName: opts.nextPetName,
            cacheKeyHint: opts.cacheKeyHint,
            skipMatting: false,
          });
          if (jobId === jobIdRef.current) {
            replaceStudio(mattedStudio);
          } else {
            revokeStudioUrls([mattedStudio.beforeUrl, mattedStudio.afterUrl]);
          }
        } catch {
          // Keep Stage A fast framing intact if matting fails on constrained devices
        } finally {
          if (jobId === jobIdRef.current) setMattingUpgrading(false);
        }
      }
    } catch (err) {
      if (jobId === jobIdRef.current) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (jobId === jobIdRef.current) {
        setBusyStage(null);
        setMattingUpgrading(false);
      }
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    const cleanName = file.name.replace(/\.[^.]+$/, "").slice(0, 18) || "My Pet";
    setPetName(cleanName);
    void processInput(file, file.name, {
      nextPetName: cleanName,
      isBuiltInSample: false,
      cacheKeyHint: `${file.name}:${file.size}:${file.lastModified}`,
    });
  };

  const rerenderActiveCanvas = async (
    nextPreset: StudioPresetId,
    nextMatting: boolean,
    nextPetName: string,
    nextUnlocked: boolean,
    nextSplit: FundSplit | null
  ) => {
    if (!activeCanvasRef.current || !analysis || !analysis.ood.isPet) return;
    const jobId = ++jobIdRef.current;
    lastRenderedNameRef.current = nextPetName;
    setMattingUpgrading(false);
    setBusyStage(
      nextMatting ? `Rendering ${PRESET_LABELS[nextPreset]} (cached worker matte)...` : `Rendering ${PRESET_LABELS[nextPreset]}...`
    );
    try {
      const studioMod = await import("../engine/studioRenderer");
      const st = await studioMod.runStudioMakeover(
        activeCanvasRef.current,
        analysis.pawpularity,
        nextPreset,
        {
          unlocked: nextUnlocked,
          petName: nextPetName,
          cacheKeyHint: activeCacheHintRef.current,
          skipMatting: !nextMatting,
          includeSticker: nextUnlocked && nextMatting,
        }
      );
      if (jobId !== jobIdRef.current) return;
      replaceStudio(st);
      if (nextUnlocked && twinMatch && nextSplit) {
        const card = await studioMod.renderImpactKeepsakeCard(
          st.afterUrl,
          twinMatch,
          nextPetName,
          nextSplit.totalRm,
          nextSplit.shelterNetRm
        );
        if (jobId !== jobIdRef.current) return;
        replaceKeepsakeUrl(card);
      }
    } catch (err) {
      if (jobId === jobIdRef.current) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (jobId === jobIdRef.current) {
        setBusyStage(null);
      }
    }
  };

  const handlePresetSwitch = (nextPreset: StudioPresetId) => {
    const nextMatting = mattingEnabled || nextPreset === "sticker";
    setPreset(nextPreset);
    if (nextMatting !== mattingEnabled) setMattingEnabled(nextMatting);
    void rerenderActiveCanvas(nextPreset, nextMatting, petName, unlocked, paidSplit);
  };

  const handleToggleMatting = () => {
    const nextMatting = !mattingEnabled;
    setMattingEnabled(nextMatting);
    void rerenderActiveCanvas(preset, nextMatting, petName, unlocked, paidSplit);
  };

  // Debounced live cover re-render ONLY when the user manually edits petName in the input (< 15 ms cached)
  useEffect(() => {
    if (!activeCanvasRef.current || !analysis || !analysis.ood.isPet || preset !== "magazine") return;
    if (petName === lastRenderedNameRef.current) return;
    const t = window.setTimeout(() => {
      if (petName === lastRenderedNameRef.current) return;
      void rerenderActiveCanvas(preset, mattingEnabled, petName, unlocked, paidSplit);
    }, 280);
    return () => window.clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [petName]);

  const handleRerollTwin = (overrideMode?: RoutingPolicyMode) => {
    if (!analysis || !twinIndex) return;
    const mode = overrideMode ?? routingMode;
    if (overrideMode) setRoutingMode(overrideMode);
    if (preselectedTwinId && onClearPreselectedTwin) onClearPreselectedTwin();
    const nextMatch = matchRescueTwin(analysis.embedding, analysis.species, twinIndex, {
      useDynamicDeficit: true,
      policyOverride: mode,
      globalCounts: globalPetCounts,
    });
    setTwinMatch(nextMatch);
  };

  const handleDownloadViralStory = async () => {
    if (!studio || !twinMatch) return;
    setStoryBusy(true);
    try {
      const studioMod = await import("../engine/studioRenderer");
      const url = await studioMod.renderViralStoryCard(studio.afterUrl, twinMatch, petName);
      const a = document.createElement("a");
      a.href = url;
      const slug = (petName || "pet").toLowerCase().replace(/[^a-z0-9]+/g, "-");
      a.download = `${slug}-rescue-twin-story-qr.png`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 4000);
    } finally {
      setStoryBusy(false);
    }
  };

  const handleUnlocked = async (entry: LedgerEntry, split: FundSplit) => {
    setCheckoutOpen(false);
    setUnlocked(true);
    setPaidSplit(split);
    setLedger((prev) => [entry, ...prev]);
    if (activeCanvasRef.current && analysis && twinMatch) {
      await rerenderActiveCanvas(preset, mattingEnabled, petName, true, split);
    }
  };

  const handleGenerateStickerOnDemand = async () => {
    if (!activeCanvasRef.current || !analysis || !studio) return;
    setStickerBusy(true);
    setMattingEnabled(true);
    try {
      await rerenderActiveCanvas(preset, true, petName, unlocked, paidSplit);
    } finally {
      setStickerBusy(false);
    }
  };

  const totalSimRm = ledger.reduce((s, e) => s + (Number.isFinite(e.amountRm) ? e.amountRm : 0), 0);

  return (
    <div className="space-y-10">
      <section className="grid grid-cols-1 gap-8 lg:grid-cols-12 lg:items-start">
        <div className="lg:col-span-5 space-y-5">
          <h1 className="text-4xl font-semibold tracking-tight text-[var(--ink-primary)] sm:text-[44px] sm:leading-[1.12]">
            Digital foster keepsakes that fund overlooked shelter twins.
          </h1>
          <p className="text-base text-[var(--ink-secondary)]">
            Upload any cat or dog photo to match an overlooked rescue twin locally in your browser at zero server cost, directing DuitNow RM 10 micro-pledges to verified shelter care pools.
          </p>

          {preselectedTwinId && (
            <div className="flex items-center justify-between rounded-[var(--radius-sm)] border border-[var(--accent-teal)]/35 bg-[var(--accent-teal-soft)] px-3.5 py-2 text-xs text-[var(--accent-teal)]">
              <span>Widget handoff active: paired with rescue {preselectedTwinId}</span>
              {onClearPreselectedTwin && (
                <button type="button" onClick={onClearPreselectedTwin} className="underline font-medium">
                  Clear
                </button>
              )}
            </div>
          )}

          <div className="rounded-[var(--radius-lg)] border border-dashed border-[var(--border-strong)] bg-[var(--bg-surface)] p-5 shadow-[var(--shadow-soft)]">
            <div className="flex flex-wrap items-center gap-3">
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                className="hidden"
                onChange={handleFileChange}
              />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex whitespace-nowrap items-center gap-2 rounded-[var(--radius-sm)] bg-[var(--accent-primary)] px-4 py-2.5 text-sm font-semibold text-white hover:bg-[var(--accent-primary-hover)]"
              >
                <Upload className="h-4 w-4" />
                Upload pet photo
              </button>
              <input
                type="text"
                value={petName}
                onChange={(e) => setPetName(e.target.value)}
                aria-label="Pet name for magazine cover"
                placeholder="Pet name"
                className="w-36 rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3 py-2 text-sm text-[var(--ink-primary)]"
              />
            </div>

            <div className="mt-4">
              <div className="text-xs text-[var(--ink-muted)]">Or try instant on-device samples (cat and dog):</div>
              <div className="mt-2 flex flex-wrap gap-2">
                {SAMPLE_IMAGES.map((s) => (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => {
                      setPetName(s.petName);
                      void processInput(s.url, s.label, {
                        nextPetName: s.petName,
                        isBuiltInSample: true,
                        cacheKeyHint: s.id,
                      });
                    }}
                    className={`rounded-full border px-3 py-1 text-xs font-medium ${
                      s.id === "sample-ood"
                        ? "border-[var(--accent-danger)]/35 bg-[var(--accent-danger-soft)] text-[var(--accent-danger)] hover:opacity-90"
                        : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--ink-primary)] hover:border-[var(--border-strong)]"
                    }`}
                  >
                    {s.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-1 border-t border-[var(--border-hairline)] pt-3 text-xs text-[var(--ink-muted)]">
              <span>Off-main-thread Worker ONNX</span>
              <span>Photos never leave device</span>
              <span>Simulated DuitNow sandbox</span>
            </div>
          </div>

          {busyStage && (
            <div className="flex items-center gap-2.5 rounded-[var(--radius-md)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-3 text-sm text-[var(--ink-primary)]">
              <RefreshCw className="h-4 w-4 animate-spin text-[var(--accent-primary)]" />
              <span>{busyStage}</span>
            </div>
          )}

          {errorMsg && (
            <div className="rounded-[var(--radius-md)] border border-[var(--accent-danger)]/30 bg-[var(--accent-danger-soft)] px-4 py-3 text-sm text-[var(--accent-danger)]">
              {errorMsg}
            </div>
          )}

          {analysis && !analysis.ood.isPet && (
            <div className="rounded-[var(--radius-lg)] border border-[var(--accent-danger)]/40 bg-[var(--accent-danger-soft)] p-5">
              <div className="flex items-center gap-2 text-base font-semibold text-[var(--accent-danger)]">
                <ShieldAlert className="h-5 w-5" />
                Out-of-distribution non-pet upload blocked locally
              </div>
              <p className="mt-2 text-sm text-[var(--ink-primary)]">{analysis.ood.reason}</p>
              <div className="mt-3 grid grid-cols-3 gap-2 text-xs font-mono-num">
                <div>DisMax z: {analysis.ood.dismaxScore.toFixed(2)}</div>
                <div>OOD score: {analysis.ood.triscoreFused.toFixed(2)}</div>
                <div>
                  {analysis.ood.imagenetPetProb !== null
                    ? `Pet prob: ${(analysis.ood.imagenetPetProb * 100).toFixed(1)}%`
                    : `Flip cos: ${analysis.ood.flipCosine !== null ? analysis.ood.flipCosine.toFixed(3) : "n/a"}`}
                </div>
              </div>
              <p className="mt-2 text-xs text-[var(--ink-secondary)]">
                Zero server bandwidth wasted. Upload a clear cat or dog photo to enter the studio.
              </p>
            </div>
          )}

          {analysis && analysis.ood.isPet && analysis.duplicate.isDuplicateAlert && (
            <div className="rounded-[var(--radius-md)] border border-[var(--accent-amber)]/40 bg-[var(--accent-amber-soft)] p-4 text-xs text-[var(--ink-primary)]">
              <div className="flex items-center gap-1.5 font-semibold text-[var(--accent-amber)]">
                <AlertTriangle className="h-4 w-4" />
                Near-duplicate photo detected ({(analysis.duplicate.maxSimilarity * 100).toFixed(1)}% hybrid match with {analysis.duplicate.matchedLabel})
              </div>
              <p className="mt-1 text-[var(--ink-secondary)]">
                Pet owners may proceed freely. On Rescuer fundraising listings, near-duplicate matches automatically trigger human review.
              </p>
            </div>
          )}
        </div>

        <div className="lg:col-span-7">
          {!studio || !analysis ? (
            <div className="rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-7 shadow-[var(--shadow-soft)]">
              <div className="grid grid-cols-1 gap-6 sm:grid-cols-2">
                <div className="flex flex-col justify-between rounded-[var(--radius-md)] bg-[var(--bg-subtle)] p-5">
                  <div>
                    <div className="text-xs font-medium text-[var(--accent-primary)]">Step 1 · Instant Worker AI</div>
                    <h2 className="mt-1 text-xl font-semibold">Zero-freeze local keepsake</h2>
                    <p className="mt-2 text-sm text-[var(--ink-secondary)]">
                      Vision diagnostics run inside a dedicated Web Worker with Safari-safe rendering and lazy-loaded <code className="font-mono-num text-xs">u2netp.onnx</code> sticker cutout on demand.
                    </p>
                  </div>
                  <div className="mt-5 font-mono-num text-xs text-[var(--ink-muted)]">
                    Inference cost: $0.00 / 1,000 users
                  </div>
                </div>
                <div className="flex flex-col justify-between rounded-[var(--radius-md)] bg-[var(--bg-subtle)] p-5">
                  <div>
                    <div className="text-xs font-medium text-[var(--accent-teal)]">Step 2 · Fair twin routing</div>
                    <h2 className="mt-1 text-xl font-semibold">Break the Matthew effect</h2>
                    <p className="mt-2 text-sm text-[var(--ink-secondary)]">
                      128-d coat and appearance matching pairs your pet with overlooked shelter rescues using GroupKFold-calibrated long-stay risk and expected-exposure sampling.
                    </p>
                  </div>
                  <div className="mt-5 font-mono-num text-xs text-[var(--ink-muted)]">
                    Pick a cat or dog sample on the left to test live
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-6 md:grid-cols-12">
              <div className="md:col-span-7 space-y-4 rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5 shadow-[var(--shadow-soft)]">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap gap-1.5">
                    {(Object.keys(PRESET_LABELS) as StudioPresetId[]).map((pid) => (
                      <button
                        key={pid}
                        type="button"
                        onClick={() => handlePresetSwitch(pid)}
                        className={`rounded-full px-3 py-1 text-xs font-medium ${
                          preset === pid
                            ? "bg-[var(--bg-ink)] text-[var(--ink-on-dark)]"
                            : "bg-[var(--bg-subtle)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                        }`}
                      >
                        {PRESET_LABELS[pid]}
                      </button>
                    ))}
                  </div>
                  <span className="font-mono-num text-xs text-[var(--ink-muted)]">
                    {studio.cacheHit ? `${studio.renderMs} ms cached` : `${analysis.inferenceMs + studio.mattingMs} ms worker`}
                  </span>
                </div>

                {preset !== "sticker" && (
                  <div className="flex items-center justify-between rounded-[var(--radius-sm)] bg-[var(--bg-canvas)] px-3 py-2 text-xs">
                    <span className="inline-flex items-center gap-1.5 text-[var(--ink-secondary)]">
                      <Scissors className="h-3.5 w-3.5 text-[var(--accent-primary)]" />
                      {mattingUpgrading
                        ? "Upgrading background portrait in Web Worker (0 ms UI freeze)..."
                        : mattingEnabled
                          ? "Progressive neural bokeh cutout active (u2netp cached)"
                          : "Fast framing mode (neural cutout paused)"}
                    </span>
                    <button
                      type="button"
                      onClick={handleToggleMatting}
                      className="font-semibold text-[var(--accent-primary)] underline"
                    >
                      {mattingEnabled ? "Use framing only" : "Enable neural cutout"}
                    </button>
                  </div>
                )}

                <BeforeAfterSlider
                  beforeUrl={studio.beforeUrl}
                  afterUrl={studio.afterUrl}
                  beforeScore={studio.beforePaw}
                  isSticker={preset === "sticker"}
                  cacheHit={studio.cacheHit}
                />

                {studio.usedFallback && studio.fallbackReason && (
                  <div className="rounded-[var(--radius-sm)] bg-[var(--accent-amber-soft)] px-3 py-2 text-xs text-[var(--accent-amber)]">
                    Safe fallback active: {studio.fallbackReason}
                  </div>
                )}

                {unlocked && (
                  <DownloadPackBar
                    studioUrl={studio.afterUrl}
                    stickerUrl={studio.stickerUrl}
                    keepsakeUrl={keepsakeUrl}
                    petName={petName}
                    onGenerateSticker={handleGenerateStickerOnDemand}
                    stickerBusy={stickerBusy}
                  />
                )}
              </div>

              <div className="md:col-span-5 flex flex-col justify-between space-y-4 rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5 shadow-[var(--shadow-soft)]">
                {twinMatch && (
                  <div className="space-y-4">
                    <div className="flex items-center justify-between">
                      <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[var(--accent-teal)]">
                        <HeartHandshake className="h-4 w-4" />
                        Matched Rescue Twin
                      </span>
                      <button
                        type="button"
                        onClick={() => handleRerollTwin()}
                        className="inline-flex items-center gap-1 text-xs text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                      >
                        <RefreshCw className="h-3 w-3" />
                        Sample fair twin
                      </button>
                    </div>

                    <div className="flex items-center justify-between gap-1 rounded-[var(--radius-sm)] bg-[var(--bg-canvas)] p-1 text-[11px]">
                      {(
                        [
                          ["dynamic_deficit", "Fair Deficit"],
                          ["greedy_similarity", "Greedy Sim"],
                          ["static_risk_argmax", "Static Risk"],
                        ] as const
                      ).map(([mode, lbl]) => (
                        <button
                          key={mode}
                          type="button"
                          onClick={() => handleRerollTwin(mode)}
                          className={`flex-1 rounded px-2 py-1 font-medium ${
                            routingMode === mode
                              ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-xs"
                              : "text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                          }`}
                        >
                          {lbl}
                        </button>
                      ))}
                    </div>

                    <div className="flex items-center gap-3.5">
                      <TwinCoatAvatar
                        species={twinMatch.pet.species}
                        coatHex={twinMatch.pet.coat_hex}
                        accentHex={twinMatch.pet.accent_hex}
                        coat={twinMatch.pet.coat}
                        breed={twinMatch.pet.breed}
                        name={twinMatch.pet.name}
                        size={76}
                      />
                      <div className="min-w-0">
                        <h3 className="text-xl font-semibold text-[var(--ink-primary)]">
                          {twinMatch.pet.name}
                        </h3>
                        <p className="text-xs text-[var(--ink-secondary)]">
                          {twinMatch.pet.breed} ({twinMatch.pet.age_label}, {twinMatch.pet.state})
                        </p>
                        <div className="mt-1.5 flex flex-wrap gap-1.5 font-mono-num text-[11px]">
                          <span className="rounded bg-[var(--accent-teal-soft)] px-2 py-0.5 font-medium text-[var(--accent-teal)]">
                            {(twinMatch.visualSimilarity * 100).toFixed(0)}% visual match
                          </span>
                          <span className="rounded bg-[var(--accent-primary-soft)] px-2 py-0.5 font-medium text-[var(--accent-primary)]">
                            {(twinMatch.pet.calibrated_long_stay_risk * 100).toFixed(0)}% wait risk
                          </span>
                        </div>
                      </div>
                    </div>

                    <div className="rounded-[var(--radius-md)] bg-[var(--bg-canvas)] p-3.5 text-xs space-y-1.5">
                      <div className="font-semibold text-[var(--ink-primary)]">
                        {twinMatch.pet.milestone.label} (Goal RM {twinMatch.pet.milestone.goal_rm})
                      </div>
                      <p className="text-[var(--ink-secondary)]">{twinMatch.pet.milestone.impact_line}</p>
                      <p className="text-[11px] text-[var(--ink-muted)]">
                        Anonymized PetFinder.my holdout archetype ({twinMatch.candidatesConsidered} visual candidates). Live shelter photos connect via PetFinder.my API in production.
                      </p>
                    </div>

                    {!unlocked && (
                      <div className="space-y-2">
                        <button
                          type="button"
                          onClick={() => setCheckoutOpen(true)}
                          className="w-full whitespace-nowrap inline-flex items-center justify-center gap-2 rounded-[var(--radius-sm)] bg-[var(--accent-primary)] px-4 py-3 text-sm font-semibold text-white hover:bg-[var(--accent-primary-hover)]"
                        >
                          <Sparkles className="h-4 w-4" />
                          Unlock HD (RM 10)
                        </button>
                        <button
                          type="button"
                          disabled={storyBusy}
                          onClick={handleDownloadViralStory}
                          className="w-full whitespace-nowrap inline-flex items-center justify-center gap-2 rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-4 py-2 text-xs font-semibold text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-50"
                        >
                          <Share2 className="h-3.5 w-3.5 text-[var(--accent-teal)]" />
                          {storyBusy ? "Rendering 9:16 QR Story..." : "Share free 9:16 QR Twin Story (RM 0 CAC)"}
                        </button>
                      </div>
                    )}
                  </div>
                )}

                <div className="border-t border-[var(--border-hairline)] pt-4 space-y-2.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-[var(--ink-primary)]">Top-3 actionable photo insights</span>
                    <span className="inline-flex items-center gap-1 text-[var(--accent-teal)] font-mono-num">
                      <ShieldCheck className="h-3.5 w-3.5" />
                      {analysis.species} {(Math.max(analysis.dogProb, analysis.catProb) * 100).toFixed(0)}%
                    </span>
                  </div>
                  <ul className="space-y-2">
                    {analysis.top3Fixes.map((fx, i) => (
                      <li key={i} className="text-xs">
                        <div className="flex items-center justify-between font-medium text-[var(--ink-primary)]">
                          <span>{fx.title}</span>
                          <span className="font-mono-num text-[var(--accent-teal)]">{fx.estGain}</span>
                        </div>
                        <p className="text-[var(--ink-muted)]">{fx.detail}</p>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            </div>
          )}
        </div>
      </section>

      {analysis && analysis.ood.isPet && (
        <section className="rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-6">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="text-xl font-semibold">12-flag composition diagnostics and OOD telemetry</h2>
            <span className="font-mono-num text-xs text-[var(--ink-muted)]">
              dHash {analysis.duplicate.dhashHex} | DisMax z={analysis.ood.dismaxScore.toFixed(2)} | {analysis.backend}
            </span>
          </div>
          <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
            {analysis.flags.map((f) => (
              <div key={f.name} className="rounded-[var(--radius-sm)] bg-[var(--bg-canvas)] px-3 py-2.5">
                <div className="flex items-center justify-between text-xs font-medium">
                  <span>{f.name}</span>
                  <span className="font-mono-num text-[var(--ink-secondary)]">
                    {(f.prob * 100).toFixed(0)}%
                  </span>
                </div>
                <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-[var(--border-hairline)]">
                  <div
                    className="h-full rounded-full"
                    style={{
                      width: `${Math.round(f.prob * 100)}%`,
                      backgroundColor:
                        f.direction === "negative" && f.prob > 0.4
                          ? "var(--accent-danger)"
                          : f.direction === "positive"
                            ? "var(--accent-teal)"
                            : "var(--ink-muted)",
                    }}
                  />
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      <section
        ref={ledgerSectionRef}
        className="rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-6"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-xl font-semibold">Transparent simulated funding ledger</h2>
            <p className="text-xs text-[var(--ink-secondary)]">
              Backend mode: {ledgerBackend === "d1" ? "Cloudflare D1 Edge Ledger (Simulated, cached)" : "Browser LocalStorage Persistence (Pure Static Free-Tier Mode)"}
            </p>
          </div>
          <div className="font-mono-num text-sm font-semibold text-[var(--accent-teal)]">
            Session total: RM {totalSimRm.toFixed(2)} ({ledger.length} simulated orders)
          </div>
        </div>
        {ledger.length === 0 ? (
          <p className="mt-4 text-sm text-[var(--ink-muted)]">
            No simulated orders yet. Upload or pick a sample pet above and complete the sandbox RM 10 DuitNow checkout to see transparent fund routing logged here.
          </p>
        ) : (
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--border-hairline)] text-[var(--ink-muted)]">
                  <th className="py-2 pr-4 font-medium">Receipt ID</th>
                  <th className="py-2 pr-4 font-medium">Matched Rescue Twin</th>
                  <th className="py-2 pr-4 font-medium">Care Milestone</th>
                  <th className="py-2 pr-4 font-medium">Paid (Sim)</th>
                  <th className="py-2 pr-4 font-medium">Shelter Pool Net</th>
                  <th className="py-2 font-medium">Rail</th>
                </tr>
              </thead>
              <tbody>
                {ledger.slice(0, 8).map((row) => (
                  <tr key={row.id} className="border-b border-[var(--border-hairline)]/60">
                    <td className="py-2.5 pr-4 font-mono-num">{row.id}</td>
                    <td className="py-2.5 pr-4 font-medium">
                      {row.petName} ({row.state})
                    </td>
                    <td className="py-2.5 pr-4 text-[var(--ink-secondary)]">{row.milestoneLabel}</td>
                    <td className="py-2.5 pr-4 font-mono-num">RM {row.amountRm.toFixed(2)}</td>
                    <td className="py-2.5 pr-4 font-mono-num font-semibold text-[var(--accent-teal)]">
                      RM {row.shelterNetRm.toFixed(2)}
                    </td>
                    <td className="py-2.5 text-[var(--ink-muted)]">{row.paymentMethod}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {twinMatch && (
        <CheckoutModal
          open={checkoutOpen}
          onClose={() => setCheckoutOpen(false)}
          match={twinMatch}
          userPetName={petName}
          onUnlocked={handleUnlocked}
        />
      )}
    </div>
  );
};
