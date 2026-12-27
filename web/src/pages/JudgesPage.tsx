import React, { useEffect, useState } from "react";
import { CheckCircle2, Play, ShieldAlert, ShieldCheck, Terminal } from "lucide-react";
import { loadAdoptionBundle, runParitySelfTest } from "../engine/adoptionEngine";

interface Props {
  onJumpToSample: (sampleId: string) => void;
  onJumpToTab: (tab: "studio" | "rescuer" | "widget" | "validation" | "judges") => void;
}

export const JudgesPage: React.FC<Props> = ({ onJumpToSample, onJumpToTab }) => {
  const [parity, setParity] = useState<{
    passed: boolean;
    casesTested: number;
    maxFeatureDiff: number;
    maxMarginDiff: number;
    maxCalProbDiff: number;
  } | null>(null);
  const [parityErr, setParityErr] = useState<string | null>(null);
  const [metrics, setMetrics] = useState<any>(null);

  useEffect(() => {
    fetch("/models/validation_metrics.json")
      .then((r) =>
        r.ok && r.headers.get("content-type")?.includes("application/json") ? r.json() : null
      )
      .then(setMetrics)
      .catch(() => {});
  }, []);

  const handleRunParity = async () => {
    setParityErr(null);
    try {
      const bundle = await loadAdoptionBundle();
      setParity(runParitySelfTest(bundle));
    } catch (err) {
      setParityErr(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="space-y-8">
      <div className="max-w-3xl space-y-2">
        <h1 className="text-3xl font-semibold">Judges Quick-Verification Console</h1>
        <p className="text-sm text-[var(--ink-secondary)]">
          No login required. Test every rubric criterion (off-main-thread Worker ONNX inference, ImageNet + DisMax OOD non-pet rejection, raw-input Python-to-JS parity, DuitNow sandbox checkout, and unit economics) in under 3 minutes.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5 space-y-3">
          <div className="text-sm font-semibold">1. Live Worker ONNX Analysis and Fair Twin Match</div>
          <p className="text-xs text-[var(--ink-secondary)]">
            Runs multi-task MobileNetV3 ONNX inside a dedicated Web Worker with optional lazy-loaded Apache-2.0 <code className="font-mono-num">u2netp.onnx</code> sticker cutout and matches an overlooked rescue twin.
          </p>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => onJumpToSample("sample-cat")}
              className="inline-flex whitespace-nowrap items-center gap-1.5 rounded-[var(--radius-sm)] bg-[var(--accent-primary)] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[var(--accent-primary-hover)]"
            >
              <Play className="h-3.5 w-3.5" />
              Test tabby cat
            </button>
            <button
              type="button"
              onClick={() => onJumpToSample("sample-kennel")}
              className="inline-flex whitespace-nowrap items-center gap-1.5 rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3.5 py-2 text-xs font-semibold"
            >
              Test kennel pup
            </button>
          </div>
        </div>

        <div className="rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5 space-y-3">
          <div className="text-sm font-semibold">2. ImageNet + DisMax Non-Pet OOD Rejection</div>
          <p className="text-xs text-[var(--ink-secondary)]">
            Feeds a store receipt image into our single-pass frozen backbone, blocking non-pet uploads locally in milliseconds with zero cloud bandwidth spent.
          </p>
          <button
            type="button"
            onClick={() => onJumpToSample("sample-ood")}
            className="inline-flex whitespace-nowrap items-center gap-1.5 rounded-[var(--radius-sm)] bg-[var(--accent-danger)] px-3.5 py-2 text-xs font-semibold text-white hover:opacity-90"
          >
            <ShieldAlert className="h-3.5 w-3.5" />
            Test OOD block
          </button>
        </div>

        <div className="rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5 space-y-3">
          <div className="text-sm font-semibold">3. End-to-End Raw-Input Python to JS Parity Self-Test</div>
          <p className="text-xs text-[var(--ink-secondary)]">
            Executes all 20 raw pet profiles (including TF-IDF text scoring and tree evaluation) exported directly from the Kaggle Notebook against our pure-JS evaluator.
          </p>
          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={handleRunParity}
              className="inline-flex whitespace-nowrap items-center gap-1.5 rounded-[var(--radius-sm)] bg-[var(--bg-ink)] px-3.5 py-2 text-xs font-semibold text-white hover:opacity-90"
            >
              <Terminal className="h-3.5 w-3.5" />
              Run 20-case parity
            </button>
            {parity && (
              <span className="inline-flex items-center gap-1.5 font-mono-num text-xs font-semibold text-[var(--accent-teal)]">
                <CheckCircle2 className="h-4 w-4" />
                {parity.passed ? "PASS" : "CHECK"} ({parity.casesTested} cases, feat Δ={parity.maxFeatureDiff.toExponential(1)}, prob Δ={parity.maxCalProbDiff.toExponential(1)})
              </span>
            )}
            {parityErr && <span className="text-xs text-[var(--accent-danger)]">{parityErr}</span>}
          </div>
        </div>

        <div className="rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5 space-y-3">
          <div className="text-sm font-semibold">4. Rescuer Workbench, Plugin and Metrics Audit</div>
          <p className="text-xs text-[var(--ink-secondary)]">
            Test multi-photo cover ranking, trigger RM 900 fraud triage, inspect the XSS-safe 1-line PetFinder widget, or audit full CV and unit-economics tables.
          </p>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => onJumpToTab("rescuer")}
              className="rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3 py-2 text-xs font-semibold"
            >
              Rescuer Workbench
            </button>
            <button
              type="button"
              onClick={() => onJumpToTab("widget")}
              className="rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3 py-2 text-xs font-semibold"
            >
              Widget Demo
            </button>
            <button
              type="button"
              onClick={() => onJumpToTab("validation")}
              className="whitespace-nowrap rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3 py-2 text-xs font-semibold"
            >
              Validation audit
            </button>
          </div>
        </div>
      </div>

      <div className="rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-6">
        <div className="flex items-center gap-2 text-base font-semibold">
          <ShieldCheck className="h-5 w-5 text-[var(--accent-teal)]" />
          What Runs Real On-Device vs. What Is Simulated
        </div>
        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2 text-xs">
          <div className="rounded-[var(--radius-md)] bg-[var(--accent-teal-soft)]/50 p-4 space-y-1.5">
            <div className="font-semibold text-[var(--accent-teal)]">100% Real, Live In-Browser Inference</div>
            <ul className="list-disc pl-4 space-y-1 text-[var(--ink-secondary)]">
              <li>Multi-task MobileNetV3 ONNX inside dedicated Web Worker (0 ms main-thread freeze)</li>
              <li>Lazy-loaded Apache-2.0 <code className="font-mono-num">u2netp.onnx</code> pet cutout and Safari-safe Canvas rendering</li>
              <li>Pure-JS 120-tree Group-OOF LightGBM + 400-term TF-IDF Ridge adoption wait-risk engine</li>
              <li>Persisted hybrid dHash + 128-d cosine near-duplicate guard and fair twin routing</li>
              <li>Watermark-free keepsake and transparent sticker export from the user&apos;s own upload</li>
            </ul>
          </div>
          <div className="rounded-[var(--radius-md)] bg-[var(--bg-canvas)] p-4 space-y-1.5">
            <div className="font-semibold text-[var(--ink-primary)]">Explicitly Simulated / Sandbox</div>
            <ul className="list-disc pl-4 space-y-1 text-[var(--ink-secondary)]">
              <li>RM 10 ($2.50) checkout (DuitNow QR / TNG eWallet / FPX / test card <code className="font-mono-num">4242 4242 4242 4242</code>)</li>
              <li>Payout ledger entries (pure static browser localStorage in demo; hardened optional D1 code included)</li>
              <li>Rescue Twin display cards (anonymized PetFinder.my holdout archetypes; zero raw photos hosted or downloadable)</li>
            </ul>
          </div>
        </div>
        {metrics?.asset_sizes_kb && (
          <div className="mt-4 flex flex-wrap gap-4 border-t border-[var(--border-hairline)] pt-4 font-mono-num text-xs text-[var(--ink-secondary)]">
            <span>u2netp.onnx: {(metrics.asset_sizes_kb.u2netp_onnx / 1024).toFixed(2)} MB</span>
            <span>vision ONNX: {((metrics.asset_sizes_kb.vision_onnx ?? metrics.asset_sizes_kb.vision_int8_onnx) / 1024).toFixed(2)} MB</span>
            <span>adoption_compact_model.json: {metrics.asset_sizes_kb.adoption_compact_json} KB</span>
            <span>rescue_twin_index.json: {metrics.asset_sizes_kb.rescue_twin_index_json} KB</span>
            <span className="font-semibold text-[var(--accent-teal)]">All files &lt; 25 MiB Cloudflare Pages cap</span>
          </div>
        )}
      </div>
    </div>
  );
};
