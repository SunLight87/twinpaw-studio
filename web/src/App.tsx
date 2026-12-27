import React, { Suspense, lazy, useEffect, useState } from "react";
import { PawPrint } from "lucide-react";
import { StudioHome } from "./pages/StudioHome";

const RescuerWorkbench = lazy(() =>
  import("./pages/RescuerWorkbench").then((m) => ({ default: m.RescuerWorkbench }))
);
const WidgetDemoPage = lazy(() =>
  import("./pages/WidgetDemoPage").then((m) => ({ default: m.WidgetDemoPage }))
);
const ValidationPage = lazy(() =>
  import("./pages/ValidationPage").then((m) => ({ default: m.ValidationPage }))
);
const JudgesPage = lazy(() =>
  import("./pages/JudgesPage").then((m) => ({ default: m.JudgesPage }))
);

type TabId = "studio" | "rescuer" | "widget" | "validation" | "judges";

function parseLocation(): { tab: TabId; twinId: string | null } {
  const hashRaw = window.location.hash.replace(/^#\/?/, "");
  const [hashPath, hashQuery] = hashRaw.split("?");
  const params = new URLSearchParams(hashQuery || window.location.search);
  const twinId = params.get("twin");

  const target = (hashPath || window.location.pathname.replace(/^\//, "")).toLowerCase();
  if (target.startsWith("rescuer")) return { tab: "rescuer", twinId };
  if (target.startsWith("widget")) return { tab: "widget", twinId };
  if (target.startsWith("validation")) return { tab: "validation", twinId };
  if (target.startsWith("judges")) return { tab: "judges", twinId };
  return { tab: "studio", twinId };
}

export const App: React.FC = () => {
  const initial = parseLocation();
  const [tab, setTab] = useState<TabId>(initial.tab);
  const [preselectedTwinId, setPreselectedTwinId] = useState<string | null>(initial.twinId);
  const [queuedSample, setQueuedSample] = useState<string | undefined>(undefined);

  useEffect(() => {
    const onPop = () => {
      const next = parseLocation();
      setTab(next.tab);
      if (next.twinId) setPreselectedTwinId(next.twinId);
    };
    window.addEventListener("popstate", onPop);
    window.addEventListener("hashchange", onPop);
    return () => {
      window.removeEventListener("popstate", onPop);
      window.removeEventListener("hashchange", onPop);
    };
  }, []);

  const navigate = (next: TabId, twinId?: string | null) => {
    setTab(next);
    if (twinId !== undefined) setPreselectedTwinId(twinId);
    const suffix = next === "studio" && twinId ? `?twin=${encodeURIComponent(twinId)}` : "";
    const hash = next === "studio" ? `#/${suffix}` : `#/${next}`;
    if (window.location.hash !== hash) {
      window.history.pushState(null, "", hash);
    }
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const handleJumpSample = (sampleId: string) => {
    setQueuedSample(sampleId);
    navigate("studio", null);
  };

  return (
    <div className="min-h-screen flex flex-col bg-[var(--bg-canvas)] text-[var(--ink-primary)]">
      <div className="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-4 py-2 text-center text-xs text-[var(--ink-secondary)]">
        <div className="mx-auto flex max-w-[var(--container-max)] flex-wrap items-center justify-center gap-x-5 gap-y-1">
          <span>PetFinder.my AI Fur Good Open-Source Prototype</span>
          <span>Live in-browser Worker ONNX inference ($0.00 server cost)</span>
          <span>Payments are simulated sandbox transactions</span>
        </div>
      </div>

      <header className="sticky top-0 z-30 border-b border-[var(--border-hairline)] bg-[var(--bg-canvas)]/95 backdrop-blur">
        <div className="mx-auto flex max-w-[var(--container-max)] flex-wrap items-center justify-between gap-4 px-5 py-3.5">
          <button
            type="button"
            onClick={() => navigate("studio")}
            className="inline-flex items-center gap-2.5 text-left"
          >
            <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-[var(--accent-primary)] text-white">
              <PawPrint className="h-4 w-4" />
            </span>
            <span className="font-display text-xl font-semibold tracking-tight">TwinPaw Studio</span>
          </button>

          <nav className="flex flex-wrap items-center gap-1.5 text-sm" aria-label="Primary navigation">
            {(
              [
                ["studio", "Pet Studio"],
                ["rescuer", "Rescuer Workbench"],
                ["widget", "PetFinder Plugin"],
                ["validation", "Validation & Costs"],
                ["judges", "For Judges"],
              ] as [TabId, string][]
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => navigate(id)}
                className={`rounded-full px-3.5 py-1.5 text-sm font-medium ${
                  tab === id
                    ? "bg-[var(--bg-ink)] text-[var(--ink-on-dark)]"
                    : "text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]"
                }`}
              >
                {label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="mx-auto w-full max-w-[var(--container-max)] flex-1 px-5 py-8 sm:py-10">
        {tab === "studio" && (
          <StudioHome
            initialSampleId={queuedSample}
            preselectedTwinId={preselectedTwinId}
            onClearPreselectedTwin={() => setPreselectedTwinId(null)}
          />
        )}
        <Suspense fallback={<div className="py-12 text-sm text-[var(--ink-muted)]">Loading workspace...</div>}>
          {tab === "rescuer" && <RescuerWorkbench />}
          {tab === "widget" && <WidgetDemoPage onLaunchStudio={(petId) => navigate("studio", petId)} />}
          {tab === "validation" && <ValidationPage />}
          {tab === "judges" && (
            <JudgesPage onJumpToSample={handleJumpSample} onJumpToTab={(t) => navigate(t)} />
          )}
        </Suspense>
      </main>

      <footer className="mt-14 border-t border-[var(--border-hairline)] bg-[var(--bg-surface)] py-8">
        <div className="mx-auto flex max-w-[var(--container-max)] flex-col justify-between gap-4 px-5 text-xs text-[var(--ink-muted)] sm:flex-row sm:items-center">
          <div>
            <div className="font-display text-sm font-semibold text-[var(--ink-primary)]">TwinPaw Studio</div>
            <p className="mt-1">
              MIT License for source code and CC BY 4.0 for documentation. Starter rescue statistics are derived from PetFinder.my Kaggle datasets with credit, zero raw dataset redistribution, and zero live scraping.
            </p>
          </div>
          <div className="flex flex-wrap gap-4">
            <button type="button" onClick={() => navigate("judges")} className="underline hover:text-[var(--ink-primary)]">
              Judges Guide
            </button>
            <button type="button" onClick={() => navigate("validation")} className="underline hover:text-[var(--ink-primary)]">
              Model Metrics
            </button>
            <button type="button" onClick={() => navigate("widget")} className="underline hover:text-[var(--ink-primary)]">
              Embed Plugin
            </button>
            <a href="/THIRD_PARTY_NOTICES.txt" target="_blank" rel="noopener noreferrer" className="underline hover:text-[var(--ink-primary)]">
              Notices
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
};

export default App;
