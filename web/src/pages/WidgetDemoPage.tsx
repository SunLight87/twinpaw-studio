import React, { useEffect, useState } from "react";
import { Code2, Copy, Check, ExternalLink } from "lucide-react";
import { TwinCoatAvatar } from "../components/TwinCoatAvatar";
import { loadRescueTwinIndex, type RescueTwinIndex } from "../engine/fairRouter";
import type { RescueTwinPet } from "../engine/types";

export const WidgetDemoPage: React.FC<{ onLaunchStudio: (petId: string) => void }> = ({
  onLaunchStudio,
}) => {
  const [index, setIndex] = useState<RescueTwinIndex | null>(null);
  const [selected, setSelected] = useState<RescueTwinPet | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    loadRescueTwinIndex()
      .then((idx) => {
        setIndex(idx);
        const hi = [...idx.pets].sort(
          (a, b) => b.calibrated_long_stay_risk - a.calibrated_long_stay_risk
        )[0];
        setSelected(hi ?? null);
      })
      .catch(() => {});
  }, []);

  const snippet = `<div id="twinpaw-slot" data-pet-id="${selected?.id ?? "TP-1-1001"}" data-pet-name="${selected?.name ?? "Kopi #101"}" data-risk="${Math.round((selected?.calibrated_long_stay_risk ?? 0.48) * 100)}" data-milestone="${selected?.milestone.label ?? "Spay / Neuter Micro-Fund"}"></div>\n<script src="https://twinpaw-studio-demo.pages.dev/widget/twinpaw-widget.js" defer></script>`;

  const handleCopy = () => {
    navigator.clipboard?.writeText(snippet).catch(() => {});
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div className="space-y-8">
      <div className="max-w-3xl space-y-2">
        <h1 className="text-3xl font-semibold">PetFinder.my Embeddable Plugin Demo</h1>
        <p className="text-sm text-[var(--ink-secondary)]">
          Demonstrated strictly on a local mock listing page (zero live scraping of PetFinder.my). Built with zero innerHTML interpolation (XSS-safe) and cross-origin CORP headers so any shelter portal can embed it in 1 script tag.
        </p>
      </div>

      {index && (
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs text-[var(--ink-muted)]">Preview listing:</span>
          {index.pets.slice(0, 6).map((p) => (
            <button
              key={p.id}
              type="button"
              onClick={() => setSelected(p)}
              className={`rounded-full border px-3 py-1 text-xs font-medium ${
                selected?.id === p.id
                  ? "border-[var(--accent-primary)] bg-[var(--accent-primary-soft)] text-[var(--accent-primary)]"
                  : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)]"
              }`}
            >
              {p.name} ({p.species})
            </button>
          ))}
        </div>
      )}

      {selected && (
        <div className="grid grid-cols-1 gap-6 rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-6 lg:grid-cols-12">
          <div className="lg:col-span-7 space-y-4">
            <div className="text-xs font-medium text-[var(--ink-muted)]">
              Simulated Host Listing Page (zero live requests to PetFinder.my)
            </div>
            <div className="flex items-start gap-4">
              <TwinCoatAvatar
                species={selected.species}
                coatHex={selected.coat_hex}
                accentHex={selected.accent_hex}
                coat={selected.coat}
                breed={selected.breed}
                name={selected.name}
                size={96}
              />
              <div>
                <h2 className="text-2xl font-semibold">{selected.name}</h2>
                <p className="text-sm text-[var(--ink-secondary)]">
                  {selected.breed} ({selected.coat}, {selected.age_label}, {selected.state})
                </p>
                <div className="mt-2 flex flex-wrap gap-2 text-xs">
                  <span className="rounded bg-[var(--bg-subtle)] px-2 py-0.5">
                    Vaccinated: {selected.vaccinated ? "Yes" : "Needed"}
                  </span>
                  <span className="rounded bg-[var(--bg-subtle)] px-2 py-0.5">
                    Dewormed: {selected.dewormed ? "Yes" : "Needed"}
                  </span>
                  <span className="rounded bg-[var(--bg-subtle)] px-2 py-0.5">
                    Sterilized: {selected.sterilized ? "Yes" : "Needed"}
                  </span>
                </div>
              </div>
            </div>
            <p className="text-sm text-[var(--ink-secondary)]">
              Many compassionate visitors browse adoption listings when they cannot adopt a second pet today. Clicking the embedded widget pre-binds {selected.name} directly in TwinPaw Studio via deep link.
            </p>
            <p className="text-[11px] text-[var(--ink-muted)]">{selected.source_credit}</p>
          </div>

          <div className="lg:col-span-5 flex flex-col justify-between rounded-[var(--radius-md)] border-2 border-[var(--accent-primary)]/40 bg-[var(--bg-canvas)] p-5 space-y-4">
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-[var(--accent-primary)]">TwinPaw Embedded Widget</span>
                <span className="font-mono-num text-[var(--accent-teal)]">
                  {(selected.calibrated_long_stay_risk * 100).toFixed(0)}% wait risk
                </span>
              </div>
              <h3 className="text-lg font-semibold">
                Support {selected.name} today with an RM 10 digital foster keepsake.
              </h3>
              <p className="text-xs text-[var(--ink-secondary)]">
                {selected.milestone.label}: {selected.milestone.impact_line}. Runs locally in your browser ($0 AI server cost).
              </p>
            </div>
            <button
              type="button"
              onClick={() => onLaunchStudio(selected.id)}
              className="w-full inline-flex items-center justify-center gap-2 rounded-[var(--radius-sm)] bg-[var(--accent-primary)] px-4 py-2.5 text-sm font-semibold text-white hover:bg-[var(--accent-primary-hover)]"
            >
              Open Studio for {selected.name}
              <ExternalLink className="h-4 w-4" />
            </button>
          </div>
        </div>
      )}

      <div className="rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--bg-ink)] p-5 text-[var(--ink-on-dark)]">
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-2 text-sm font-medium">
            <Code2 className="h-4 w-4 text-[var(--accent-primary-light)]" />
            Drop-in 1-line XSS-safe embed snippet (`public/widget/twinpaw-widget.js`, &lt; 3 KB)
          </div>
          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1.5 rounded bg-white/10 px-3 py-1 text-xs hover:bg-white/20"
          >
            {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
            {copied ? "Copied" : "Copy snippet"}
          </button>
        </div>
        <pre className="mt-3 overflow-x-auto rounded bg-black/35 p-3 font-mono-num text-xs text-[var(--border-hairline)]">
          {snippet}
        </pre>
      </div>
    </div>
  );
};
