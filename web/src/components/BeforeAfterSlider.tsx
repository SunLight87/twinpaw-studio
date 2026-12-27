import React, { useRef, useState } from "react";
import { MoveHorizontal } from "lucide-react";

interface Props {
  beforeUrl: string;
  afterUrl: string;
  beforeScore: number;
  isSticker?: boolean;
  cacheHit?: boolean;
}

export const BeforeAfterSlider: React.FC<Props> = ({
  beforeUrl,
  afterUrl,
  beforeScore,
  isSticker = false,
  cacheHit = false,
}) => {
  const [split, setSplit] = useState(56);
  const boxRef = useRef<HTMLDivElement | null>(null);
  const dragging = useRef(false);

  const updateFromClientX = (clientX: number) => {
    const rect = boxRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplit(Math.max(4, Math.min(96, pct)));
  };

  return (
    <div className="space-y-3">
      <div
        ref={boxRef}
        className={`relative w-full overflow-hidden rounded-[var(--radius-md)] border border-[var(--border-hairline)] select-none touch-none ${
          isSticker ? "aspect-square checker-bg" : "aspect-[4/5] bg-[var(--bg-subtle)]"
        }`}
        onPointerDown={(e) => {
          dragging.current = true;
          try {
            (e.currentTarget as HTMLDivElement).setPointerCapture(e.pointerId);
          } catch {
            // ignore unsupported pointer capture
          }
          updateFromClientX(e.clientX);
        }}
        onPointerMove={(e) => {
          if (dragging.current) updateFromClientX(e.clientX);
        }}
        onPointerUp={() => {
          dragging.current = false;
        }}
        onPointerCancel={() => {
          dragging.current = false;
        }}
      >
        <img
          src={afterUrl}
          alt="Studio enhanced portrait"
          className="h-full w-full object-contain pointer-events-none"
        />

        <div
          className="absolute inset-0 overflow-hidden pointer-events-none"
          style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}
        >
          <img
            src={beforeUrl}
            alt="Original uploaded pet photo"
            className="h-full w-full object-contain bg-[var(--frame-neutral)]"
          />
        </div>

        <div
          className="absolute top-0 bottom-0 w-[2px] bg-white shadow-md pointer-events-none"
          style={{ left: `${split}%` }}
        >
          <div className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 flex h-9 w-9 items-center justify-center rounded-full bg-[var(--bg-ink)] text-[var(--ink-on-dark)] shadow-md">
            <MoveHorizontal className="h-4 w-4" />
          </div>
        </div>

        <span className="absolute top-3 left-3 rounded-md bg-[var(--bg-ink)]/80 px-2.5 py-1 text-xs font-medium text-[var(--ink-on-dark)]">
          Original ({beforeScore.toFixed(1)} appeal)
        </span>
        <span className="absolute top-3 right-3 rounded-md bg-[var(--accent-teal)] px-2.5 py-1 text-xs font-medium text-white">
          {isSticker ? "Transparent Sticker" : cacheHit ? "Studio (Cached)" : "Studio Keepsake"}
        </span>
      </div>

      <div className="flex items-center gap-3">
        <span className="text-xs text-[var(--ink-muted)]">Original</span>
        <input
          type="range"
          min={4}
          max={96}
          value={Math.round(split)}
          aria-label="Compare original and studio photo"
          onChange={(e) => setSplit(Number(e.target.value))}
          className="flex-1 accent-[var(--accent-primary)]"
        />
        <span className="text-xs text-[var(--ink-muted)]">Studio</span>
      </div>
    </div>
  );
};
