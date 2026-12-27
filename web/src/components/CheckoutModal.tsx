import React, { useEffect, useRef, useState } from "react";
import { CheckCircle2, Download, Lock, ShieldCheck, X } from "lucide-react";
import { computeFundSplit, recordSimulatedPledge } from "../engine/fairRouter";
import type { FundSplit, LedgerEntry, PaymentRail, RescueTwinMatch } from "../engine/types";

interface Props {
  open: boolean;
  onClose: () => void;
  match: RescueTwinMatch;
  userPetName: string;
  onUnlocked: (entry: LedgerEntry, split: FundSplit) => void;
}

export const CheckoutModal: React.FC<Props> = ({
  open,
  onClose,
  match,
  userPetName,
  onUnlocked,
}) => {
  const openedAt = useRef<number>(Date.now());
  const [paymentRail, setPaymentRail] = useState<PaymentRail>("duitnow");
  const [cardNumber, setCardNumber] = useState("4242 4242 4242 4242");
  const [addTip, setAddTip] = useState(false);
  const [humanChecked, setHumanChecked] = useState(false);
  const [honeypot, setHoneypot] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  // Reset anti-bot timer & transient state every time the modal opens
  useEffect(() => {
    if (open) {
      openedAt.current = Date.now();
      setError(null);
      setHumanChecked(false);
      setHoneypot("");
    }
  }, [open]);

  if (!open) return null;

  const baseRm = 10;
  const tipRm = addTip ? 2 : 0;
  const split = computeFundSplit(baseRm, tipRm, paymentRail);

  const handleConfirm = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    if (!humanChecked) {
      setError("Please tick the verification checkbox before unlocking.");
      return;
    }
    if (paymentRail === "card" && cardNumber.replace(/\s+/g, "") !== "4242424242424242") {
      setError("Sandbox mode only accepts test card 4242 4242 4242 4242 (no real cards).");
      return;
    }
    setSubmitting(true);
    try {
      const elapsedMs = Date.now() - openedAt.current;
      const res = await recordSimulatedPledge({
        petId: match.pet.id,
        petName: match.pet.name,
        state: match.pet.state,
        milestoneLabel: match.pet.milestone.label,
        baseRm,
        platformTipRm: tipRm,
        rail: paymentRail,
        honeypot,
        elapsedMs,
      });
      if (!res.ok || !res.entry) {
        setError(res.error || "Unable to complete simulated checkout.");
        return;
      }
      onUnlocked(res.entry, split);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="checkout-title"
    >
      <div className="w-full max-w-lg rounded-[var(--radius-lg)] bg-[var(--bg-surface)] p-6 shadow-2xl">
        <div className="flex items-start justify-between gap-4">
          <div>
            <p className="text-xs font-medium text-[var(--accent-primary)]">
              Simulated sandbox checkout (no real money charged)
            </p>
            <h2 id="checkout-title" className="mt-1 text-2xl font-semibold text-[var(--ink-primary)]">
              Digital Foster Pledge for {match.pet.name}
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close checkout"
            className="rounded-lg p-1.5 text-[var(--ink-muted)] hover:bg-[var(--bg-subtle)]"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <form onSubmit={handleConfirm} className="mt-5 space-y-4">
          <div className="rounded-[var(--radius-md)] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-4 text-sm">
            <div className="flex items-center justify-between font-medium">
              <span>HD Keepsake Pack ({userPetName || "Your Pet"})</span>
              <span className="font-mono-num">RM {baseRm.toFixed(2)} (~$2.50)</span>
            </div>
            <p className="mt-1 text-xs text-[var(--ink-secondary)]">
              Includes watermark-free Keepsake Cover, Transparent Chat Sticker PNG, and Rescue Twin Impact Card. Funds route to KYC-verified partner shelter pools &amp; direct vet care vouchers.
            </p>
            <label className="mt-3 flex cursor-pointer items-center justify-between border-t border-[var(--border-hairline)] pt-3 text-xs">
              <span className="flex items-center gap-2 text-[var(--ink-primary)]">
                <input
                  type="checkbox"
                  checked={addTip}
                  onChange={(e) => setAddTip(e.target.checked)}
                  className="h-4 w-4 accent-[var(--accent-primary)]"
                />
                Optional +RM 2.00 tip for PetFinder.my platform upkeep
              </span>
              <span className="font-mono-num text-[var(--ink-secondary)]">+RM {tipRm.toFixed(2)}</span>
            </label>
            <div className="mt-3 grid grid-cols-4 gap-2 border-t border-[var(--border-hairline)] pt-3 text-xs">
              <div>
                <div className="text-[var(--ink-muted)]">Shelter Pool</div>
                <div className="font-mono-num font-semibold text-[var(--accent-teal)]">
                  RM {split.shelterNetRm.toFixed(2)}
                </div>
              </div>
              <div>
                <div className="text-[var(--ink-muted)]">PetFinder.my</div>
                <div className="font-mono-num font-semibold">RM {split.platformNetRm.toFixed(2)}</div>
              </div>
              <div>
                <div className="text-[var(--ink-muted)]">Gateway</div>
                <div className="font-mono-num font-semibold">RM {split.gatewayFeeRm.toFixed(2)}</div>
              </div>
              <div>
                <div className="text-[var(--ink-muted)]">AI Server</div>
                <div className="font-mono-num font-semibold text-[var(--accent-teal)]">RM 0.00</div>
              </div>
            </div>
            <p className="mt-2 text-[11px] text-[var(--ink-muted)]">
              Rail fee basis: {split.gatewayRateNote}. DuitNow QR preserves the highest share on RM 10 micro-pledges.
            </p>
          </div>

          <div className="space-y-2">
            <div className="text-sm font-medium text-[var(--ink-primary)]">Simulated Malaysian payment rail</div>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
              {(
                [
                  ["duitnow", "DuitNow QR (0.5%)"],
                  ["tng", "TNG eWallet (1.5%)"],
                  ["fpx", "FPX (RM 1 flat)"],
                  ["card", "Card (3%+RM1)"],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setPaymentRail(id)}
                  className={`rounded-[var(--radius-sm)] border px-2.5 py-2 text-xs font-medium ${
                    paymentRail === id
                      ? "border-[var(--accent-primary)] bg-[var(--accent-primary-soft)] text-[var(--accent-primary)]"
                      : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)]"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
            {paymentRail === "card" && (
              <input
                type="text"
                value={cardNumber}
                onChange={(e) => setCardNumber(e.target.value)}
                aria-label="Sandbox test card number"
                className="w-full rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-2 font-mono-num text-sm"
                placeholder="4242 4242 4242 4242"
              />
            )}
          </div>

          <div className="sr-only" aria-hidden="true">
            <label htmlFor="website_hp">Leave blank</label>
            <input
              id="website_hp"
              tabIndex={-1}
              autoComplete="off"
              value={honeypot}
              onChange={(e) => setHoneypot(e.target.value)}
            />
          </div>

          <label className="flex cursor-pointer items-center gap-2.5 rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/60 px-3 py-2.5 text-xs text-[var(--ink-primary)]">
            <input
              type="checkbox"
              checked={humanChecked}
              onChange={(e) => setHumanChecked(e.target.checked)}
              className="h-4 w-4 accent-[var(--accent-teal)]"
            />
            <ShieldCheck className="h-4 w-4 text-[var(--accent-teal)] shrink-0" />
            <span>
              Simulated sandbox human check (demo 1.2s timing and honeypot; production uses server-verified Cloudflare Turnstile)
            </span>
          </label>

          {error && (
            <div className="rounded-[var(--radius-sm)] bg-[var(--accent-danger-soft)] px-3 py-2 text-xs font-medium text-[var(--accent-danger)]">
              {error}
            </div>
          )}

          <div className="flex items-center justify-between pt-2">
            <div className="flex items-center gap-1.5 text-xs text-[var(--ink-muted)]">
              <Lock className="h-3.5 w-3.5" />
              <span>Photo stays 100% on your device</span>
            </div>
            <button
              type="submit"
              disabled={submitting}
              className="inline-flex whitespace-nowrap items-center gap-2 rounded-[var(--radius-sm)] bg-[var(--accent-primary)] px-5 py-2.5 text-sm font-semibold text-white hover:bg-[var(--accent-primary-hover)] disabled:opacity-50"
            >
              {submitting ? (
                "Verifying..."
              ) : (
                <>
                  <CheckCircle2 className="h-4 w-4" />
                  Confirm RM {split.totalRm.toFixed(2)} (Sim)
                </>
              )}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};

export const DownloadPackBar: React.FC<{
  studioUrl: string;
  stickerUrl: string | null;
  keepsakeUrl: string | null;
  petName: string;
  onGenerateSticker?: () => void;
  stickerBusy?: boolean;
}> = ({ studioUrl, stickerUrl, keepsakeUrl, petName, onGenerateSticker, stickerBusy }) => {
  const slug = (petName || "pet").toLowerCase().replace(/[^a-z0-9]+/g, "-");
  return (
    <div className="rounded-[var(--radius-md)] border border-[var(--accent-teal)]/30 bg-[var(--accent-teal-soft)] p-4">
      <div className="flex items-center gap-2 text-sm font-semibold text-[var(--accent-teal)]">
        <CheckCircle2 className="h-4 w-4" />
        HD Digital Keepsake Pack Unlocked (100% locally rendered from your upload)
      </div>
      <div className="mt-3 flex flex-wrap gap-2">
        <a
          href={studioUrl}
          download={`${slug}-studio-cover.jpg`}
          className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] bg-[var(--bg-ink)] px-3 py-2 text-xs font-medium text-white hover:opacity-90"
        >
          <Download className="h-3.5 w-3.5" />
          Download Keepsake Cover
        </a>
        {stickerUrl ? (
          <a
            href={stickerUrl}
            download={`${slug}-transparent-sticker.png`}
            className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] bg-[var(--accent-teal)] px-3 py-2 text-xs font-medium text-white hover:opacity-90"
          >
            <Download className="h-3.5 w-3.5" />
            Download Transparent Sticker PNG
          </a>
        ) : (
          onGenerateSticker && (
            <button
              type="button"
              disabled={stickerBusy}
              onClick={onGenerateSticker}
              className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] bg-[var(--accent-teal)] px-3 py-2 text-xs font-medium text-white hover:opacity-90 disabled:opacity-50"
            >
              <Download className="h-3.5 w-3.5" />
              {stickerBusy ? "Cutting sticker..." : "Generate Transparent Sticker PNG"}
            </button>
          )
        )}
        {keepsakeUrl && (
          <a
            href={keepsakeUrl}
            download={`${slug}-rescue-twin-impact.png`}
            className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-2 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)]"
          >
            <Download className="h-3.5 w-3.5" />
            Download Rescue Twin Impact Card
          </a>
        )}
      </div>
    </div>
  );
};
