/**
 * TwinPaw Studio - Standalone 1-Line Embeddable PetFinder.my Widget (< 3 KB)
 * Zero external runtime dependencies, zero innerHTML interpolation (XSS-safe), MIT Licensed.
 * Usage:
 *   <div id="twinpaw-slot" data-pet-id="TP-1-1001" data-pet-name="Kopi #101" data-risk="48" data-milestone="Spay / Neuter Micro-Fund"></div>
 *   <script src="https://twinpaw-studio-demo.pages.dev/widget/twinpaw-widget.js" defer></script>
 */
(function initTwinPawWidget() {
  const slots = document.querySelectorAll<HTMLElement>("[id='twinpaw-slot'], [data-twinpaw-widget]");
  if (!slots.length) return;

  const CSS_TEXT = [
    ".tp-card{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#FAF7F2;border:1px solid #E5DCCF;border-radius:14px;padding:16px;color:#1C1917;max-width:340px;}",
    ".tp-top{display:flex;justify-content:space-between;font-size:11px;margin-bottom:8px;}",
    ".tp-brand{color:#C85531;font-weight:700;}",
    ".tp-risk{color:#1B6655;font-weight:600;}",
    ".tp-title{font-size:15px;font-weight:700;margin:0 0 6px;line-height:1.35;}",
    ".tp-desc{font-size:12px;color:#57534E;margin:0 0 12px;line-height:1.45;}",
    ".tp-btn{display:block;text-align:center;background:#C85531;color:#FFFFFF;text-decoration:none;font-size:13px;font-weight:600;padding:10px 14px;border-radius:8px;}",
    ".tp-btn:hover{background:#AD4423;}",
    ".tp-foot{font-size:10px;color:#78716C;margin-top:8px;}",
  ].join("");

  function safeAppUrl(raw: string | undefined, petId: string | undefined): string {
    const fallback = "https://twinpaw-studio-demo.pages.dev/";
    let base = fallback;
    if (raw) {
      try {
        const parsed = new URL(raw, fallback);
        if (parsed.protocol === "https:" || parsed.protocol === "http:") {
          base = `${parsed.origin}${parsed.pathname}`;
        }
      } catch {
        base = fallback;
      }
    }
    const cleanId = (petId || "").replace(/[^A-Za-z0-9_-]/g, "").slice(0, 32);
    return cleanId ? `${base}#/?twin=${encodeURIComponent(cleanId)}` : `${base}#/`;
  }

  slots.forEach((el) => {
    if (el.dataset.twinpawMounted === "1") return;
    el.dataset.twinpawMounted = "1";

    const petId = (el.dataset.petId || "").slice(0, 32);
    const petName = (el.dataset.petName || "a long-stay rescue pet").slice(0, 64);
    const riskNum = Number(el.dataset.risk);
    const risk = Number.isFinite(riskNum) ? String(Math.max(1, Math.min(99, Math.round(riskNum)))) : "45";
    const milestone = (el.dataset.milestone || "Shelter Care Micro-Fund").slice(0, 80);
    const href = safeAppUrl(el.dataset.appUrl, petId);

    const root = el.attachShadow ? el.attachShadow({ mode: "open" }) : el;
    const styleEl = document.createElement("style");
    styleEl.textContent = CSS_TEXT;

    const card = document.createElement("div");
    card.className = "tp-card";

    const top = document.createElement("div");
    top.className = "tp-top";
    const brand = document.createElement("span");
    brand.className = "tp-brand";
    brand.textContent = "TwinPaw Studio";
    const riskSpan = document.createElement("span");
    riskSpan.className = "tp-risk";
    riskSpan.textContent = `${risk}% wait risk`;
    top.appendChild(brand);
    top.appendChild(riskSpan);

    const title = document.createElement("p");
    title.className = "tp-title";
    title.textContent = `Support ${petName} with an RM 10 digital foster keepsake`;

    const desc = document.createElement("p");
    desc.className = "tp-desc";
    desc.textContent = `${milestone} (DuitNow QR simulated). Create your own pet's studio keepsake locally in your browser ($0 AI server cost).`;

    const btn = document.createElement("a");
    btn.className = "tp-btn";
    btn.href = href;
    btn.target = "_blank";
    btn.rel = "noopener noreferrer";
    btn.textContent = "Open Free Studio Preview";

    const foot = document.createElement("div");
    foot.className = "tp-foot";
    foot.textContent = "100% browser ONNX · Photos never leave your device";

    card.appendChild(top);
    card.appendChild(title);
    card.appendChild(desc);
    card.appendChild(btn);
    card.appendChild(foot);

    root.appendChild(styleEl);
    root.appendChild(card);
  });
})();
