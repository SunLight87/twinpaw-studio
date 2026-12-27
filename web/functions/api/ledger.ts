/**
 * Hardened Optional Cloudflare Pages Function (`/api/ledger`) backed by D1 Free Tier.
 * - Pure static hosts (no D1 binding) receive HTTP 501 so the frontend cleanly uses localStorage.
 * - GET uses per-PoP Cloudflare `caches.default` (60s TTL) + returns aggregated pet pledge counts
 *   so fairness routing can sync across devices with minimal D1 reads.
 * - POST enforces strict JSON content-type, same-origin check, 2 KB body cap, server-generated
 *   UUID & timestamp, rail-accurate server-side fund split, allowlisted amounts, and optional
 *   server-side Cloudflare Turnstile verification when `TURNSTILE_SECRET` is configured.
 */

interface D1Prepared {
  bind: (...args: unknown[]) => {
    run: () => Promise<unknown>;
    all: () => Promise<{ results: Record<string, unknown>[] }>;
  };
  all: () => Promise<{ results: Record<string, unknown>[] }>;
}

interface Env {
  DB?: { prepare: (q: string) => D1Prepared };
  TURNSTILE_SECRET?: string;
}

interface PagesContext {
  env: Env;
  request: Request;
  waitUntil: (p: Promise<unknown>) => void;
}

const VALID_RAILS = new Set(["duitnow", "tng", "fpx", "card"]);
const MAX_POST_BYTES = 2048;

function cleanText(val: unknown, maxLen: number, fallback: string): string {
  if (typeof val !== "string") return fallback;
  const cleaned = val.replace(/[\u0000-\u001F\u007F<>]/g, "").trim().slice(0, maxLen);
  return cleaned || fallback;
}

function computeServerSplit(baseRm: number, tipRm: number, rail: string) {
  const totalRm = Number((baseRm + tipRm).toFixed(2));
  let gatewayFeeRm = 0;
  let paymentMethod = "DuitNow QR (Simulated)";
  if (rail === "duitnow") {
    gatewayFeeRm = Number((totalRm * 0.005).toFixed(2));
    paymentMethod = "DuitNow QR (Simulated)";
  } else if (rail === "tng") {
    gatewayFeeRm = Number((totalRm * 0.015).toFixed(2));
    paymentMethod = "TNG eWallet (Simulated)";
  } else if (rail === "fpx") {
    gatewayFeeRm = 1.0;
    paymentMethod = "FPX Banking (Simulated)";
  } else {
    gatewayFeeRm = Number((totalRm * 0.03 + 1.0).toFixed(2));
    paymentMethod = "Test Card 4242 (Simulated)";
  }
  const shelterNetRm = Number((Math.max(0, baseRm - gatewayFeeRm) * 0.85).toFixed(2));
  return { totalRm, gatewayFeeRm, shelterNetRm, paymentMethod };
}

function getCacheKey(request: Request): Request {
  const url = new URL(request.url);
  return new Request(`${url.origin}/api/ledger`, { method: "GET" });
}

export const onRequestGet = async (context: PagesContext) => {
  if (!context.env.DB) {
    return new Response(JSON.stringify({ mode: "static_fallback", entries: [], petCounts: {} }), {
      status: 501,
      headers: { "content-type": "application/json", "cache-control": "no-store" },
    });
  }

  const cache = (caches as unknown as { default?: Cache }).default;
  const cacheKey = getCacheKey(context.request);
  if (cache) {
    const hit = await cache.match(cacheKey);
    if (hit) return hit;
  }

  const [{ results: entries }, { results: countRows }] = await Promise.all([
    context.env.DB.prepare(
      "SELECT id, timestamp, petId, petName, state, milestoneLabel, amountRm, platformTipRm, shelterNetRm, paymentMethod, mode, botCheckPassed FROM simulated_ledger ORDER BY timestamp DESC LIMIT 50"
    ).all(),
    context.env.DB.prepare(
      "SELECT petId, COUNT(*) AS cnt FROM simulated_ledger GROUP BY petId"
    ).all(),
  ]);

  const petCounts: Record<string, number> = {};
  for (const row of countRows) {
    const pid = String(row.petId || "");
    if (pid) petCounts[pid] = Number(row.cnt || 0);
  }

  const resp = new Response(JSON.stringify({ mode: "simulated_d1", entries, petCounts }), {
    status: 200,
    headers: {
      "content-type": "application/json",
      "cache-control": "public, max-age=30, s-maxage=60",
    },
  });

  if (cache) {
    context.waitUntil(cache.put(cacheKey, resp.clone()));
  }
  return resp;
};

export const onRequestPost = async (context: PagesContext) => {
  if (!context.env.DB) {
    return new Response(JSON.stringify({ error: "D1 binding not configured; use local fallback." }), {
      status: 501,
      headers: { "content-type": "application/json", "cache-control": "no-store" },
    });
  }

  // Enforce JSON Content-Type & same-origin Origin header (blocks cross-site simple POST CSRF)
  const ctype = context.request.headers.get("content-type") || "";
  if (!ctype.toLowerCase().includes("application/json")) {
    return new Response(JSON.stringify({ error: "Content-Type must be application/json." }), {
      status: 415,
      headers: { "content-type": "application/json" },
    });
  }
  const reqOrigin = context.request.headers.get("origin");
  const expectedOrigin = new URL(context.request.url).origin;
  if (reqOrigin && reqOrigin !== expectedOrigin) {
    return new Response(JSON.stringify({ error: "Cross-origin POST rejected." }), {
      status: 403,
      headers: { "content-type": "application/json" },
    });
  }

  // Enforce hard 2 KB body size cap
  const rawBody = await context.request.text();
  if (rawBody.length > MAX_POST_BYTES) {
    return new Response(JSON.stringify({ error: "Payload exceeds 2048-byte limit." }), {
      status: 413,
      headers: { "content-type": "application/json" },
    });
  }

  let body: Record<string, unknown>;
  try {
    const parsed = JSON.parse(rawBody);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new Error("Invalid JSON object");
    }
    body = parsed as Record<string, unknown>;
  } catch {
    return new Response(JSON.stringify({ error: "Malformed JSON body." }), {
      status: 400,
      headers: { "content-type": "application/json" },
    });
  }

  // Optional server-side Cloudflare Turnstile verification when configured
  if (context.env.TURNSTILE_SECRET) {
    const token = typeof body.turnstileToken === "string" ? body.turnstileToken : "";
    if (!token) {
      return new Response(JSON.stringify({ error: "Missing Turnstile verification token." }), {
        status: 403,
        headers: { "content-type": "application/json" },
      });
    }
    const verifyResp = await fetch("https://challenges.cloudflare.com/turnstile/v0/siteverify", {
      method: "POST",
      headers: { "content-type": "application/x-www-form-urlencoded" },
      body: new URLSearchParams({
        secret: context.env.TURNSTILE_SECRET,
        response: token,
      }),
    });
    const verifyData = (await verifyResp.json()) as { success?: boolean };
    if (!verifyData.success) {
      return new Response(JSON.stringify({ error: "Turnstile verification failed." }), {
        status: 403,
        headers: { "content-type": "application/json" },
      });
    }
  }

  // Strict server-side allowlist validation & recomputation
  const baseRm = Number(body.baseRm);
  const tipRm = Number(body.platformTipRm ?? 0);
  const rail = typeof body.rail === "string" && VALID_RAILS.has(body.rail) ? body.rail : "duitnow";
  if (baseRm !== 10 || (tipRm !== 0 && tipRm !== 2)) {
    return new Response(JSON.stringify({ error: "Invalid pledge amount (baseRm must be 10, tipRm 0 or 2)." }), {
      status: 400,
      headers: { "content-type": "application/json" },
    });
  }

  const petId = cleanText(body.petId, 32, "");
  if (!/^[A-Za-z0-9_-]{3,32}$/.test(petId)) {
    return new Response(JSON.stringify({ error: "Invalid petId format." }), {
      status: 400,
      headers: { "content-type": "application/json" },
    });
  }
  const petName = cleanText(body.petName, 64, "Rescue Twin");
  const state = cleanText(body.state, 48, "Selangor");
  const milestoneLabel = cleanText(body.milestoneLabel, 80, "Shelter Care Pack");

  const { totalRm, gatewayFeeRm, shelterNetRm, paymentMethod } = computeServerSplit(baseRm, tipRm, rail);
  const id = `SIM-${crypto.randomUUID().replace(/-/g, "").slice(0, 12).toUpperCase()}`;
  const timestamp = new Date().toISOString();

  await context.env.DB.prepare(
    "INSERT INTO simulated_ledger (id, timestamp, petId, petName, state, milestoneLabel, amountRm, platformTipRm, shelterNetRm, paymentMethod, mode, botCheckPassed) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
  )
    .bind(
      id,
      timestamp,
      petId,
      petName,
      state,
      milestoneLabel,
      totalRm,
      tipRm,
      shelterNetRm,
      paymentMethod,
      "simulated_d1",
      1
    )
    .run();

  const cache = (caches as unknown as { default?: Cache }).default;
  if (cache) {
    context.waitUntil(cache.delete(getCacheKey(context.request)));
  }

  return new Response(
    JSON.stringify({
      ok: true,
      mode: "simulated_d1",
      entry: {
        id,
        timestamp,
        petId,
        petName,
        state,
        milestoneLabel,
        amountRm: totalRm,
        platformTipRm: tipRm,
        gatewayFeeRm,
        shelterNetRm,
        paymentMethod,
        mode: "simulated_d1",
        botCheckPassed: true,
      },
    }),
    {
      status: 201,
      headers: { "content-type": "application/json", "cache-control": "no-store" },
    }
  );
};
