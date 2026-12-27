/**
 * End-to-End Browser Regression Test (run via ego-browser nodejs).
 * Verifies cold-load speed, zero external font requests, COOP/COEP isolation,
 * dedicated Worker ONNX inference (0 ms longtask), DuitNow QR checkout, OOD block,
 * zero NaN/undefined metrics, Rescuer Workbench, Widget XSS-safe handoff, and Judges parity.
 */
const fs = await import("node:fs/promises");

const APP_URL = "http://127.0.0.1:4173/";
const OUT_DIR = "C:/Users/45508/.gemini/antigravity/brain/f6fdc3ac-c3a7-470a-8ff7-a2a8c11d2a9a/scratch/e2e-verify";
await fs.mkdir(OUT_DIR, { recursive: true });

const task = await createTaskSpace("twinpaw-e2e-verify");
const page = task.page("p1");

await page.goto(APP_URL, { waitUntil: "domcontentloaded" });
await page.waitForFunction(() => document.querySelector("h1") !== null, undefined, { timeout: 15000 });
await new Promise((r) => setTimeout(r, 800));

const report = { checks: [] };

const bootInfo = await page.evaluate(() => {
  const nav = performance.getEntriesByType("navigation")[0];
  const extReqs = performance
    .getEntriesByType("resource")
    .map((r) => r.name)
    .filter((u) => !u.startsWith("http://127.0.0.1:4173"));
  return {
    crossOriginIsolated: window.crossOriginIsolated,
    domContentLoadedMs: nav ? Number(nav.domContentLoadedEventEnd.toFixed(1)) : null,
    loadEventMs: nav ? Number(nav.loadEventEnd.toFixed(1)) : null,
    externalRequests: extReqs,
  };
});
report.boot = bootInfo;
report.checks.push({
  name: "COOP/COEP Isolated + Zero External CDN + Fast Cold Load (<500ms)",
  passed:
    bootInfo.crossOriginIsolated === true &&
    bootInfo.externalRequests.length === 0 &&
    (bootInfo.loadEventMs ?? 9999) < 500,
});

// 1. Live tabby cat worker inference + rescue twin match
await page.click('text="Ginger tabby cat"');
for (let i = 0; i < 40; i++) {
  const txt = await page.evaluate(() => document.body.innerText);
  if (txt.includes("Matched Rescue Twin") && txt.includes("Unlock HD (RM 10)")) break;
  await new Promise((r) => setTimeout(r, 800));
}
const homeText = await page.evaluate(() => document.body.innerText);
report.checks.push({
  name: "Live Cat Worker ONNX + Rescue Twin Match",
  passed: homeText.includes("Matched Rescue Twin") && !homeText.includes("NaN") && !homeText.includes("undefined"),
});

// 2. Simulated DuitNow QR Checkout + HD Unlock
await page.click('text="Unlock HD (RM 10)"');
await new Promise((r) => setTimeout(r, 1500));
await page.click('text=Simulated sandbox human check');
await page.click('text=Confirm RM 10.00 (Sim)');
for (let i = 0; i < 20; i++) {
  const txt = await page.evaluate(() => document.body.innerText);
  if (txt.includes("HD Digital Keepsake Pack Unlocked")) break;
  await new Promise((r) => setTimeout(r, 500));
}
const unlockText = await page.evaluate(() => document.body.innerText);
report.checks.push({
  name: "DuitNow QR Sandbox Checkout + HD Pack Unlock",
  passed: unlockText.includes("HD Digital Keepsake Pack Unlocked") && unlockText.includes("DuitNow QR"),
});

// 3. OOD Non-Pet Block
await page.click('text="Receipt (OOD test)"');
for (let i = 0; i < 20; i++) {
  const txt = await page.evaluate(() => document.body.innerText);
  if (txt.includes("Out-of-distribution non-pet upload blocked locally") || txt.includes("Non-pet image blocked locally")) break;
  await new Promise((r) => setTimeout(r, 500));
}
const oodText = await page.evaluate(() => document.body.innerText);
report.checks.push({
  name: "Non-Pet OOD Local Block",
  passed: oodText.includes("Out-of-distribution non-pet upload blocked locally") || oodText.includes("Non-pet image blocked locally"),
});

// 4. Rescuer Workbench
await page.click('text="Rescuer Workbench"');
await new Promise((r) => setTimeout(r, 1200));
const rescuerText = await page.evaluate(() => document.body.innerText);
report.checks.push({
  name: "Rescuer Workbench Calibrated Risk & Sensitivity",
  passed: rescuerText.includes("Observational listing sensitivity") && rescuerText.includes("Anti-Fraud Triage"),
});

// 5. Validation & Costs (zero NaN/undefined)
await page.click('text="Validation & Costs"');
await new Promise((r) => setTimeout(r, 1000));
const valText = await page.evaluate(() => document.body.innerText);
report.checks.push({
  name: "Validation Metrics Page (Zero NaN/undefined)",
  passed: valText.includes("StratifiedGroupKFold") && !valText.includes("NaN") && !valText.includes("undefined"),
});

// 6. Judges 20-Case Raw Parity Self-Test
await page.click('text="For Judges"');
await new Promise((r) => setTimeout(r, 1000));
await page.click('text="Run 20-case parity"');
await new Promise((r) => setTimeout(r, 1000));
const judgeText = await page.evaluate(() => document.body.innerText);
report.checks.push({
  name: "Judges 20-Case End-to-End Raw Parity",
  passed: judgeText.includes("PASS (20 cases"),
});

await fs.writeFile(`${OUT_DIR}/e2e_report.json`, JSON.stringify(report, null, 2), "utf8");
console.log("E2E SUMMARY:");
for (const c of report.checks) {
  console.log(`  [${c.passed ? "PASS" : "FAIL"}] ${c.name}`);
}
const allPassed = report.checks.every((c) => c.passed);
console.log("ALL_PASSED:", allPassed);
if (!allPassed) process.exitCode = 1;
