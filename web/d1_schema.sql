-- Optional Cloudflare D1 schema for cross-session simulated pledge ledger
CREATE TABLE IF NOT EXISTS simulated_ledger (
  id TEXT PRIMARY KEY,
  timestamp TEXT NOT NULL,
  petId TEXT NOT NULL,
  petName TEXT NOT NULL,
  state TEXT NOT NULL,
  milestoneLabel TEXT NOT NULL,
  amountRm REAL NOT NULL,
  platformTipRm REAL NOT NULL,
  shelterNetRm REAL NOT NULL,
  paymentMethod TEXT NOT NULL,
  mode TEXT NOT NULL,
  botCheckPassed INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_ledger_ts ON simulated_ledger(timestamp DESC);
