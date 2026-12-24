// Offline tests for the local Node.js frontend BFF server (frontend/server.mjs).
import test from "node:test";
import assert from "node:assert/strict";
import express from "express";
import { Keypair } from "@stellar/stellar-sdk";
import { createRoutes } from "../src/routes.mjs";
import { createFrontendApp } from "../frontend/server.mjs";

const VALID_TELEMETRY = {
  operation_count: 5,
  prior_avg_fee: 5056,
  prior_operation_count: 513,
  prior_successful_operation_count: 500,
  prior_successful_transaction_count: 120,
  prior_failed_transaction_count: 3,
  fee_bid_buckets: {
    bid_100: 350,
    bid_1k_10k: 100,
    bid_10k_20k: 30,
    bid_20k_100k: 25,
    bid_100k_1m: 8,
    bid_ge_1m: 0,
  },
};

const MOCK_PREDICTION = {
  operation_count: 5,
  predicted_fee_per_op_stroops: 1200,
  recommended_total_fee_stroops: 6000,
  recommended_total_fee_xlm: "0.0006000",
  congestion_level: "elevated",
  target_metric: "p90_fee_per_op",
  selected_model: "extra_trees",
  model_version: "stellar-fee-v1",
};

async function startServer(app) {
  const server = app.listen(0, "127.0.0.1");
  await new Promise((resolve) => server.once("listening", resolve));
  return {
    url: `http://127.0.0.1:${server.address().port}`,
    close: () => new Promise((resolve) => server.close(resolve)),
  };
}

function createMockAiApp() {
  const app = express();
  app.use(express.json());
  app.get("/health", (_req, res) =>
    res.json({ ok: true, model_loaded: true, model_version: "stellar-fee-v1", selected_model: "extra_trees" }),
  );
  app.post("/v1/predict/fee", (_req, res) => res.json(MOCK_PREDICTION));
  return app;
}

function createStandInFacilitator(network) {
  return {
    async getSupported() {
      return { kinds: [{ x402Version: 2, scheme: "exact", network, extra: { areFeesSponsored: true } }], extensions: [], signers: {} };
    },
    async verify() {
      return { isValid: true, payer: Keypair.random().publicKey() };
    },
    async settle() {
      return { success: true, transaction: "mock-tx", network, payer: Keypair.random().publicKey() };
    },
  };
}

async function withStack({ network = "stellar:testnet", payer = null } = {}, run) {
  const ai = await startServer(createMockAiApp());
  const payTo = Keypair.random().publicKey();
  const sellerApp = express().use(
    createRoutes({ facilitatorClient: createStandInFacilitator(network), network, payTo, aiServiceUrl: ai.url }),
  );
  const seller = await startServer(sellerApp);
  const frontendApp = createFrontendApp({
    sellerUrl: seller.url,
    aiServiceUrl: ai.url,
    payer,
    fetchBalances: async () => ({ funded: true, xlm: "10000.0000000", usdc: "20.0000000", hasUsdcTrustline: true }),
    fetchLiveTelemetry: async () => ({
      ledger_sequence: 66141860,
      closed_at: "2026-12-23T04:40:00Z",
      source: "https://horizon.stellar.org",
      telemetry: VALID_TELEMETRY,
    }),
  });
  const frontend = await startServer(frontendApp);
  try {
    await run({ frontendUrl: frontend.url, payTo });
  } finally {
    await frontend.close();
    await seller.close();
    await ai.close();
  }
}

test("frontend serves index.html and reports live seller + AI status without leaking secret", async () => {
  const kp = Keypair.random();
  await withStack({ payer: { publicKey: kp.publicKey(), secret: kp.secret() } }, async ({ frontendUrl }) => {
    const htmlRes = await fetch(`${frontendUrl}/`);
    assert.equal(htmlRes.status, 200);
    const html = await htmlRes.text();
    assert.match(html, /Stellar Fee Oracle/);

    const statusRes = await fetch(`${frontendUrl}/api/status`);
    assert.equal(statusRes.status, 200);
    const raw = await statusRes.text();
    assert.ok(!raw.includes(kp.secret()), "secret key must never appear in /api/status");
    const status = JSON.parse(raw);
    assert.equal(status.seller.ok, true);
    assert.equal(status.seller.network, "stellar:testnet");
    assert.equal(status.aiService.ok, true);
    assert.equal(status.payer.configured, true);
    assert.equal(status.payer.publicKey, kp.publicKey());
  });
});

test("frontend decodes live x402 402 challenge from seller", async () => {
  await withStack({}, async ({ frontendUrl, payTo }) => {
    const res = await fetch(`${frontendUrl}/api/x402/challenge`, { method: "POST" });
    assert.equal(res.status, 200);
    const data = await res.json();
    assert.equal(data.status, 402);
    assert.equal(data.challenge.accepts[0].payTo, payTo);
    assert.equal(data.challenge.accepts[0].network, "stellar:testnet");
    assert.equal(data.challenge.accepts[0].amount, "100000");
  });
});

test("frontend direct ML preview validates input and returns prediction", async () => {
  await withStack({}, async ({ frontendUrl }) => {
    const okRes = await fetch(`${frontendUrl}/api/ml/preview`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(VALID_TELEMETRY),
    });
    assert.equal(okRes.status, 200);
    const okData = await okRes.json();
    assert.deepEqual(okData.prediction, MOCK_PREDICTION);

    const badRes = await fetch(`${frontendUrl}/api/ml/preview`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ note: "invalid" }),
    });
    assert.equal(badRes.status, 400);
  });
});

test("frontend refuses server-side signing for mainnet challenges and when payer is unset", async () => {
  await withStack({ payer: null }, async ({ frontendUrl }) => {
    const res = await fetch(`${frontendUrl}/api/x402/pay-and-predict`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ telemetry: VALID_TELEMETRY }),
    });
    assert.equal(res.status, 400);
  });

  const kp = Keypair.random();
  await withStack({ network: "stellar:pubnet", payer: { publicKey: kp.publicKey(), secret: kp.secret() } }, async ({ frontendUrl }) => {
    const res = await fetch(`${frontendUrl}/api/x402/pay-and-predict`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ telemetry: VALID_TELEMETRY }),
    });
    assert.equal(res.status, 403);
    const data = await res.json();
    assert.match(data.error, /stellar:testnet/);
  });
});

test("frontend /api/horizon/latest returns structured telemetry snapshot", async () => {
  await withStack({}, async ({ frontendUrl }) => {
    const res = await fetch(`${frontendUrl}/api/horizon/latest`);
    assert.equal(res.status, 200);
    const data = await res.json();
    assert.equal(data.ledger_sequence, 66141860);
    assert.equal(data.telemetry.operation_count, 5);
  });
});

