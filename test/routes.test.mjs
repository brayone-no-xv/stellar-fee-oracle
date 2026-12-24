// The money path of the paid route, against a stand-in facilitator that counts what it is asked to settle.
// Offline: nothing leaves this machine, nothing is signed.
import test from "node:test";
import assert from "node:assert/strict";
import { Keypair } from "@stellar/stellar-sdk";
import { decodePaymentRequiredHeader, encodePaymentSignatureHeader } from "@x402/core/http";
import express from "express";
import { DEFAULT_AI_SERVICE_URL, LIFETIME_SECONDS, ROUTE, createRoutes } from "../src/routes.mjs";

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
  predicted_fee_per_op_stroops: 3330,
  recommended_total_fee_stroops: 16650,
  recommended_total_fee_xlm: "0.0016650",
  congestion_level: "elevated",
  target_metric: "p90_fee_per_op",
  selected_model: "extra_trees",
  model_version: "stellar-fee-v1",
};

// The tests never call a live FastAPI server over the network.
const realFetch = globalThis.fetch;
const aiMock = () => Promise.resolve(Response.json(MOCK_PREDICTION));
let aiServiceFetch = aiMock;
globalThis.fetch = (input, init) =>
  String(input).startsWith(`${DEFAULT_AI_SERVICE_URL}/v1/predict/fee`) ? aiServiceFetch(input, init) : realFetch(input, init);

const USDC = {
  "stellar:testnet": "CBIELTK6YBZJU5UP2WWQEUCYKLPU6AUNZ2BQ4WWFEIE3USCIHMXQDAMA",
  "stellar:pubnet": "CCW67TSZV3SSS2HXMBQ5JFGCKJNXKZM7UQUWUZPUTHXSTZLEO7SJMI75",
};

function standInFacilitator(network) {
  const calls = { verify: 0, settle: 0 };
  const payer = Keypair.random().publicKey();
  return {
    calls,
    async getSupported() {
      return { kinds: [{ x402Version: 2, scheme: "exact", network, extra: { areFeesSponsored: true } }], extensions: [], signers: {} };
    },
    async verify() {
      calls.verify += 1;
      return { isValid: true, payer };
    },
    async settle() {
      calls.settle += 1;
      return { success: true, transaction: "stand-in-transaction", network, payer };
    },
  };
}

async function withSeller(network, run) {
  const payTo = Keypair.random().publicKey();
  const facilitator = standInFacilitator(network);
  const app = express().use(createRoutes({ facilitatorClient: facilitator, network, payTo })); // as server.mjs does
  const server = app.listen(0, "127.0.0.1");
  await new Promise((resolve) => server.once("listening", resolve));
  const url = `http://127.0.0.1:${server.address().port}${ROUTE}`;
  try {
    await run({ url, payTo, facilitator });
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
}

async function challenge(url) {
  const response = await fetch(url, { method: "POST", headers: { "content-type": "application/json" }, body: "{}" });
  assert.equal(response.status, 402);
  return decodePaymentRequiredHeader(response.headers.get("payment-required"));
}

async function pay(url, required, body, contentType = "application/json") {
  const payload = { x402Version: 2, accepted: required.accepts[0], resource: required.resource, payload: { transaction: "AAAA" } };
  return fetch(url, {
    method: "POST",
    headers: { "content-type": contentType, "payment-signature": encodePaymentSignatureHeader(payload) },
    body,
  });
}

for (const network of ["stellar:testnet", "stellar:pubnet"]) {
  test(`${network}: the 402 asks for the configured payTo, network, USDC and lifetime`, async () => {
    await withSeller(network, async ({ url, payTo, facilitator }) => {
      const required = await challenge(url);
      assert.equal(required.accepts.length, 1);
      const [offer] = required.accepts;
      assert.equal(offer.scheme, "exact");
      assert.equal(offer.network, network);
      assert.equal(offer.payTo, payTo);
      assert.equal(offer.asset, USDC[network]);
      assert.equal(offer.amount, "100000");
      assert.equal(offer.maxTimeoutSeconds, LIFETIME_SECONDS);
      assert.deepEqual(facilitator.calls, { verify: 0, settle: 0 });
    });
  });
}

test("a valid request with a payment is answered 200 and settled once", async () => {
  await withSeller("stellar:testnet", async ({ url, facilitator }) => {
    const response = await pay(url, await challenge(url), JSON.stringify(VALID_TELEMETRY));
    assert.equal(response.status, 200);
    assert.deepEqual(await response.json(), {
      ...MOCK_PREDICTION,
      network: "stellar:testnet",
    });
    assert.deepEqual(facilitator.calls, { verify: 1, settle: 1 });
  });
});

test("when the ML prediction service fails, answers 502 and does not settle", async () => {
  await withSeller("stellar:testnet", async ({ url, facilitator }) => {
    try {
      aiServiceFetch = () => Promise.resolve(new Response(null, { status: 503 }));
      const response = await pay(url, await challenge(url), JSON.stringify(VALID_TELEMETRY));
      assert.equal(response.status, 502);
      assert.equal(facilitator.calls.verify, 1);
      assert.equal(facilitator.calls.settle, 0);
    } finally {
      aiServiceFetch = aiMock;
    }
  });
});

const refused = [
  ["the reject case (missing fee telemetry)", JSON.stringify({ note: "missing fee prediction telemetry" }), "application/json", 400],
  ["operation_count below 1", JSON.stringify({ ...VALID_TELEMETRY, operation_count: 0 }), "application/json", 400],
  ["operation_count above 100", JSON.stringify({ ...VALID_TELEMETRY, operation_count: 101 }), "application/json", 400],
  ["prior_avg_fee below base fee", JSON.stringify({ ...VALID_TELEMETRY, prior_avg_fee: 50 }), "application/json", 400],
  [
    "successful operations exceed total operations",
    JSON.stringify({ ...VALID_TELEMETRY, prior_successful_operation_count: 600 }),
    "application/json",
    400,
  ],
  [
    "fee_bid_buckets sum exceeds prior_operation_count",
    JSON.stringify({ ...VALID_TELEMETRY, fee_bid_buckets: { ...VALID_TELEMETRY.fee_bid_buckets, bid_100: 600 } }),
    "application/json",
    400,
  ],
  ["unexpected top-level field", JSON.stringify({ ...VALID_TELEMETRY, extra: true }), "application/json", 400],
  ["a body that is not JSON", "{not json", "application/json", 400],
  ["a body over 16 KB", JSON.stringify({ ...VALID_TELEMETRY, pad: "x".repeat(17 * 1024) }), "application/json", 413],
  ["a body that is not sent as JSON", "operation_count=5", "application/x-www-form-urlencoded", 400],
];
for (const [what, body, contentType, status] of refused) {
  test(`${what}: refused with ${status} after the payment is verified, and not settled`, async () => {
    await withSeller("stellar:testnet", async ({ url, facilitator }) => {
      const response = await pay(url, await challenge(url), body, contentType);
      assert.equal(response.status, status);
      assert.match(response.headers.get("content-type") ?? "", /application\/json/i);
      const answer = await response.json();
      assert.equal(typeof answer.error, "string");
      assert.ok(answer.error.length > 0);
      assert.equal(facilitator.calls.verify, 1, "the payment was verified, so X402-11 has something to watch");
      assert.equal(facilitator.calls.settle, 0, "a refused request is not settled");
    });
  });
}

test("without a payment, the paid route answers 402 and the facilitator is not asked to settle", async () => {
  await withSeller("stellar:testnet", async ({ url, facilitator }) => {
    for (const path of ["", "/", "?x=1"]) {
      const response = await fetch(url + path, { method: "POST", headers: { "content-type": "application/json" }, body: "{}" });
      assert.equal(response.status, 402, `POST ${ROUTE}${path}`);
    }
    assert.equal(facilitator.calls.settle, 0);
  });
});

test("/health is free", async () => {
  await withSeller("stellar:testnet", async ({ url }) => {
    const response = await fetch(url.replace(ROUTE, "/health"));
    assert.equal(response.status, 200);
    assert.deepEqual(await response.json(), { ok: true, network: "stellar:testnet" });
  });
});
