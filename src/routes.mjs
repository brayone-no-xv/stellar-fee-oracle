// The seller's routes, as an Express router: one free route (/health) and one paid route (POST /paid). Kept apart
// from server.mjs so the tests can run them against a stand-in facilitator, without a network.
// server.mjs creates the Express app and mounts this router. Not named app.mjs or index.mjs: hosts such as Vercel
// take app.*, index.* and server.* (also under src/) as the entrypoint, and the entrypoint must import express.
//
// POST /paid is a Stellar Fee Oracle backed by the local/configured FastAPI ML service (AI_SERVICE_URL).
// Invalid requests answer 400 and upstream ML failures answer 502: the payment middleware has verified the payment
// by then and does NOT settle any answer >= 400 (Wasit check X402-11).
// Note: @x402/express settles every answer below 400, redirects included. Refuse with 4xx or 5xx only.
import express from "express";
import { paymentMiddlewareFromConfig } from "@x402/express";
import { ExactStellarScheme } from "@x402/stellar/exact/server";

export const PRICE = "$0.01"; // keep it low: on mainnet the run pays it with your own funds
export const LIFETIME_SECONDS = 60; // how long a signed payment stays valid (maxTimeoutSeconds); X402-11 needs 30 to 300
export const ROUTE = "/paid";
export const DEFAULT_AI_SERVICE_URL = "http://127.0.0.1:8000";

const ALLOWED_TOP_KEYS = new Set([
  "operation_count",
  "prior_avg_fee",
  "prior_operation_count",
  "prior_successful_operation_count",
  "prior_successful_transaction_count",
  "prior_failed_transaction_count",
  "fee_bid_buckets",
]);

const BUCKET_KEYS = ["bid_100", "bid_1k_10k", "bid_10k_20k", "bid_20k_100k", "bid_100k_1m", "bid_ge_1m"];
const ALLOWED_BUCKET_KEYS = new Set(BUCKET_KEYS);

function isPlainObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function isIntInRange(value, min, max) {
  return Number.isInteger(value) && value >= min && value <= max;
}

/** Validate Stellar fee telemetry input before forwarding to the ML microservice. */
export function validateFeeRequest(body) {
  if (!isPlainObject(body)) {
    return { ok: false, error: "request body must be a JSON object with Stellar fee telemetry" };
  }
  for (const key of Object.keys(body)) {
    if (!ALLOWED_TOP_KEYS.has(key)) {
      return { ok: false, error: `unexpected field: ${key}` };
    }
  }

  const {
    operation_count,
    prior_avg_fee,
    prior_operation_count,
    prior_successful_operation_count,
    prior_successful_transaction_count,
    prior_failed_transaction_count,
    fee_bid_buckets,
  } = body;

  if (!isIntInRange(operation_count, 1, 100)) {
    return { ok: false, error: "operation_count must be an integer from 1 to 100" };
  }
  if (typeof prior_avg_fee !== "number" || !Number.isFinite(prior_avg_fee) || prior_avg_fee < 100 || prior_avg_fee > 10_000_000) {
    return { ok: false, error: "prior_avg_fee must be a number from 100 to 10000000 stroops" };
  }
  if (!isIntInRange(prior_operation_count, 0, 100_000)) {
    return { ok: false, error: "prior_operation_count must be an integer from 0 to 100000" };
  }
  if (!isIntInRange(prior_successful_operation_count, 0, prior_operation_count)) {
    return { ok: false, error: "prior_successful_operation_count must be an integer from 0 to prior_operation_count" };
  }
  if (!isIntInRange(prior_successful_transaction_count, 0, 50_000)) {
    return { ok: false, error: "prior_successful_transaction_count must be an integer from 0 to 50000" };
  }
  if (!isIntInRange(prior_failed_transaction_count, 0, 50_000)) {
    return { ok: false, error: "prior_failed_transaction_count must be an integer from 0 to 50000" };
  }

  const normalizedBuckets = Object.fromEntries(BUCKET_KEYS.map((key) => [key, 0]));
  if (fee_bid_buckets !== undefined) {
    if (!isPlainObject(fee_bid_buckets)) {
      return { ok: false, error: "fee_bid_buckets must be an object" };
    }
    let bucketSum = 0;
    for (const [key, value] of Object.entries(fee_bid_buckets)) {
      if (!ALLOWED_BUCKET_KEYS.has(key)) {
        return { ok: false, error: `unexpected fee_bid_buckets key: ${key}` };
      }
      if (!isIntInRange(value, 0, 100_000)) {
        return { ok: false, error: `fee_bid_buckets.${key} must be an integer from 0 to 100000` };
      }
      normalizedBuckets[key] = value;
      bucketSum += value;
    }
    if (bucketSum > prior_operation_count) {
      return { ok: false, error: "sum of fee_bid_buckets cannot exceed prior_operation_count" };
    }
  }

  return {
    ok: true,
    value: {
      operation_count,
      prior_avg_fee,
      prior_operation_count,
      prior_successful_operation_count,
      prior_successful_transaction_count,
      prior_failed_transaction_count,
      fee_bid_buckets: normalizedBuckets,
    },
  };
}

export function createRoutes({ facilitatorClient, network, payTo, aiServiceUrl } = {}) {
  const router = express.Router();
  const baseAiUrl = String(aiServiceUrl ?? process.env.AI_SERVICE_URL ?? DEFAULT_AI_SERVICE_URL).replace(/\/+$/, "");

  // Free: Wasit waits for this address before a run (service.ready in wasit.config.json).
  router.get("/health", (_req, res) => res.json({ ok: true, network }));

  router.use(
    paymentMiddlewareFromConfig(
      {
        [`POST ${ROUTE}`]: {
          accepts: { scheme: "exact", price: PRICE, network, payTo, maxTimeoutSeconds: LIFETIME_SECONDS },
        },
      },
      facilitatorClient,
      [{ network, server: new ExactStellarScheme() }],
    ),
  );

  // Paid: Stellar Fee Oracle backed by FastAPI ML inference service.
  router.post(ROUTE, express.json({ limit: "16kb" }), async (req, res) => {
    const validated = validateFeeRequest(req.body);
    if (!validated.ok) {
      return res.status(400).json({ error: validated.error });
    }
    try {
      const upstream = await fetch(`${baseAiUrl}/v1/predict/fee`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(validated.value),
        signal: AbortSignal.timeout(5000),
      });
      if (upstream.status === 400 || upstream.status === 422) {
        return res.status(400).json({ error: "invalid fee prediction parameters" });
      }
      if (!upstream.ok) {
        return res.status(502).json({ error: "the fee prediction service did not answer" });
      }
      const prediction = await upstream.json();
      if (
        !isPlainObject(prediction) ||
        !Number.isInteger(prediction.predicted_fee_per_op_stroops) ||
        !Number.isInteger(prediction.recommended_total_fee_stroops)
      ) {
        return res.status(502).json({ error: "the fee prediction service returned an invalid response" });
      }
      return res.json({ ...prediction, network });
    } catch {
      return res.status(502).json({ error: "the fee prediction service did not answer" });
    }
  });

  // A body that is not JSON, or too large, gets a short JSON error (no stack trace). An error answer is never settled.
  router.use((error, _req, res, _next) => {
    const status = Number.isInteger(error?.status) && error.status >= 400 && error.status < 500 ? error.status : 500;
    res.status(status).json({ error: status === 500 ? "internal error" : "bad request" });
  });

  return router;
}
