// Local Node.js Web3 Frontend + BFF server for the Stellar Fee Oracle (x402 + FastAPI ML).
// Uses only packages already pinned in package.json (express, @stellar/stellar-sdk, @x402/core, @x402/stellar).
//
// Security rules:
// - Never hardcodes or persists secrets. Optional STELLAR_PRIVATE_KEY is read from process.env in memory only.
// - Never sends STELLAR_PRIVATE_KEY to the browser or prints it in logs/responses.
// - Server-side x402 signing in the local UI is strictly restricted to stellar:testnet (never signs mainnet).
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import express from "express";
import { Keypair, StrKey } from "@stellar/stellar-sdk";
import {
  decodePaymentRequiredHeader,
  decodePaymentResponseHeader,
  encodePaymentSignatureHeader,
} from "@x402/core/http";
import { ExactStellarScheme, createEd25519Signer } from "@x402/stellar";
import { validateFeeRequest } from "../src/routes.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PUBLIC_DIR = path.join(__dirname, "public");
const METADATA_PATH = path.resolve(__dirname, "..", "ai-services", "fastapi", "models", "model_metadata.json");
const TESTNET_HORIZON = "https://horizon-testnet.stellar.org";
const MAINNET_HORIZON = "https://horizon.stellar.org";
const TESTNET_USDC_ISSUER = "GBBD47IF6LWK7P7MDEVSCWR7DPUWV3NY3DTQEVFL4NAT4AQH3ZLLFLA5";

function readModelMetadata() {
  try {
    return JSON.parse(fs.readFileSync(METADATA_PATH, "utf8"));
  } catch {
    return null;
  }
}

function parsePayerFromEnv(env = process.env) {
  const secret = String(env.STELLAR_PRIVATE_KEY ?? "").trim();
  if (!secret || !StrKey.isValidEd25519SecretSeed(secret)) return null;
  try {
    const kp = Keypair.fromSecret(secret);
    return { publicKey: kp.publicKey(), secret };
  } catch {
    return null;
  }
}

async function fetchJsonWithTimeout(url, options = {}, timeoutMs = 6000) {
  const response = await fetch(url, { ...options, signal: AbortSignal.timeout(timeoutMs) });
  const text = await response.text();
  let json = null;
  try {
    json = text ? JSON.parse(text) : null;
  } catch {
    json = null;
  }
  return { ok: response.ok, status: response.status, headers: response.headers, json, text };
}

async function fetchTestnetBalances(publicKey) {
  try {
    const res = await fetchJsonWithTimeout(`${TESTNET_HORIZON}/accounts/${publicKey}`, {}, 5000);
    if (!res.ok || !res.json?.balances) return { funded: false, xlm: "0", usdc: "0", hasUsdcTrustline: false };
    let xlm = "0";
    let usdc = "0";
    let hasUsdcTrustline = false;
    for (const bal of res.json.balances) {
      if (bal.asset_type === "native") xlm = bal.balance;
      if (bal.asset_code === "USDC" && bal.asset_issuer === TESTNET_USDC_ISSUER) {
        usdc = bal.balance;
        hasUsdcTrustline = true;
      }
    }
    return { funded: true, xlm, usdc, hasUsdcTrustline };
  } catch {
    return null;
  }
}

function classifyBidBucket(bidPerOp) {
  if (bidPerOp < 1_000) return "bid_100";
  if (bidPerOp < 10_000) return "bid_1k_10k";
  if (bidPerOp < 20_000) return "bid_10k_20k";
  if (bidPerOp < 100_000) return "bid_20k_100k";
  if (bidPerOp < 1_000_000) return "bid_100k_1m";
  return "bid_ge_1m";
}

function percentile(values, q) {
  if (values.length === 0) return 100;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.round(q * (sorted.length - 1))));
  return sorted[idx];
}

async function fetchLatestMainnetTelemetry() {
  const ledgersRes = await fetchJsonWithTimeout(`${MAINNET_HORIZON}/ledgers?order=desc&limit=1`, {}, 8000);
  const ledger = ledgersRes.json?._embedded?.records?.[0];
  if (!ledgersRes.ok || !ledger) {
    throw new Error("Could not fetch latest Stellar Mainnet ledger from Horizon");
  }

  const seq = Number(ledger.sequence);
  const txRes = await fetchJsonWithTimeout(
    `${MAINNET_HORIZON}/ledgers/${seq}/transactions?limit=200&include_failed=true`,
    {},
    8000,
  );
  const txs = txRes.json?._embedded?.records ?? [];

  const buckets = {
    bid_100: 0,
    bid_1k_10k: 0,
    bid_10k_20k: 0,
    bid_20k_100k: 0,
    bid_100k_1m: 0,
    bid_ge_1m: 0,
  };
  const feesPerOp = [];
  let txOpsTotal = 0;

  for (const tx of txs) {
    const ops = Math.max(1, Number(tx.operation_count || 1));
    const feeBump = tx.fee_bump_transaction;
    const effectiveOps = ops + (feeBump ? 1 : 0);
    let maxFee = Number(tx.max_fee || 0);
    if (feeBump) maxFee = Math.max(maxFee, Number(feeBump.max_fee || 0));
    txOpsTotal += ops;
    buckets[classifyBidBucket(maxFee / effectiveOps)] += ops;
    feesPerOp.push(Number(tx.fee_charged || 0) / effectiveOps);
  }

  const baseFee = Number(ledger.base_fee_in_stroops || 100);
  const p90Fee = Math.max(baseFee, Math.round(percentile(feesPerOp, 0.9)));
  const totalOps = Math.max(txOpsTotal, Number(ledger.tx_set_operation_count || ledger.operation_count || 0));
  const successfulOps = Math.min(totalOps, Number(ledger.operation_count || 0));

  return {
    ledger_sequence: seq,
    closed_at: ledger.closed_at,
    source: MAINNET_HORIZON,
    telemetry: {
      operation_count: 5,
      prior_avg_fee: p90Fee,
      prior_operation_count: totalOps,
      prior_successful_operation_count: successfulOps,
      prior_successful_transaction_count: Number(ledger.successful_transaction_count || 0),
      prior_failed_transaction_count: Number(ledger.failed_transaction_count || 0),
      fee_bid_buckets: buckets,
    },
  };
}

export function createFrontendApp({
  sellerUrl = process.env.SELLER_URL || "http://127.0.0.1:4413",
  aiServiceUrl = process.env.AI_SERVICE_URL || "http://127.0.0.1:8000",
  payer = parsePayerFromEnv(process.env),
  fetchLiveTelemetry = fetchLatestMainnetTelemetry,
  fetchBalances = fetchTestnetBalances,
} = {}) {
  const app = express();
  app.disable("x-powered-by");

  const cleanSellerUrl = sellerUrl.replace(/\/+$/, "");
  const cleanAiUrl = aiServiceUrl.replace(/\/+$/, "");

  app.use(express.static(PUBLIC_DIR));
  app.use(express.json({ limit: "32kb" }));

  // Aggregated status of local x402 Seller, FastAPI ML service, model metadata, and testnet payer (public key only).
  app.get("/api/status", async (_req, res) => {
    const [sellerHealth, aiHealth, payerBalances] = await Promise.all([
      fetchJsonWithTimeout(`${cleanSellerUrl}/health`, {}, 2500).catch(() => ({ ok: false, json: null })),
      fetchJsonWithTimeout(`${cleanAiUrl}/health`, {}, 2500).catch(() => ({ ok: false, json: null })),
      payer ? fetchBalances(payer.publicKey) : Promise.resolve(null),
    ]);

    res.json({
      seller: {
        url: cleanSellerUrl,
        ok: Boolean(sellerHealth.ok && sellerHealth.json?.ok),
        network: sellerHealth.json?.network ?? null,
      },
      aiService: {
        url: cleanAiUrl,
        ok: Boolean(aiHealth.ok && aiHealth.json?.ok),
        modelLoaded: Boolean(aiHealth.json?.model_loaded),
        modelVersion: aiHealth.json?.model_version ?? null,
        selectedModel: aiHealth.json?.selected_model ?? null,
      },
      payer: payer
        ? {
            configured: true,
            publicKey: payer.publicKey,
            balances: payerBalances,
          }
        : {
            configured: false,
            publicKey: null,
            balances: null,
          },
      modelMetadata: readModelMetadata(),
    });
  });

  // Lookup public testnet balances for any Stellar G-address (e.g., connected via Freighter browser wallet).
  app.get("/api/account/:address", async (req, res) => {
    const address = String(req.params.address ?? "").trim();
    if (!StrKey.isValidEd25519PublicKey(address)) {
      return res.status(400).json({ error: "invalid Stellar public key (G...)" });
    }
    const balances = await fetchBalances(address);
    if (!balances) {
      return res.status(502).json({ error: "could not reach Stellar testnet Horizon" });
    }
    return res.json({ address, network: "stellar:testnet", ...balances });
  });

  // Fetch latest live Stellar Mainnet ledger telemetry from Horizon to pre-fill the form.
  app.get("/api/horizon/latest", async (_req, res) => {
    try {
      const snapshot = await fetchLiveTelemetry();
      return res.json(snapshot);
    } catch (error) {
      return res.status(502).json({ error: String(error?.message || "Horizon telemetry lookup failed") });
    }
  });

  // Direct ML preview (bypasses x402 payment — useful for exploring model behavior locally).
  app.post("/api/ml/preview", async (req, res) => {
    const validated = validateFeeRequest(req.body);
    if (!validated.ok) {
      return res.status(400).json({ error: validated.error });
    }
    try {
      const upstream = await fetchJsonWithTimeout(
        `${cleanAiUrl}/v1/predict/fee`,
        {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify(validated.value),
        },
        5000,
      );
      if (!upstream.ok) {
        return res.status(upstream.status >= 400 && upstream.status < 500 ? 400 : 502).json({
          error: upstream.json?.detail || upstream.json?.error || "FastAPI ML service error",
        });
      }
      return res.json({ mode: "direct-preview", prediction: upstream.json });
    } catch {
      return res.status(502).json({ error: "FastAPI ML service is unreachable on " + cleanAiUrl });
    }
  });

  // Step 1 of x402: probe POST /paid without payment and return the decoded 402 Payment-Required challenge.
  app.post("/api/x402/challenge", async (_req, res) => {
    try {
      const probe = await fetchJsonWithTimeout(
        `${cleanSellerUrl}/paid`,
        {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: "{}",
        },
        5000,
      );
      if (probe.status !== 402) {
        return res.status(502).json({ error: `expected HTTP 402 from seller, received ${probe.status}` });
      }
      const rawHeader = probe.headers.get("payment-required");
      if (!rawHeader) {
        return res.status(502).json({ error: "seller 402 response is missing the payment-required header" });
      }
      const challenge = decodePaymentRequiredHeader(rawHeader);
      return res.json({ status: 402, challenge });
    } catch {
      return res.status(502).json({ error: "x402 Seller is unreachable on " + cleanSellerUrl });
    }
  });

  // Full x402 payment + ML inference flow on Stellar Testnet using @x402/stellar ExactStellarScheme.
  app.post("/api/x402/pay-and-predict", async (req, res) => {
    if (!payer) {
      return res.status(400).json({
        error: "STELLAR_PRIVATE_KEY is not set in the frontend server shell. Set a testnet payer secret and restart the frontend.",
      });
    }

    const testReject = Boolean(req.body?.testReject);
    let bodyToSend;
    if (testReject) {
      bodyToSend = { note: "missing fee prediction telemetry" };
    } else {
      const validated = validateFeeRequest(req.body?.telemetry ?? req.body);
      if (!validated.ok) {
        return res.status(400).json({ error: validated.error });
      }
      bodyToSend = validated.value;
    }

    const trace = [];
    try {
      // 1) Obtain 402 challenge from the x402 seller.
      const probe = await fetchJsonWithTimeout(
        `${cleanSellerUrl}/paid`,
        {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify(bodyToSend),
        },
        5000,
      );
      if (probe.status !== 402) {
        return res.status(502).json({ error: `expected HTTP 402 challenge from seller, got ${probe.status}` });
      }
      const rawRequired = probe.headers.get("payment-required");
      if (!rawRequired) {
        return res.status(502).json({ error: "seller returned 402 without a payment-required header" });
      }
      const paymentRequired = decodePaymentRequiredHeader(rawRequired);
      const accepted = paymentRequired.accepts?.[0];
      if (!accepted) {
        return res.status(502).json({ error: "seller 402 challenge listed no payment options" });
      }
      if (accepted.network !== "stellar:testnet") {
        return res.status(403).json({
          error: `local frontend signer only signs stellar:testnet challenges (seller advertised ${accepted.network})`,
        });
      }
      if (accepted.payTo === payer.publicKey) {
        return res.status(400).json({
          error: `payer (${payer.publicKey}) and seller payTo are the same account; use two separate testnet accounts`,
        });
      }
      trace.push({ step: "challenge", status: 402, offer: accepted });

      // 2) Sign Soroban USDC transfer authorization with @x402/stellar ExactStellarScheme.
      const signer = createEd25519Signer(payer.secret, accepted.network);
      const clientScheme = new ExactStellarScheme(signer);
      const signed = await clientScheme.createPaymentPayload(paymentRequired.x402Version ?? 2, accepted);
      const paymentPayload = {
        x402Version: signed.x402Version ?? paymentRequired.x402Version ?? 2,
        resource: paymentRequired.resource,
        accepted,
        payload: signed.payload,
      };
      const signatureHeader = encodePaymentSignatureHeader(paymentPayload);
      trace.push({ step: "signed", payer: payer.publicKey, network: accepted.network, amount: accepted.amount });

      // 3) Re-submit POST /paid with Payment-Signature header.
      const paidRes = await fetchJsonWithTimeout(
        `${cleanSellerUrl}/paid`,
        {
          method: "POST",
          headers: {
            "content-type": "application/json",
            "payment-signature": signatureHeader,
          },
          body: JSON.stringify(bodyToSend),
        },
        30_000,
      );

      const rawSettlement = paidRes.headers.get("payment-response");
      let settlement = null;
      if (rawSettlement) {
        try {
          settlement = decodePaymentResponseHeader(rawSettlement);
        } catch {
          settlement = null;
        }
      }

      trace.push({
        step: "response",
        status: paidRes.status,
        settled: Boolean(paidRes.ok && settlement?.success),
        transaction: settlement?.transaction ?? null,
      });

      return res.status(200).json({
        mode: testReject ? "x402-reject-test" : "x402-paid",
        httpStatus: paidRes.status,
        settled: Boolean(paidRes.ok && settlement?.success),
        settlement,
        explorerUrl: settlement?.transaction
          ? `https://stellar.expert/explorer/testnet/tx/${settlement.transaction}`
          : null,
        prediction: paidRes.ok ? paidRes.json : null,
        sellerError: paidRes.ok ? null : paidRes.json?.error || `Seller returned HTTP ${paidRes.status}`,
        trace,
      });
    } catch (error) {
      return res.status(502).json({
        error: String(error?.message || "x402 payment flow failed"),
        trace,
      });
    }
  });

  app.use((error, _req, res, _next) => {
    const status = Number.isInteger(error?.status) && error.status >= 400 && error.status < 500 ? error.status : 500;
    res.status(status).json({ error: status === 500 ? "internal frontend server error" : "bad request" });
  });

  return app;
}

const isEntrypoint = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isEntrypoint) {
  const host = String(process.env.FRONTEND_HOST ?? "").trim() || "127.0.0.1";
  const port = Number(process.env.FRONTEND_PORT || 4420);
  const sellerUrl = process.env.SELLER_URL || "http://127.0.0.1:4413";
  const aiServiceUrl = process.env.AI_SERVICE_URL || "http://127.0.0.1:8000";
  const payer = parsePayerFromEnv(process.env);
  delete process.env.STELLAR_PRIVATE_KEY;

  const app = createFrontendApp({ sellerUrl, aiServiceUrl, payer });
  app.listen(port, host, () => {
    console.log(`frontend ready on http://${host}:${port}`);
    console.log(`  x402 seller: ${sellerUrl}`);
    console.log(`  ai service:  ${aiServiceUrl}`);
    console.log(`  payer:       ${payer ? `${payer.publicKey} (testnet signer enabled)` : "not set (preview + 402 challenge mode)"}`);
  });
}

