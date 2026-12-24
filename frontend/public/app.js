const $ = (id) => document.getElementById(id);

const PRESETS = {
  normal: {
    operation_count: 2,
    prior_avg_fee: 100,
    prior_operation_count: 320,
    prior_successful_operation_count: 318,
    prior_successful_transaction_count: 75,
    prior_failed_transaction_count: 1,
    fee_bid_buckets: {
      bid_100: 300,
      bid_1k_10k: 20,
      bid_10k_20k: 0,
      bid_20k_100k: 0,
      bid_100k_1m: 0,
      bid_ge_1m: 0,
    },
  },
  surge: {
    operation_count: 8,
    prior_avg_fee: 15000,
    prior_operation_count: 860,
    prior_successful_operation_count: 790,
    prior_successful_transaction_count: 180,
    prior_failed_transaction_count: 22,
    fee_bid_buckets: {
      bid_100: 120,
      bid_1k_10k: 210,
      bid_10k_20k: 250,
      bid_20k_100k: 200,
      bid_100k_1m: 70,
      bid_ge_1m: 10,
    },
  },
};

function shortAddr(addr) {
  if (!addr || addr.length < 12) return addr || "—";
  return `${addr.slice(0, 6)}...${addr.slice(-6)}`;
}

function setPill(el, text, kind) {
  el.textContent = text;
  el.className = `pill ${kind}`;
}

function readTelemetryFromForm() {
  return {
    operation_count: Number($("operation_count").value),
    prior_avg_fee: Number($("prior_avg_fee").value),
    prior_operation_count: Number($("prior_operation_count").value),
    prior_successful_operation_count: Number($("prior_successful_operation_count").value),
    prior_successful_transaction_count: Number($("prior_successful_transaction_count").value),
    prior_failed_transaction_count: Number($("prior_failed_transaction_count").value),
    fee_bid_buckets: {
      bid_100: Number($("bid_100").value),
      bid_1k_10k: Number($("bid_1k_10k").value),
      bid_10k_20k: Number($("bid_10k_20k").value),
      bid_20k_100k: Number($("bid_20k_100k").value),
      bid_100k_1m: Number($("bid_100k_1m").value),
      bid_ge_1m: Number($("bid_ge_1m").value),
    },
  };
}

function populateForm(telemetry) {
  for (const key of [
    "operation_count",
    "prior_avg_fee",
    "prior_operation_count",
    "prior_successful_operation_count",
    "prior_successful_transaction_count",
    "prior_failed_transaction_count",
  ]) {
    if (telemetry[key] !== undefined) $(key).value = telemetry[key];
  }
  const b = telemetry.fee_bid_buckets || {};
  for (const key of ["bid_100", "bid_1k_10k", "bid_10k_20k", "bid_20k_100k", "bid_100k_1m", "bid_ge_1m"]) {
    if (b[key] !== undefined) $(key).value = b[key];
  }
}

function showError(message) {
  const box = $("error-box");
  if (!message) {
    box.classList.add("hidden");
    box.textContent = "";
    return;
  }
  box.textContent = message;
  box.classList.remove("hidden");
}

function setBusy(isBusy) {
  for (const id of ["btn-pay-predict", "btn-challenge", "btn-preview", "btn-reject-test", "btn-live-horizon"]) {
    $(id).disabled = isBusy;
  }
}

function resetStepper() {
  for (const step of ["challenge", "signed", "response"]) {
    const li = document.querySelector(`#stepper li[data-step="${step}"]`);
    li.className = "";
    $(`step-${step}-text`).textContent = "Waiting";
  }
  $("explorer-link").classList.add("hidden");
}

function setStep(step, state, text) {
  const li = document.querySelector(`#stepper li[data-step="${step}"]`);
  li.className = state;
  $(`step-${step}-text`).textContent = text;
}

function renderPrediction(prediction, modeLabel) {
  $("result-mode").textContent = modeLabel;
  if (!prediction) {
    $("out-fee-op").textContent = "—";
    $("out-total-stroops").textContent = "—";
    $("out-total-xlm").textContent = "—";
    $("out-model-meta").textContent = "model: —";
    $("congestion-badge").textContent = "none";
    $("congestion-badge").className = "badge badge-neutral";
    return;
  }

  $("out-fee-op").textContent = Number(prediction.predicted_fee_per_op_stroops).toLocaleString("en-US");
  $("out-total-stroops").textContent = Number(prediction.recommended_total_fee_stroops).toLocaleString("en-US");
  $("out-total-xlm").textContent = `${prediction.recommended_total_fee_xlm} XLM`;
  $("out-model-meta").textContent = `${prediction.selected_model} · ${prediction.model_version}`;

  const level = prediction.congestion_level || "normal";
  $("congestion-badge").textContent = level;
  $("congestion-badge").className = `badge badge-${level}`;
}

function renderBenchmarks(metadata) {
  const tbody = $("benchmark-body");
  if (!metadata?.validation_metrics) {
    $("model-summary").textContent = "No model_metadata.json found yet. Run `python -m ml.train`.";
    tbody.innerHTML = '<tr><td colspan="4" class="muted">Unavailable</td></tr>';
    return;
  }

  const range = metadata.ledger_sequence_range?.join("..") ?? "—";
  $("model-summary").textContent =
    `${metadata.version} · selected: ${metadata.selected_model} · ${metadata.ledger_count} ledgers (${range}) · target: ${metadata.target_source_column}`;

  const rows = Object.entries(metadata.validation_metrics).sort((a, b) => a[1].log_mae - b[1].log_mae);
  tbody.innerHTML = rows
    .map(([name, m]) => {
      const cls = name === metadata.selected_model ? ' class="selected"' : "";
      const tag = name === metadata.selected_model ? " ★" : "";
      return `<tr${cls}>
        <td>${name}${tag}</td>
        <td>${Number(m.log_mae).toFixed(3)}</td>
        <td>${Number(m.medae).toFixed(1)}</td>
        <td>${Number(m.mae).toFixed(1)}</td>
      </tr>`;
    })
    .join("");
}

async function refreshStatus() {
  try {
    const res = await fetch("/api/status");
    const status = await res.json();

    if (status.seller.ok) {
      setPill($("pill-seller"), `x402 Seller: ${status.seller.network}`, "ok");
    } else {
      setPill($("pill-seller"), "x402 Seller: offline (:4413)", "err");
    }

    if (status.aiService.ok) {
      setPill($("pill-ai"), `FastAPI ML: ${status.aiService.selectedModel}`, "ok");
    } else {
      setPill($("pill-ai"), "FastAPI ML: offline (:8000)", "err");
    }

    if (status.payer.configured) {
      const bal = status.payer.balances;
      const usdc = bal?.hasUsdcTrustline ? `${Number(bal.usdc).toFixed(2)} USDC` : "no USDC trustline";
      setPill($("pill-payer"), `Payer: ${shortAddr(status.payer.publicKey)} (${usdc})`, bal?.hasUsdcTrustline ? "ok" : "warn");
      $("wallet-details").textContent =
        `Local testnet signer ready: ${status.payer.publicKey}` +
        (bal ? ` · XLM: ${Number(bal.xlm).toFixed(2)} · USDC: ${bal.hasUsdcTrustline ? bal.usdc : "trustline missing"}` : "");
    } else {
      setPill($("pill-payer"), "Payer: preview-only", "warn");
      $("wallet-details").textContent =
        "STELLAR_PRIVATE_KEY not set in frontend shell. You can still inspect 402 challenges and preview ML predictions; set STELLAR_PRIVATE_KEY before starting the frontend to sign live testnet payments.";
    }

    renderBenchmarks(status.modelMetadata);
  } catch (err) {
    setPill($("pill-seller"), "Status error", "err");
    $("wallet-details").textContent = `Could not reach frontend BFF: ${err.message}`;
  }
}

async function loadLiveHorizon() {
  showError("");
  setBusy(true);
  const banner = $("horizon-banner");
  banner.textContent = "Fetching latest closed Stellar Mainnet ledger from Horizon...";
  banner.classList.remove("hidden");
  try {
    const res = await fetch("/api/horizon/latest");
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Failed to fetch live ledger");
    populateForm(data.telemetry);
    banner.textContent = `Loaded live Stellar Mainnet ledger #${data.ledger_sequence} (closed ${data.closed_at})`;
  } catch (err) {
    banner.classList.add("hidden");
    showError(err.message);
  } finally {
    setBusy(false);
  }
}

async function inspectChallenge() {
  showError("");
  resetStepper();
  setBusy(true);
  try {
    const res = await fetch("/api/x402/challenge", { method: "POST" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Challenge probe failed");
    const offer = data.challenge?.accepts?.[0];
    setStep("challenge", "done", `HTTP 402 · ${offer?.network} · ${offer?.amount} stroops`);
    setStep("signed", "", "Not signed (inspection only)");
    setStep("response", "", "Not submitted");
    $("protocol-json").textContent = JSON.stringify(data, null, 2);
  } catch (err) {
    setStep("challenge", "err", "Failed");
    showError(err.message);
  } finally {
    setBusy(false);
  }
}

async function runDirectPreview() {
  showError("");
  resetStepper();
  setBusy(true);
  try {
    const telemetry = readTelemetryFromForm();
    const res = await fetch("/api/ml/preview", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(telemetry),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "ML preview failed");
    renderPrediction(data.prediction, "Direct ML Preview (free local FastAPI call, no x402 settlement)");
    setStep("challenge", "warn", "Bypassed (preview)");
    setStep("signed", "warn", "Bypassed");
    setStep("response", "done", "200 OK from FastAPI");
    $("protocol-json").textContent = JSON.stringify(data, null, 2);
  } catch (err) {
    showError(err.message);
  } finally {
    setBusy(false);
  }
}

async function runPaidFlow(testReject = false) {
  showError("");
  resetStepper();
  setBusy(true);
  setStep("challenge", "warn", "Requesting 402...");
  try {
    const payload = testReject ? { testReject: true } : { telemetry: readTelemetryFromForm() };
    const res = await fetch("/api/x402/pay-and-predict", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    $("protocol-json").textContent = JSON.stringify(data, null, 2);

    if (!res.ok) {
      setStep("challenge", "err", "Blocked");
      throw new Error(data.error || "x402 request failed");
    }

    const challengeStep = data.trace?.find((t) => t.step === "challenge");
    const signedStep = data.trace?.find((t) => t.step === "signed");
    if (challengeStep) setStep("challenge", "done", `HTTP 402 · ${challengeStep.offer?.network}`);
    if (signedStep) setStep("signed", "done", `Signed by ${shortAddr(signedStep.payer)}`);

    if (testReject) {
      renderPrediction(null, "X402-11 Refusal Test — Seller refused invalid payload without settlement");
      setStep(
        "response",
        data.httpStatus === 400 && !data.settled ? "done" : "err",
        `HTTP ${data.httpStatus} · settled: ${data.settled}`,
      );
      if (data.sellerError) showError(`Expected X402-11 refusal (${data.httpStatus}, NOT settled): ${data.sellerError}`);
    } else if (data.httpStatus === 200) {
      renderPrediction(
        data.prediction,
        data.settled ? "Paid via x402 ($0.01 USDC settled on Stellar Testnet)" : "HTTP 200 received (check settlement header)",
      );
      setStep("response", data.settled ? "done" : "warn", `HTTP 200 · settled: ${data.settled}`);
      if (data.explorerUrl) {
        const link = $("explorer-link");
        link.href = data.explorerUrl;
        link.classList.remove("hidden");
      }
      refreshStatus();
    } else {
      renderPrediction(null, `Seller returned HTTP ${data.httpStatus} (not settled)`);
      setStep("response", "err", `HTTP ${data.httpStatus} · settled: false`);
      showError(data.sellerError || `Seller refused request with HTTP ${data.httpStatus}`);
    }
  } catch (err) {
    showError(err.message);
  } finally {
    setBusy(false);
  }
}

async function checkFreighter() {
  const details = $("wallet-details");
  const api = window.freighterApi;
  if (!api || typeof api.getAddress !== "function") {
    details.textContent =
      "Freighter browser extension not detected in this tab. Local x402 signing works via STELLAR_PRIVATE_KEY in the frontend Node.js shell, or install Freighter to inspect your browser wallet balances.";
    return;
  }
  try {
    const result = await api.getAddress();
    const address = typeof result === "string" ? result : result?.address;
    if (!address) throw new Error("Freighter did not return a public key");
    const res = await fetch(`/api/account/${encodeURIComponent(address)}`);
    const bal = await res.json();
    if (!res.ok) throw new Error(bal.error || "Balance lookup failed");
    details.textContent = `Freighter connected: ${address} · Testnet XLM: ${Number(bal.xlm).toFixed(2)} · USDC: ${bal.hasUsdcTrustline ? bal.usdc : "no trustline"}`;
  } catch (err) {
    details.textContent = `Freighter check: ${err.message}`;
  }
}

$("btn-refresh").addEventListener("click", refreshStatus);
$("btn-live-horizon").addEventListener("click", loadLiveHorizon);
$("btn-preset-normal").addEventListener("click", () => {
  populateForm(PRESETS.normal);
  $("horizon-banner").classList.add("hidden");
});
$("btn-preset-surge").addEventListener("click", () => {
  populateForm(PRESETS.surge);
  $("horizon-banner").classList.add("hidden");
});
$("btn-challenge").addEventListener("click", inspectChallenge);
$("btn-preview").addEventListener("click", runDirectPreview);
$("btn-pay-predict").addEventListener("click", () => runPaidFlow(false));
$("btn-reject-test").addEventListener("click", () => runPaidFlow(true));
$("btn-freighter").addEventListener("click", checkFreighter);

refreshStatus();

