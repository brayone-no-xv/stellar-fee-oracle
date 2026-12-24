# Stellar Fee Oracle (x402 + Machine Learning)

A modular **Stellar-based Web3 application** that monetizes a **Machine Learning transaction fee prediction model** on a pay-per-request basis using the **x402 HTTP payment protocol** (**\$0.01 USDC** per call, verified and settled on Stellar via OpenZeppelin Channels / x402 facilitator, and conformant with [Wasit](https://github.com/wasit-labs/wasit) `X402-01`–`X402-11`).

---

## Overview

During Stellar network congestion (surge pricing), static minimum fees (100 stroops) can cause transactions to stall, while over-bidding wastes XLM. **Stellar Fee Oracle** exposes a single paid endpoint (`POST /paid`) that predicts the next closed ledger's **P90 priority fee per operation** (`stroops`), calculates the recommended total fee in **stroops** and **XLM**, and classifies congestion (`normal`, `elevated`, `surge`).

- **Web3 Payment Layer (Node.js / Express 5):** Enforces HTTP `402 Payment Required` via `@x402/express` and `@x402/stellar` (`exact` scheme, USDC on `stellar:testnet` or `stellar:pubnet`). The seller holds **no Stellar secret key**—the facilitator verifies, settles, and sponsors network fees.
- **Strict Non-Settlement on Errors (`X402-11`):** Invalid request payloads (`400`) and ML service outages (`502`) return `4xx`/`5xx` **after** payment verification so the buyer is never charged for a refused or failed prediction.
- **ML Inference & Training Layer (Python 3.12 / FastAPI):** Trained on real Stellar Mainnet ledger telemetry collected directly from Stellar Horizon (`https://horizon.stellar.org`), using leakage-free lagged features and chronological validation.
- **Local Web3 Frontend (Node.js / Express):** Provides a browser dashboard (`http://127.0.0.1:4420`) to fetch live Stellar Mainnet ledger telemetry, inspect decoded HTTP `402` challenges, test `X402-11` refusals, preview ML predictions, and execute live signed `stellar:testnet` x402 payments.

---

## System Architecture

```text
┌───────────────────────────────────────────────┐
│  Browser UI / Web3 Client / Wasit CLI         │
│  (Local Node.js Frontend on 127.0.0.1:4420)   │
└──────────────────────┬────────────────────────┘
                       │ 1. POST /paid (no payment) -> 402 + Payment-Required
                       │ 2. POST /paid + Payment-Signature ($0.01 USDC)
                       ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Node.js x402 Seller Gateway (server.mjs + src/routes.mjs)              │
│  Port 4413 (testnet) / 4414 (mainnet)                                   │
│  • Verifies payment via OpenZeppelin Channels / x402.org facilitator    │
│  • Validates Stellar fee telemetry (400 => NOT settled, X402-11)        │
│  • Calls FastAPI ML service (502 => NOT settled)                        │
│  • Returns 200 OK => Facilitator settles $0.01 USDC to pinned.payTo     │
└──────────────────────┬──────────────────────────────┬───────────────────┘
                       │ POST /v1/predict/fee (5s)    │ Verify / Settle
                       ▼                              ▼
┌─────────────────────────────────────────┐   ┌───────────────────────────┐
│  FastAPI ML Service (127.0.0.1:8000)    │   │  x402 Facilitator         │
│  ai-services/fastapi/                   │   │  (OpenZeppelin Channels / │
│  • Loads stellar_fee_model.joblib       │   │   x402.org testnet)       │
│  • Computes lagged feature frame        │   │  -> Stellar Blockchain    │
│  • Returns stroops, XLM & congestion    │   └───────────────────────────┘
└─────────────────────────────────────────┘
```

---

## Repository Structure

```text
wasit-starter/
├── server.mjs                        # x402 Express seller entrypoint (testnet :4413, mainnet :4414)
├── wasit.config.json                 # Wasit environments, pinned payTo/USDC, valid & reject payloads
├── package.json                      # Exact-pinned Node dependencies & scripts
├── src/
│   ├── routes.mjs                    # GET /health (free) & POST /paid ($0.01 USDC Stellar Fee Oracle)
│   └── settings.mjs                  # Network, facilitator & payTo configuration validation
├── frontend/
│   ├── server.mjs                    # Local Node.js Web3 Frontend + BFF server (:4420)
│   └── public/                       # Dashboard UI (index.html, styles.css, app.js)
├── ai-services/
│   ├── requirements.txt              # Exact-pinned Python 3.12 ML, FastAPI & Jupyter dependencies
│   ├── stellar-submission.ipynb      # Refactored end-to-end ML notebook (kernel: wasit-ml-venv)
│   ├── ml/
│   │   ├── config.py                 # Canonical 12-feature schema, paths & defaults
│   │   ├── collect_horizon.py        # Async Stellar Mainnet Horizon ledger/tx telemetry collector
│   │   ├── features.py               # Leakage-free lagged feature engineering (training & serving)
│   │   ├── eda.py                    # Real dataset profiling & Spearman correlation report
│   │   └── train.py                  # Chronological split, 6-model + ensemble benchmark & export
│   ├── fastapi/
│   │   ├── main.py                   # FastAPI entrypoint with lifespan model loader
│   │   ├── core/config.py            # Environment settings (AI_SERVICE_*)
│   │   ├── schemas/fee.py            # Strict Pydantic v2 I/O contracts
│   │   ├── services/predictor.py     # Model inference, stroops->XLM conversion & congestion level
│   │   ├── routers/fee.py            # GET /health & POST /v1/predict/fee
│   │   └── models/                   # Exported stellar_fee_model.joblib & model_metadata.json
│   └── tests/test_api.py             # Pytest suite for FastAPI endpoints & validation
├── test/
│   ├── routes.test.mjs               # Offline x402 money-path & refusal tests
│   ├── frontend.test.mjs             # Offline frontend BFF & security guardrail tests
│   ├── settings.test.mjs             # Seller configuration unit tests
│   ├── server.test.mjs               # Startup refusal & secret-redaction tests
│   └── safety.test.mjs               # Repo-wide secret/64-hex scan, pinned deps & CI safety checks
└── .github/workflows/wasit.yml       # GitHub Actions Wasit conformance jobs
```

> [!IMPORTANT]
> **Keep Python virtual environments and raw CSV datasets outside this repository** (e.g., `..\wasit-ml-venv` and `..\wasit-ml-data`). `test/safety.test.mjs` recursively scans every file inside `wasit-starter/` (excluding `node_modules/` and `.git/`) and fails if any file contains a Stellar secret key shape or a 64-character hex string (such as package metadata or raw ledger hashes).

---

## API Contract

### Paid Endpoint: `POST /paid` (\$0.01 USDC via x402)

**Valid Request (`200 OK` → settled once):**
```json
{
  "operation_count": 5,
  "prior_avg_fee": 5056,
  "prior_operation_count": 513,
  "prior_successful_operation_count": 500,
  "prior_successful_transaction_count": 120,
  "prior_failed_transaction_count": 3,
  "fee_bid_buckets": {
    "bid_100": 350,
    "bid_1k_10k": 100,
    "bid_10k_20k": 30,
    "bid_20k_100k": 25,
    "bid_100k_1m": 8,
    "bid_ge_1m": 0
  }
}
```

**Response (`200 OK`):**
```json
{
  "operation_count": 5,
  "predicted_fee_per_op_stroops": 879,
  "recommended_total_fee_stroops": 4395,
  "recommended_total_fee_xlm": "0.0004395",
  "congestion_level": "elevated",
  "target_metric": "p90_fee_per_op",
  "selected_model": "extra_trees",
  "model_version": "stellar-fee-v1",
  "network": "stellar:testnet"
}
```

**Refused Request (`400 Bad Request` → verified, NOT settled, `X402-11`):**
- Missing required fields (e.g. `{"note": "missing fee prediction telemetry"}`), unknown fields, `operation_count` outside `1..100`, `prior_avg_fee < 100`, `prior_successful_operation_count > prior_operation_count`, or `sum(fee_bid_buckets) > prior_operation_count`.
- If FastAPI is unreachable or returns `5xx`, `POST /paid` returns `502 Bad Gateway` and does **not** settle.

### Free & Frontend Endpoints
| Service | Endpoint | Purpose |
| --- | --- | --- |
| x402 Seller (`:4413`) | `GET /health` | Readiness probe (`{ ok: true, network }`) |
| FastAPI ML (`:8000`) | `GET /health` | Reports loaded model version & algorithm |
| FastAPI ML (`:8000`) | `POST /v1/predict/fee` | Internal ML inference endpoint |
| Frontend BFF (`:4420`) | `GET /api/status` | Live health of Seller, FastAPI, model metadata & payer balance |
| Frontend BFF (`:4420`) | `GET /api/horizon/latest` | Live latest closed Stellar Mainnet ledger telemetry |
| Frontend BFF (`:4420`) | `POST /api/x402/challenge` | Decodes live HTTP `402` challenge from Seller |
| Frontend BFF (`:4420`) | `POST /api/x402/pay-and-predict` | Executes live signed `stellar:testnet` x402 payment + prediction |
| Frontend BFF (`:4420`) | `POST /api/ml/preview` | Direct local FastAPI prediction preview (no x402 payment) |

---

## Machine Learning Pipeline

1. **Data Collection:** `ai-services/ml/collect_horizon.py` collects numeric ledger & transaction fee-bid aggregates from `https://horizon.stellar.org` (no hashes stored) into `..\wasit-ml-data\stellar_ledgers.csv`.
2. **EDA-Driven Target Selection:** Exploratory analysis of 250 consecutive Stellar Mainnet ledgers (`66141611..66141860`, 0 gaps, 0 missing values) showed `min_fee_per_op` was constant at 100 stroops and `median_fee_per_op` stayed at 100 stroops in 95.6% of ledgers, whereas `p90_fee_per_op` exceeded base fee in **76.4%** of ledgers (`q50 = 5,056.5`, `q90 = 8,610.5`, `q99 = 32,820.0` stroops).
3. **Leakage-Free Modeling:** All 12 features are strictly lagged (`shift(1)`). Because fees span multiple orders of magnitude, models train on `log1p(p90_fee_per_op)` and invert via `expm1` floored at 100 stroops, evaluated on a chronological 80/20 split.
4. **Chronological Validation Benchmark (250 ledgers, validation `66141811..66141860`):**

| Model | Log MAE | MedAE (stroops) | MAE (stroops) | RMSE (stroops) |
| --- | ---: | ---: | ---: | ---: |
| **extra_trees (selected)** | **1.276** | 1,852.1 | **3,805.5** | **7,292.8** |
| convex_ensemble | 1.392 | 2,270.4 | 4,070.2 | 7,324.9 |
| random_forest | 1.416 | 2,163.1 | 4,294.6 | 7,660.9 |
| gradient_boosting | 1.445 | 2,457.7 | 4,452.4 | 7,649.6 |
| lightgbm | 1.451 | 2,537.7 | 4,467.2 | 7,835.9 |
| hist_gradient_boosting | 1.471 | 2,629.9 | 4,420.4 | 7,408.2 |
| naive_persistence | 1.521 | 763.5 | 5,198.0 | 9,846.8 |
| xgboost | 1.525 | 2,503.0 | 4,537.4 | 7,604.8 |

To retrain on a larger historical window (recommended for higher accuracy):
```powershell
$env:PYTHONPATH = "$PWD\ai-services"
& "..\wasit-ml-venv\Scripts\python.exe" -m ml.collect_horizon --ledgers 1000
& "..\wasit-ml-venv\Scripts\python.exe" -m ml.eda
& "..\wasit-ml-venv\Scripts\python.exe" -m ml.train
```

To run [ai-services/stellar-submission.ipynb](ai-services/stellar-submission.ipynb) in VS Code, select the registered Jupyter kernel **`Python 3.12 (wasit-ml-venv)`**.

---

## Setup & Local Development (End-to-End Guide)

Follow the steps below in order to go from a fresh clone to a fully running **FastAPI ML + x402 Seller + Web3 Frontend** stack with verified Stellar Testnet payments.

### Prerequisites
- **Node.js 22+** (verified on Node.js 24) and `npm`
- **Python 3.12** (create the virtual environment **outside** the repository at `..\wasit-ml-venv` and store raw CSVs at `..\wasit-ml-data`)
- **Git** (optional: `curl` for Linux/macOS CLI probes)
- **Two separate Stellar Testnet accounts**:
  1. **Receiver (`payTo`)**: receives `$0.01 USDC` per paid call (configured in `wasit.config.json`). Needs Testnet XLM + USDC trustline.
  2. **Payer (`STELLAR_PRIVATE_KEY`)**: signs x402 payments in Wasit CLI or the local Frontend UI. Needs Testnet XLM + USDC trustline + Testnet USDC from [faucet.circle.com](https://faucet.circle.com).

Verify your toolchain first:
```powershell
# Windows (PowerShell)
node -v
npm.cmd -v
python --version
```
```bash
# macOS / Linux (Bash)
node -v
npm -v
python3 --version
```

---

### Step 1 — Clone & Install Dependencies (Node.js + Python)

**Windows (PowerShell):**
```powershell
git clone <your-repo-url> wasit-starter
cd wasit-starter

# 1. Install exact-pinned Node.js dependencies (use npm.cmd if PowerShell blocks npm.ps1)
npm.cmd ci

# 2. Create an external Python 3.12 virtual environment (kept outside the repo for safety.test.mjs)
python -m venv ..\wasit-ml-venv
& "..\wasit-ml-venv\Scripts\python.exe" -m pip install --upgrade pip
& "..\wasit-ml-venv\Scripts\python.exe" -m pip install -r ai-services\requirements.txt

# 3. Register the Jupyter kernel for ai-services/stellar-submission.ipynb
& "..\wasit-ml-venv\Scripts\python.exe" -m ipykernel install --user --name wasit-ml-venv --display-name "Python 3.12 (wasit-ml-venv)"
```

**macOS / Linux (Bash):**
```bash
git clone <your-repo-url> wasit-starter
cd wasit-starter

# 1. Install exact-pinned Node.js dependencies
npm ci

# 2. Create an external Python 3.12 virtual environment
python3 -m venv ../wasit-ml-venv
../wasit-ml-venv/bin/python -m pip install --upgrade pip
../wasit-ml-venv/bin/python -m pip install -r ai-services/requirements.txt

# 3. Register the Jupyter kernel
../wasit-ml-venv/bin/python -m ipykernel install --user --name wasit-ml-venv --display-name "Python 3.12 (wasit-ml-venv)"
```

---

### Step 2 — Provision Stellar Testnet Accounts (Receiver & Payer)

Generate two separate Stellar Testnet keypairs, fund them with Testnet XLM via Friendbot, and add the Circle Testnet USDC trustline (`USDC` issued by `GBBD47IF6LWK7P7MDEVSCWR7DPUWV3NY3DTQEVFL4NAT4AQH3ZLLFLA5`).

1. **Generate two keypairs locally** (save the **Payer** secret securely in a password manager; never commit it to Git):
   ```powershell
   node -e "import('@stellar/stellar-sdk').then(({ Keypair }) => { for (const role of ['RECEIVER', 'PAYER']) { const kp = Keypair.random(); console.log(role, 'PUBLIC:', kp.publicKey()); console.log(role, 'SECRET:', kp.secret()); } })"
   ```

2. **Fund both accounts with Testnet XLM via Friendbot:**
   ```powershell
   # Replace <RECEIVER_PUBLIC_KEY> and <PAYER_PUBLIC_KEY> with the G... addresses from step 1
   Invoke-RestMethod "https://friendbot.stellar.org/?addr=<RECEIVER_PUBLIC_KEY>" | Out-Null
   Invoke-RestMethod "https://friendbot.stellar.org/?addr=<PAYER_PUBLIC_KEY>" | Out-Null
   ```
   ```bash
   # macOS / Linux (Bash)
   curl -fsS "https://friendbot.stellar.org/?addr=<RECEIVER_PUBLIC_KEY>" > /dev/null
   curl -fsS "https://friendbot.stellar.org/?addr=<PAYER_PUBLIC_KEY>" > /dev/null
   ```

3. **Add the Testnet USDC trustline to both accounts** using [Stellar Laboratory](https://lab.stellar.org/) (Transaction Builder → `Change Trust` → Asset `USDC`, Issuer `GBBD47IF6LWK7P7MDEVSCWR7DPUWV3NY3DTQEVFL4NAT4AQH3ZLLFLA5`, sign on Testnet) or via `@stellar/stellar-sdk`.

4. **Fund the Payer account with Testnet USDC** at [faucet.circle.com](https://faucet.circle.com) (select **Stellar** network and paste `<PAYER_PUBLIC_KEY>`).

5. **Configure the Receiver address in `wasit.config.json`:**
   Update `environments.testnet.pinned.payTo` with `<RECEIVER_PUBLIC_KEY>` (must be a valid `G...` address, different from the placeholder `GAAAA...WHF` and different from the Payer address).

6. **Verify balances on Testnet Horizon:**
   ```powershell
   Invoke-RestMethod "https://horizon-testnet.stellar.org/accounts/<PAYER_PUBLIC_KEY>" | Select-Object -ExpandProperty balances
   ```

---

### Step 3 — (Optional) Collect Fresh Data, Run EDA & Retrain the ML Model

A trained artifact (`ai-services/fastapi/models/stellar_fee_model.joblib`) and its benchmark metadata (`model_metadata.json`) are already included. To collect fresh Stellar Mainnet ledgers and retrain from scratch:

**Windows (PowerShell):**
```powershell
$env:PYTHONPATH = "$PWD\ai-services"
& "..\wasit-ml-venv\Scripts\python.exe" -m ml.collect_horizon --ledgers 250   # or --ledgers 1000
& "..\wasit-ml-venv\Scripts\python.exe" -m ml.eda
& "..\wasit-ml-venv\Scripts\python.exe" -m ml.train
```

**macOS / Linux (Bash):**
```bash
PYTHONPATH="$PWD/ai-services" ../wasit-ml-venv/bin/python -m ml.collect_horizon --ledgers 250
PYTHONPATH="$PWD/ai-services" ../wasit-ml-venv/bin/python -m ml.eda
PYTHONPATH="$PWD/ai-services" ../wasit-ml-venv/bin/python -m ml.train
```

To inspect or execute [ai-services/stellar-submission.ipynb](ai-services/stellar-submission.ipynb) in VS Code, open the notebook and select the kernel **`Python 3.12 (wasit-ml-venv)`**.

---

### Step 4 — Run All 3 Services Together (Integrated Stack)

Start the services in order using **3 separate terminals** from the repository root (`wasit-starter/`).

#### Option A — Windows (PowerShell)

**Terminal 1 — FastAPI ML Inference Service (`http://127.0.0.1:8000`):**
```powershell
& "..\wasit-ml-venv\Scripts\python.exe" -m uvicorn main:app --app-dir ai-services/fastapi --host 127.0.0.1 --port 8000
```

**Terminal 2 — Stellar x402 Seller Gateway (`http://127.0.0.1:4413`):**
```powershell
# Default: stellar:testnet with public x402.org facilitator (no API key required)
npm.cmd start

# Optional: use OpenZeppelin Channels testnet facilitator instead
# $env:OZ_API_KEY = "<your-oz-testnet-api-key>"; npm.cmd start
```

**Terminal 3 — Local Web3 Frontend + BFF (`http://127.0.0.1:4420`):**
```powershell
# Mode 1: Preview & 402 Challenge inspection only (no secret key required)
npm.cmd run start:frontend

# Mode 2: Full live stellar:testnet x402 payment mode (secret kept in shell memory only)
$env:STELLAR_PRIVATE_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'Testnet payer secret' -AsSecureString)).Password
npm.cmd run start:frontend
Remove-Item Env:STELLAR_PRIVATE_KEY
```

#### Option B — macOS / Linux (Bash)

**Terminal 1 — FastAPI ML Service (`:8000`):**
```bash
../wasit-ml-venv/bin/python -m uvicorn main:app --app-dir ai-services/fastapi --host 127.0.0.1 --port 8000
```

**Terminal 2 — Stellar x402 Seller (`:4413`):**
```bash
npm start
```

**Terminal 3 — Local Web3 Frontend (`:4420`):**
```bash
# Preview mode (no secret key)
npm run start:frontend

# OR live testnet payment mode (prompts without echoing secret)
read -rsp "Testnet payer secret: " STELLAR_PRIVATE_KEY && echo
STELLAR_PRIVATE_KEY="$STELLAR_PRIVATE_KEY" npm run start:frontend
unset STELLAR_PRIVATE_KEY
```

Open **`http://127.0.0.1:4420`** in your browser. In the dashboard you can:
1. Click **Load Live Mainnet Ledger** to pull real-time telemetry from Stellar Horizon.
2. Click **Preview ML (Free)** to test the FastAPI model directly without paying.
3. Click **Inspect 402 Challenge** to decode the Seller's live `Payment-Required` header.
4. Click **Pay \$0.01 USDC & Predict (x402)** to sign and settle a real Testnet USDC payment and inspect the Stellar Expert transaction link.
5. Click **Test X402-11 Refusal** to confirm invalid requests return HTTP `400` and are **not** settled.

---

### Step 5 — End-to-End API & Smoke-Test Commands

With all 3 services running, run these commands in a 4th terminal to verify every layer end-to-end.

**Windows (PowerShell):**
```powershell
# 1. Check health of FastAPI (:8000), x402 Seller (:4413), and Frontend BFF (:4420)
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:4413/health
Invoke-RestMethod http://127.0.0.1:4420/api/status | ConvertTo-Json -Depth 4

# 2. Fetch live Stellar Mainnet ledger telemetry via Frontend BFF
Invoke-RestMethod http://127.0.0.1:4420/api/horizon/latest | ConvertTo-Json -Depth 4

# 3. Direct ML prediction test against FastAPI (:8000)
$body = @{
  operation_count = 5
  prior_avg_fee = 5056
  prior_operation_count = 513
  prior_successful_operation_count = 500
  prior_successful_transaction_count = 120
  prior_failed_transaction_count = 3
  fee_bid_buckets = @{
    bid_100 = 350; bid_1k_10k = 100; bid_10k_20k = 30
    bid_20k_100k = 25; bid_100k_1m = 8; bid_ge_1m = 0
  }
} | ConvertTo-Json -Depth 4
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/predict/fee -ContentType "application/json" -Body $body

# 4. Probe POST /paid without payment (must return HTTP 402 + Payment-Required header)
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:4420/api/x402/challenge | ConvertTo-Json -Depth 6
```

**macOS / Linux (Bash + `curl`):**
```bash
# 1. Health checks
curl -fsS http://127.0.0.1:8000/health && echo
curl -fsS http://127.0.0.1:4413/health && echo
curl -fsS http://127.0.0.1:4420/api/status && echo

# 2. Direct FastAPI ML inference
curl -fsS -X POST http://127.0.0.1:8000/v1/predict/fee \
  -H "content-type: application/json" \
  -d '{"operation_count":5,"prior_avg_fee":5056,"prior_operation_count":513,"prior_successful_operation_count":500,"prior_successful_transaction_count":120,"prior_failed_transaction_count":3,"fee_bid_buckets":{"bid_100":350,"bid_1k_10k":100,"bid_10k_20k":30,"bid_20k_100k":25,"bid_100k_1m":8,"bid_ge_1m":0}}' && echo

# 3. Verify HTTP 402 Payment Required + Payment-Required header directly on Seller
curl -i -sS -X POST http://127.0.0.1:4413/paid -H "content-type: application/json" -d '{}'
```

---

## Testing & Wasit Conformance

### 1. Automated Offline Test Suites (No Network / No Keys Needed)

**Windows (PowerShell):**
```powershell
# Node.js suite (40 tests: routes, frontend, settings, server, safety)
node --test test/*.test.mjs

# Python FastAPI suite (4 tests: health, valid prediction, default buckets, 422 rejections)
& "..\wasit-ml-venv\Scripts\python.exe" -m pytest -v ai-services\tests\test_api.py
```

**macOS / Linux (Bash):**
```bash
npm test
../wasit-ml-venv/bin/python -m pytest -v ai-services/tests/test_api.py
```

### 2. Wasit Conformance Checks (`X402-01`–`X402-11`)

> [!IMPORTANT]
> Make sure **Terminal 1 (FastAPI `:8000`)** is running and **stop Terminal 2** (port `4413` must be free when using `--start`, because Wasit starts `npm start` itself).

**Free Read-Only Checks (`X402-01`–`X402-05`, no payment / no key):**
```powershell
# Windows (PowerShell)
npx.cmd -y @wasit-dev/cli@0.8.0 run --read-only --start
```
```bash
# macOS / Linux (Bash)
npx -y @wasit-dev/cli@0.8.0 run --read-only --start
```

**Full Paid Testnet Checks (`X402-01`–`X402-11`, settles \$0.01 test USDC and verifies `X402-11` non-settlement):**
```powershell
# Windows (PowerShell) — save proof log outside repo or clean up before running test/safety.test.mjs
$env:STELLAR_PRIVATE_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'Testnet payer secret' -AsSecureString)).Password
npx.cmd -y @wasit-dev/cli@0.8.0 run --start 2>&1 | Tee-Object ..\wasit-ml-data\testnet-run.txt
Remove-Item Env:STELLAR_PRIVATE_KEY
```
```bash
# macOS / Linux (Bash)
read -rsp "Testnet payer secret: " STELLAR_PRIVATE_KEY && echo
STELLAR_PRIVATE_KEY="$STELLAR_PRIVATE_KEY" npx -y @wasit-dev/cli@0.8.0 run --start 2>&1 | tee ../wasit-ml-data/testnet-run.txt
unset STELLAR_PRIVATE_KEY
```

---

## Mainnet & GitHub Actions CI

### Running the Seller on Stellar Mainnet (`stellar:pubnet`, Port `4414`)
1. Generate an OpenZeppelin Channels **mainnet** API key at [channels.openzeppelin.com/gen](https://channels.openzeppelin.com/gen) (a testnet key will be rejected on mainnet).
2. Set `environments.mainnet.pinned.payTo` in `wasit.config.json` to your mainnet receiving address (must hold a Circle USDC trustline).
3. Start FastAPI (`:8000`) and launch the Seller on mainnet:
   ```powershell
   # Windows (PowerShell)
   $env:X402_NETWORK = "stellar:pubnet"
   $env:OZ_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'OpenZeppelin mainnet API key' -AsSecureString)).Password
   npm.cmd start
   Remove-Item Env:OZ_API_KEY, Env:X402_NETWORK
   ```
   ```bash
   # macOS / Linux (Bash)
   read -rsp "OpenZeppelin mainnet API key: " OZ_API_KEY && echo
   X402_NETWORK=stellar:pubnet OZ_API_KEY="$OZ_API_KEY" npm start
   unset OZ_API_KEY
   ```

### GitHub Actions Workflow (`.github/workflows/wasit.yml`)
Configure these GitHub repository settings to enable automated Wasit jobs:

| Scope | Secret Name | Required For | Notes |
| --- | --- | --- | --- |
| Repository Secret | `WASIT_TESTNET_PAYER` | `testnet` job on `push` to `main` / manual `testnet-full` | Dedicated testnet-only payer secret; never exposed to PR runs |
| Repository Secret | `OZ_MAINNET_API_KEY` | `mainnet-read-only` job on `push` to `main` | OpenZeppelin mainnet key; read-only (pays nothing) |
| Environment `wasit-mainnet` | `WASIT_MAINNET_PAYER_SECRET` | Manual `workflow_dispatch` (`mainnet-paid`) | Protect environment: `main` branch only + required reviewer; keep ≤ \$10 USDC |

---

## Unified Command Reference

| Goal | Windows (PowerShell) | macOS / Linux (Bash) |
| --- | --- | --- |
| Install Node deps | `npm.cmd ci` | `npm ci` |
| Install Python deps | `& "..\wasit-ml-venv\Scripts\python.exe" -m pip install -r ai-services\requirements.txt` | `../wasit-ml-venv/bin/python -m pip install -r ai-services/requirements.txt` |
| Collect 250 ledgers | `$env:PYTHONPATH="$PWD\ai-services"; & "..\wasit-ml-venv\Scripts\python.exe" -m ml.collect_horizon --ledgers 250` | `PYTHONPATH="$PWD/ai-services" ../wasit-ml-venv/bin/python -m ml.collect_horizon --ledgers 250` |
| Run EDA | `$env:PYTHONPATH="$PWD\ai-services"; & "..\wasit-ml-venv\Scripts\python.exe" -m ml.eda` | `PYTHONPATH="$PWD/ai-services" ../wasit-ml-venv/bin/python -m ml.eda` |
| Train & export model | `$env:PYTHONPATH="$PWD\ai-services"; & "..\wasit-ml-venv\Scripts\python.exe" -m ml.train` | `PYTHONPATH="$PWD/ai-services" ../wasit-ml-venv/bin/python -m ml.train` |
| Start FastAPI (`:8000`) | `& "..\wasit-ml-venv\Scripts\python.exe" -m uvicorn main:app --app-dir ai-services/fastapi --host 127.0.0.1 --port 8000` | `../wasit-ml-venv/bin/python -m uvicorn main:app --app-dir ai-services/fastapi --host 127.0.0.1 --port 8000` |
| Start Seller (`:4413`) | `npm.cmd start` | `npm start` |
| Start Frontend (`:4420`) | `npm.cmd run start:frontend` | `npm run start:frontend` |
| Run Node tests | `node --test test/*.test.mjs` | `npm test` |
| Run Python tests | `& "..\wasit-ml-venv\Scripts\python.exe" -m pytest -v ai-services\tests\test_api.py` | `../wasit-ml-venv/bin/python -m pytest -v ai-services/tests/test_api.py` |
| Wasit read-only check | `npx.cmd -y @wasit-dev/cli@0.8.0 run --read-only --start` | `npx -y @wasit-dev/cli@0.8.0 run --read-only --start` |

---

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `npm.ps1 cannot be loaded` on Windows | PowerShell script execution policy | Use `npm.cmd` and `npx.cmd` instead of `npm` and `npx`. |
| Seller exits with code `2` (`still the template's placeholder`) | `wasit.config.json` still has `GAAAA...WHF` | Put your own receiver `G...` public key in `environments.testnet.pinned.payTo`. |
| `POST /paid` returns `502 Bad Gateway` | FastAPI ML service is not running on `:8000` | Start Terminal 1 (`uvicorn main:app ... --port 8000`) and verify `GET http://127.0.0.1:8000/health`. |
| `EADDRINUSE` on port `4413`, `8000`, or `4420` | Another process or stale seller is listening | Stop the running terminal or override via `PORT` / `FRONTEND_PORT`. Remember to stop Terminal 2 before running `wasit ... --start`. |
| `test/safety.test.mjs` fails with `has a 64-hex value` | A log file (e.g. `testnet-run.txt` with raw tx hash), raw CSV, or Python venv was saved inside the repo | Keep virtualenvs (`..\wasit-ml-venv`), datasets (`..\wasit-ml-data`), and raw CLI logs outside the repository root. |
| Frontend returns `403` on **Pay & Predict** | Seller is running on `stellar:pubnet` | Local frontend signing is strictly restricted to `stellar:testnet` for safety. |

---

## Environment Variables & Security

| Variable | Reader | Purpose |
| --- | --- | --- |
| `X402_NETWORK` | `server.mjs` | `stellar:testnet` (default) or `stellar:pubnet` |
| `OZ_API_KEY` | `server.mjs` | OpenZeppelin Channels facilitator key (required on mainnet; optional on testnet) |
| `AI_SERVICE_URL` | `src/routes.mjs`, `frontend/server.mjs` | FastAPI base URL (default `http://127.0.0.1:8000`) |
| `SELLER_URL` | `frontend/server.mjs` | x402 Seller base URL (default `http://127.0.0.1:4413`) |
| `FRONTEND_PORT` / `FRONTEND_HOST` | `frontend/server.mjs` | Frontend bind address (default `127.0.0.1:4420`) |
| `STELLAR_PRIVATE_KEY` | Wasit CLI / `frontend/server.mjs` | **Testnet-only** payer secret in shell memory; never committed, logged, or sent to browser; frontend strictly refuses signing `stellar:pubnet` |
| `DATASET_DIR` | `ai-services/ml/config.py` | External folder for raw CSV datasets (default `..\wasit-ml-data`) |

> [!WARNING]
> Never commit secret keys or use a mainnet-funded Stellar account for testnet runs. A Stellar secret key controls the same public address on both testnet and mainnet.

---

## License

MIT. See [LICENSE](LICENSE).
