# AI Medicine Supply Intelligence Platform

![CI](https://github.com/Harshikakathi18/medicine-supply-intelligence/actions/workflows/ci.yml/badge.svg)

Predict medicine stockouts **before they happen**, rescue stock that is about to expire, and move surplus to the facilities that need it, with a human approving every transfer.

Built for the **PromptWars x Technical Community University** hackathon, challenge: *The Last-Mile Healthcare Crisis: Preventing Essential Medicine Stockouts Before They Happen*. Developed with Google Antigravity; the prompts used are logged in [`PROMPTS.md`](PROMPTS.md).

![Overview](docs/overview.png)

\---

## 1. The problem

A hospital pharmacy runs out of an essential medicine while another nearby facility holds the same medicine unused, sometimes close to expiry. The medicine exists, but it is not **visible, predicted or allocated** efficiently.

## 2. The solution

A Streamlit platform running on simulated (or uploaded) inventory, consumption, expiry and supplier data. It forecasts demand, predicts when each facility runs out, flags batches that will expire unused, proposes expiry-aware and transit-aware transfers, plans procurement, and explains every recommendation in plain English.

### Challenge requirements and where they live

|Challenge requirement|Implementation|Where to see it|
|-|-|-|
|1. Predictive stockout intelligence|Holt-Winters demand forecast (damped trend) with a rolling-mean fallback, then a day-by-day FEFO depletion walk to find the stockout date and a risk level|`engine/forecasting.py`, **Stockout Predictor** tab|
|2. Medicine expiry intelligence|FEFO allocation of forecast demand across batches, projected waste per batch, preventable value vs. already-expired value, recommended action per expiry tier|`engine/expiry.py`, **Expiry Risk** tab|
|3. Smart resource redistribution|Surplus-to-shortage matching using distance, transit time, shelf life after transit, cold-chain limits, trip capacity and donor safety cover|`engine/transfers.py`, **Redistribution** tab|
|4. Intelligent procurement planning|Safety stock, reorder point, lead-time and MOQ-aware order quantities, open purchase orders, late-order flags|`engine/procurement.py`, **Procurement** tab|
|5. AI decision intelligence|Why the shortage occurs, which facility is affected, which action reduces the risk; optional Gemini rewording with number checks|`engine/explainer.py`, **AI Insights** tab|
|Transfer proposal for authorised personnel|Every transfer starts as "Pending approval"; only the Supply Manager role can approve or reject; nothing changes inventory|**Redistribution** tab|
|Simulated data only, no physical intervention|Deterministic generator (seed 42), or your own CSV upload|`data/generator.py`, `data/loader.py`|

## 3. Demo scenario from the brief (Medicine X)

The generated data embeds the challenge's example across Facilities A, B and C:

|Medicine|Facility A|Facility B|Facility C|
|-|-|-|-|
|X (Amoxicillin 500mg)|5|100|20|
|Y (Paracetamol 500mg)|80|10|15|
|Z (Oral Rehydration Salts)|20|15|120|

1. **Predict:** Facility A uses about 1.2 units of Medicine X per day and runs out in about **4 days**.
2. **Spot the waste:** Facility B holds a 45-unit batch of Medicine X that expires in 20 days, and at its own usage rate roughly two thirds of it would expire unused.
3. **Match:** the platform proposes B to A transfers, soonest-expiring batch first, arriving the next day, before A runs out. The quantity is capped by what A can use before the batch expires.
4. **Approve:** the proposal is "Pending approval" until a Supply Manager approves it.
5. **Hedge:** procurement still shows a backup purchase order, in case the transfer is rejected, plus the smaller order needed if it is approved.

Open the **Demo Scenario** view in the app to walk through these steps.

## 4. Architecture

```mermaid
flowchart LR
    A[Sample generator or CSV upload] --> V[Validation<br/>data/loader.py]
    V --> F[Forecasting and stockout prediction]
    F --> E[Expiry risk, FEFO]
    F --> T[Transfer proposals<br/>distance, transit, cold chain, trips]
    E --> T
    F --> P[Procurement<br/>reorder point, lead time, MOQ]
    T --> P
    F --> X[Explainer<br/>templates + optional Gemini]
    E --> X
    T --> X
    P --> X
    X --> UI[Streamlit app<br/>7 views]
    T --> H{{Human approval<br/>Supply Manager}}
```

All engine modules are **pure functions over pandas DataFrames**: no hidden state, inputs are never mutated, and every row carries a plain-English `reason`.

## 5. How the algorithms work

* **Forecasting.** Holt-Winters exponential smoothing with a damped trend and weekly seasonality when at least 28 days of history exist. Low-volume series (under 2 units/day), short series and flat series fall back to a 14-day rolling mean so forecasts never drift on noise. Forecasts are clipped at zero and cached to disk, keyed by a hash of the input data.
* **Stockout prediction.** Usable (non-expired) stock is depleted day by day in FEFO order against forecast demand, so a batch that expires mid-horizon cannot cover later demand. Risk levels: Critical up to 7 days, High up to 14, Medium up to 30, Low otherwise.
* **Expiry.** Demand is allocated to batches in first-expired-first-out order. Whatever remains in a batch at its expiry date is projected waste. Value at risk (within shelf life) is reported separately from already-expired stock written off.
* **Transfers.** A greedy matcher takes shortage pairs in order of urgency and candidate donor batches soonest-expiring first. Hard gates: distance limit, a shorter cold-chain limit, transit time from distance, shelf life remaining after transit, and arrival before the destination's stockout. Quantities are capped by the destination's 30-day deficit, by what it can use before expiry, by trip capacity (large moves split into even trips), and by donor safety cover. Two types: **Expiry rescue** (units that would be wasted) and **Shortage cover** (only for Critical or High destinations, never from a donor that is itself short). A greedy matcher keeps the logic explainable; an optimiser could be added later.
* **Procurement.** `safety stock = z x demand std x sqrt(lead time)` and `reorder point = demand x lead time + safety stock`. Order quantity covers the target horizon plus lead time, net of stock and timely open orders, rounded up to the supplier's minimum order quantity. Quantities **ignore unapproved transfers by default**, and a toggle shows the reduced order if transfers are approved. If the supplier lead time is longer than the time left, the order is flagged as late and the reason says to bridge with a transfer.
* **Explanations.** Deterministic templates quote the real numbers behind every recommendation. Optional Gemini rewording runs only when you click a button; any rewrite that changes or invents a number or date is rejected and the deterministic text is shown.

## 6. Using your own data

Upload `facilities.csv`, `medicines.csv`, `inventory_batches.csv`, `daily_consumption.csv` and optionally `pending_orders.csv` from the sidebar (templates can be downloaded there). Files are validated first: you get the file, row and a plain-English fix for any problem, and the previous valid data stays active. Uploaded data is processed in memory for the session only and is never written to the repository.

## 7. Quick start

```bash
git clone https://github.com/Harshikakathi18/medicine-supply-intelligence.git
cd medicine-supply-intelligence
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app works fully **without any API key**. To enable optional Gemini rewording, copy `.env.example` to `.env` and set `GEMINI_API_KEY`. The `.env` file is git-ignored.

Run the checks:

```bash
ruff check .
python -m pytest -W error -q
```

## 8. Quality, security, efficiency, testing, accessibility

| Area | What was done |
|---|---|
| **Code quality** | Typed, documented pure functions in a clear `data/`, `engine/`, `tests/` layout; one responsibility per module; `ruff` clean; deterministic data with a fixed seed |
| **Security** | No secrets in code (`.env` is git-ignored, `.env.example` is blank); uploads are CSV only, validated and kept in memory; upload size is capped at 20 MB and XSRF protection is on; uploads are limited to 500,000 rows and 60 columns per file; CSV downloads neutralise spreadsheet formula injection; data sent to Gemini is sanitised and the rewrite is verified against the underlying numbers; dependencies are pinned; `bandit` and `pip-audit` report no issues; transfers never execute automatically and need a role-gated approval; tests never use a real API key or the network |
| **Efficiency** | Forecasts cached on disk by data hash; Streamlit caching per pipeline stage, so changing a filter recomputes only what depends on it; upload validation is vectorised, so a file of over 100,000 consumption rows validates in seconds; low-volume series use a cheap rolling mean; the first load takes about 10 to 25 seconds, then results are cached; greedy transfer matching |
| **Testing** | 128 automated tests with 94% coverage of `engine` and `data`: unit tests for every engine module (boundary cases such as exactly 30 and 60 days to expiry, MOQ rounding, trip splitting, cold-chain and arrival gates), invariant tests on the full generated dataset, loader validation, upload-limit and speed tests, security tests, mocked-Gemini tests, and an app smoke test; GitHub Actions runs lint and tests on every push |
| **Accessibility** | Every chart has a title, axis titles, a plain-English caption and a "View data table" expander; risk levels and statuses are written as text, not colour alone; widgets have labels and help tooltips; friendly empty-state messages; native Streamlit controls operable by keyboard |
| **Problem alignment** | Section 2 maps each requirement to code; the brief's Medicine X/Y/Z example is built into the data and the Demo Scenario view |

## 9. Project structure

```
app.py                  Streamlit dashboard
data/
  generator.py          Deterministic simulated data, including the demo scenario
  loader.py             CSV validation for uploaded data
engine/
  forecasting.py        Demand forecasts and stockout prediction
  expiry.py             Batch expiry risk and waste
  transfers.py          Transfer proposals and unmet-shortage reasons
  procurement.py        Purchase recommendations
  explainer.py          Plain-English explanations and optional Gemini rewording
  formatting.py         Indian rupee formatting
tests/                  Unit, invariant, loader and app smoke tests
docs/                   Screenshots
PROMPTS.md              Log of the prompts used to build this
```

## 10. Screenshots

|Overview|Stockout predictor|
|-|-|
|![Overview](docs/overview.png)|![Stockout predictor](docs/stockout.png)|

|Redistribution|Procurement|
|-|-|
|![Redistribution](docs/redistribution.png)|![Procurement](docs/procurement.png)|

![AI Insights](docs/ai-insights.png)

![Expiry risk](docs/expiry.png)

## 11. Assumptions and limitations

* Data is simulated; real systems need live feeds, and this version takes CSV uploads.
* Demand is forecast from history only. It ignores outbreaks, seasonality beyond weekly cycles, and policy changes.
* Transit time is estimated from straight-line distance at a fixed speed, not real road routes.
* A transfer is assumed to be usable only up to what the destination can consume before expiry.
* Prices are illustrative rupee values.
* Greedy matching is not guaranteed optimal across all facilities at once.

## 12. Future work

* Road-network distances and real delivery schedules
* A global optimiser for multi-facility transfer plans
* Forecasts with outbreak and seasonal signals, and prediction intervals
* Live integrations with inventory systems and notifications to approvers
* Audit log and multi-user approval workflow
* Column mapping for uploads from different source systems

