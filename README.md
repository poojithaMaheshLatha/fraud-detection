# Fraud detection with cost-aware decisions, deployed end to end

**Question:** given highly imbalanced, drifting transaction data, how do you choose a model and a decision rule
that minimize real business cost, and then serve it reliably?

![CI](https://github.com/YOUR-USERNAME/fraud-detection/actions/workflows/ci.yml/badge.svg)

Data: [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) (Kaggle): about
590,000 card transactions, 430+ anonymized columns, 3.5% fraud. A synthetic generator with the same columns
lets everything run before you download it.

## What's in here

| Stage | What it does | Code |
|---|---|---|
| Split | Train on the past, tune on the next period, test on the most recent. Never shuffled: fraud drifts. | `data.py` |
| Features | Per-card and per-client history (velocity, time since last use, amount vs. usual) computed **only from earlier transactions**; frequency and out-of-fold target encodings fit on training only. Leakage is unit-tested. | `features.py` |
| Models | Logistic regression baseline vs. LightGBM, XGBoost, CatBoost (and sklearn boosting); PR-AUC as the primary metric | `models.py` |
| Imbalance | Class weights vs. undersampling vs. nothing, compared on validation | `models.py` |
| Tuning | Optuna (TPE) on validation PR-AUC | `models.py` |
| Calibration | Platt vs. isotonic, chosen on held-out validation data | `calibration.py` |
| Decisions | Cost-optimal threshold vs. the per-transaction rule *review if P(fraud) x (amount + chargeback fee) > review fee* | `cost.py` |
| Explanations | SHAP (global + per prediction), with a model-agnostic fallback | `explain.py` |
| Error analysis | Recall, precision and missed dollars by product, amount, device, card history… | `errors.py` |
| Tracking | MLflow runs + model registry (`fraud-detector`) | `tracking.py` |
| Serving | FastAPI with Pydantic validation, `/predict`, `/predict/batch`, reasons per decision | `api.py`, `serving.py` |
| Website | Product-style site at `/`: live scoring with a risk gauge, results from the latest run, method, API guide | `web.py`, `summary.py` |
| Deploy | Docker image, Render blueprint, Hugging Face Spaces / Fly.io notes | `Dockerfile`, `render.yaml` |
| CI | Lint, tests, a full pipeline run, then build the image and smoke-test the container | `.github/workflows/ci.yml` |
| Monitoring | PSI (incl. missingness) and KS per feature, score drift, PR-AUC per time slice, a simulated incident, Evidently report | `monitor.py` |

All results land in **`reports/results.md`** (tables + figures, written automatically).

## Run it

```bash
bash setup.sh                 # venv, packages, tests (a few minutes)
source .venv/bin/activate

fraud demo                    # whole pipeline on synthetic data, ~2-5 min
fraud serve                   # open http://localhost:8000 (website) or /docs (API)
```

### On the real data

1. Kaggle account → join the competition and accept the rules:
   https://www.kaggle.com/competitions/ieee-fraud-detection/rules
2. Kaggle → Settings → API → **Create New Token** (downloads `kaggle.json`), then
   `mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json`
3. Run:
   ```bash
   fraud download
   fraud train --quick           # 25% of cards, ~10-20 min: first real results
   fraud train                   # everything, ~30-90 min depending on your machine
   ```

Change the business costs with `--review-fee` and `--chargeback-fee` (defaults $10 and $15).

### API

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "TransactionAmt": 349, "ProductCD": "C", "card1": 9500, "card6": "credit",
  "P_emaildomain": "anonymous.com", "DeviceType": "mobile", "D1": 0,
  "card1_n_24h": 4, "card1_secs_since_prev": 600}'
```

Returns the calibrated fraud probability, `review`/`approve`, the expected loss if approved, and the top reasons.
Invalid input (negative amount, unknown product code, wrong types) gets a 422 with the field that failed.
History fields (`card1_n_24h`, …) would come from a feature store in production; they're optional.

### Experiment tracking

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://localhost:5000
```

Every training run logs parameters, validation/test metrics, the model comparison and the report, and registers
the model as **fraud-detector**.

### Deploy

- **Render:** push to GitHub → render.com → New → Blueprint → this repo (uses `render.yaml`).
- **Hugging Face Spaces:** new Space → Docker → push this repo; add `app_port: 7860` to the Space's README
  header and set the variable `PORT=7860`.
- **Fly.io:** `fly launch` (detects the Dockerfile), then `fly deploy`.

The image serves `artifacts/model/`, which is committed on purpose. Retrain, commit, redeploy.

## Talking points

- **Why a time-based split:** fraud tactics change; a random split leaks tomorrow's patterns into training and
  overstates performance. Validation and test are later periods, like production.
- **Why PR-AUC:** with ~3.5% fraud, accuracy rewards approving everything and ROC-AUC is inflated by easy
  negatives. PR-AUC measures alert quality across levels of fraud caught.
- **How the threshold follows from costs:** a missed fraud costs its amount plus a chargeback fee; a review costs a
  fixed fee. With calibrated probabilities, the best per-transaction decision is to review when expected loss
  (P × (amount + fee)) exceeds the review fee, so a $20 purchase and a $2,000 one get different thresholds.
- **Why calibrate:** class weights and undersampling distort probabilities; the cost rule needs real ones.
- **What to monitor:** score and feature drift immediately (labels arrive weeks later), missingness spikes from
  broken upstream feeds, alert volume vs. review capacity, and PR-AUC once chargebacks land.

## Layout

```
src/fraud/   data, features, models, calibration, cost, explain, errors, monitor, tracking, serving, api, cli
tests/       leakage tests, decision logic, serving, monitoring, API, full pipeline
reports/     results.md + figures (generated)
artifacts/   model/ (served bundle), runs/ (local run logs)
```
