# Results

> **Synthetic demo data** with the same columns as IEEE-CIS. It exercises the full pipeline; run `fraud train` on the real Kaggle data for real results.

Data: synthetic, 80,000 transactions, 51 columns, fraud rate 3.54%. Costs: review fee $10 per flagged transaction; a missed fraud costs its amount plus a $15 chargeback fee.

## 1. Time-based split

Fraud patterns drift, so the model trains on the past, is tuned on the next period, and is tested on the most recent one. A random split would let it learn from the future and overstate performance.

| split | rows | fraud_rate | first_day | last_day |
|---|---|---|---|---|
| train | 56,000 | 0.0352 | 1 | 127 |
| valid | 12,000 | 0.0391 | 127 | 154 |
| test | 12,000 | 0.0322 | 154 | 180 |

![](figures/fraud_over_time.png)

High-cardinality categoricals (unique values in training): `card1` 7,664, `card2` 500, `addr1` 440, `P_emaildomain` 9, `DeviceInfo` 8, `id_31` 4, `uid` 13,232.

## 2. Model comparison (PR-AUC is the primary metric)

With 3.5% fraud, accuracy is meaningless (approve everything: 96.5% accurate) and ROC-AUC looks flattering because it rewards ranking the huge pile of easy negatives. PR-AUC measures what matters: how clean the alerts are at each level of fraud caught.

| model | PR-AUC (valid) | PR-AUC (test) | ROC-AUC (test) | Recall @ 50% precision | Fit (s) |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.4459 | 0.4181 | 0.9205 | 0.3290 | 2.40 |
| sklearn HistGradientBoosting | 0.6872 | 0.6970 | 0.9526 | 0.7358 | 7.90 |
| LightGBM | 0.7181 | 0.7130 | 0.9530 | 0.7565 | 5.80 |
| XGBoost | 0.7335 | 0.7253 | 0.9584 | 0.7565 | 20.00 |
| CatBoost | 0.6221 | 0.6380 | 0.9466 | 0.6788 | 30.50 |

![](figures/model_comparison.png)

![](figures/pr_curves.png)

## 3. Imbalance handling (XGBoost)

| strategy | PR-AUC (valid) | PR-AUC (test) |
|---|---|---|
| none | 0.7353 | 0.7269 |
| weights | 0.7335 | 0.7253 |
| undersample | 0.7001 | 0.6960 |

Chosen: **none**. Undersampling throws away information; class weights keep every legitimate transaction while making fraud count more. Either way, the probabilities are distorted, which is why calibration comes next.

## 4. Tuning

optuna tpe over 6 trials on validation PR-AUC. Best parameters: `{'learning_rate': 0.011703388679635262, 'max_depth': 11, 'min_child_weight': 10.502105436744278, 'subsample': 0.8540362888980227, 'colsample_bytree': 0.3144091460070617, 'reg_lambda': 21.99905443150216}`. Final model PR-AUC: validation 0.738, test **0.7279**.

## 5. Calibration

| method | brier | log_loss | mean_pred | actual_rate |
|---|---|---|---|---|
| platt | 0.0209 | 0.0807 | 0.0387 | 0.0467 |
| isotonic | 0.0213 | 0.0878 | 0.0395 | 0.0467 |
| none | 0.0274 | 0.1047 | 0.0199 | 0.0467 |

Chosen: **platt**. Test Brier score 0.01807 → 0.01461.

![](figures/calibration.png)

## 6. Decisions that minimize cost (test period)

Thresholds are chosen on validation and applied, untouched, to the test period.

| policy | Total cost ($) | Saved vs no model (%) | Reviews | recall | precision | Fraud $ missed |
|---|---|---|---|---|---|---|
| Approve everything (no model) | 74,285.56 | 0.0000 | 0 | 0.0000 | 0.0000 | 68,495.56 |
| Review everything | 120,000.00 | -61.50 | 12,000 | 1.00 | 0.0322 | 0.0000 |
| Threshold 0.5 | 35,648.11 | 52.00 | 260 | 0.5570 | 0.8269 | 30,483.11 |
| F1-optimal threshold (0.292) | 29,944.45 | 59.70 | 362 | 0.6606 | 0.7044 | 24,359.45 |
| Cost-optimal threshold (0.080) | 19,323.13 | 74.00 | 855 | 0.8057 | 0.3637 | 9,648.13 |
| Amount-aware rule: p x (amount + fee) > review fee | 17,076.37 | 77.00 | 851 | 0.8005 | 0.3631 | 7,411.37 |

Deployed policy: **Amount-aware rule: review when P(fraud) x (amount + chargeback fee) > review fee**. On validation the amount-aware rule cost $18,526 vs $21,571 for the best single threshold, so it was deployed.


![](figures/policy_costs.png)

![](figures/cost_curve.png)

## 7. What drives the model (mean abs shap)

![](figures/feature_importance.png)

Example explanations from the test period:

- **Caught fraud** ($162.95, P(fraud) = 1.000): `te_card1` ↑; `card1_secs_since_prev` ↑; `card1_n_24h` ↑; `te_uid` ↑
- **Missed fraud** ($350.98, P(fraud) = 0.015): `te_card1` ↓; `card1_secs_since_prev` ↑; `te_uid` ↓; `TransactionAmt` ↑
- **False alarm** ($46.40, P(fraud) = 0.942): `te_card1` ↑; `te_uid` ↑; `card1_secs_since_prev` ↓; `card1_n_24h` ↓

## 8. Error analysis: where fraud gets through

| segment | value | frauds | recall | precision | Missed $ | Share of missed $ |
|---|---|---|---|---|---|---|
| Product | W | 231 | 0.7580 | 0.3060 | 5,852.81 | 0.7900 |
| Card type | debit | 282 | 0.7910 | 0.3450 | 5,420.24 | 0.7310 |
| Card history | 6+ before | 248 | 0.8020 | 0.4030 | 5,041.34 | 0.6800 |
| Amount | $100-500 | 178 | 0.8540 | 0.3110 | 4,769.09 | 0.6430 |
| Device | no identity data | 213 | 0.8080 | 0.3390 | 4,280.00 | 0.5770 |
| Card network | visa | 221 | 0.8140 | 0.3340 | 3,793.56 | 0.5120 |
| Card network | mastercard | 137 | 0.7520 | 0.3930 | 3,542.96 | 0.4780 |
| Email domain | other | 151 | 0.7550 | 0.4240 | 3,525.35 | 0.4760 |
| Time of day | afternoon | 109 | 0.7340 | 0.3520 | 2,864.00 | 0.3860 |
| Amount | $25-100 | 162 | 0.7280 | 0.4630 | 2,529.14 | 0.3410 |

![](figures/segments.png)

Typical values, caught vs. missed fraud:

| feature | caught_median | missed_median |
|---|---|---|
| TransactionAmt | 119.05 | 72.85 |
| card1_n_before | 7.00 | 7.00 |
| card1_secs_since_prev | 4,704.00 | 832,554.00 |
| card1_n_24h | 2.00 | 0.0000 |
| D1 | 334.00 | 396.00 |
| has_identity | 0.0000 | 0.0000 |
| C1 | 2.00 | 2.00 |
| dist1 | 103.27 | 42.65 |

## 9. Drift monitoring

Reference: the validation period (what the deployed model was calibrated on). Current: test period, in slices. Watched features: the 15 most important plus amount, identity presence and card velocity.

| slice | rows | fraud_rate | score_psi | max_feature_psi | features_drifting | pr_auc |
|---|---|---|---|---|---|---|
| days 154-160 | 3,000 | 0.0353 | 0.0093 | 0.0165 | 0 | 0.7342 |
| days 160-167 | 3,000 | 0.0367 | 0.0080 | 0.0376 | 0 | 0.7366 |
| days 167-174 | 3,000 | 0.0283 | 0.0119 | 0.0298 | 0 | 0.8047 |
| days 174-180 | 3,000 | 0.0283 | 0.0079 | 0.0416 | 0 | 0.6641 |

Simulated incident (amounts +40% and a device-fingerprinting outage: identity data missing for all traffic): score PSI **0.0109**, 1 top features with PSI > 0.25, PR-AUC 0.7154. This is the kind of shift the monitor should alert on.

Evidently report: skipped (ImportError: cannot import name 'infer_dtype_from_object' from 'pandas.core.dtypes.common' (/)

![](figures/drift.png)

## 10. What I'd do differently in production

- **Label delay.** Chargebacks arrive weeks later, so recent performance is unknown; monitor score and feature drift immediately and performance once labels land.
- **Feature store.** History features must be computed identically online and offline; serve them from a low-latency store keyed by card and client.
- **Feedback loop.** Reviewed transactions get labels faster than approved ones, which biases retraining; keep a small random audit sample of approvals.
- **Costs aren't fixed.** Review capacity is limited; with a daily budget, rank by expected loss instead of using a fixed rule.
- **Retraining.** Retrain on a schedule and when drift alerts fire, with the same time-based validation.


_Tracking: mlflow. Model registry: registered as 'fraud-detector'._
