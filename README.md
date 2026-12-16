
# FraudGuard: Intelligent Credit Card Fraud Detection & Risk Monitoring

An end-to-end educational ML application for detecting potentially fraudulent credit-card transactions, explaining model behavior, generating review alerts, and monitoring feature drift.

## Project capabilities

- Chronological train/validation/test split (70% / 10% / 20%)
- Model comparison: Logistic Regression, Random Forest, Extra Trees, and XGBoost when installed
- Model selection by validation PR-AUC
- Validation-only decision-threshold selection using F2
- Final untouched chronological test evaluation
- Metrics: precision, recall, F1, MCC, ROC-AUC, PR-AUC, confusion matrix
- Streamlit dashboard for transaction simulation and batch scoring
- SQLite fraud alert queue with analyst statuses and notes
- SHAP local explanations when compatible; global feature importance fallback
- Feature drift monitoring using PSI and Kolmogorov-Smirnov statistics
- Google Colab training notebook

## Important data limitation

The Kaggle dataset contains `Time`, `V1` to `V28`, `Amount`, and `Class`. `V1` to `V28` are anonymized components. The data does not include cardholder, merchant, device, IP, or authorization details. Therefore this project does not claim to perform customer profiling, merchant-level detection, or production payment authorization.

The simulator uses labeled historical test examples for demonstration. For new batch scoring, supply all 30 required features. Do not attempt to score a new transaction using only amount and time.

## Repository layout

```text
intelligent-credit-card-fraud/
├── app.py
├── train.py
├── requirements.txt
├── requirements-colab.txt
├── README.md
├── .gitignore
├── Credit_Card_Fraud_Colab.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_utils.py
│   ├── modeling.py
│   ├── monitoring.py
│   └── alerts.py
├── data/
│   └── .gitkeep
└── artifacts/
    └── .gitkeep
```

## Run training locally

1. Create and activate a virtual environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Put `creditcard.csv` in the project root or another local path.
4. Train: `python train.py --data creditcard.csv`
5. Start app: `streamlit run app.py`

The training script compares candidate models and creates model artifacts under `artifacts/`. The dataset and generated artifacts are excluded from Git by default. The XGBoost candidate is included when the package is installed.

## Run in Google Colab

1. Open `Credit_Card_Fraud_Colab.ipynb` in Google Colab.
2. Run the cells in order and upload `creditcard.csv` when prompted.
3. The notebook trains and evaluates the model using the same `train.py` pipeline.
4. Download the generated `artifacts.zip`.
5. Extract the `artifacts` folder into the root of this repository.
6. Run the Streamlit app locally using the steps above.

Colab is the training environment. Streamlit is the interactive application environment. You do not need to keep a Colab session running to use the app after exporting the artifacts.

## Observed chronological holdout result

A run on the supplied `creditcard.csv` selected Random Forest using validation PR-AUC and selected a 0.12 decision threshold using validation F2. On the later chronological holdout, it produced:

| Metric | Result |
|---|---:|
| Accuracy | 99.9438% |
| Precision | 77.92% |
| Recall | 80.00% |
| F1-score | 78.95% |
| MCC | 0.7893 |
| ROC-AUC | 0.9516 |
| PR-AUC | 0.8188 |

Confusion matrix: 56,870 true negatives, 17 false positives, 15 false negatives, and 60 true positives. This is one time-ordered holdout result, not a guarantee of future performance. The simulator sample includes examples from both classes where available.

Run basic checks with `pytest -q`.

## Streamlit pages

- Overview: final holdout metrics and confusion matrix
- Transaction Simulator: select a held-out labeled example and create a demo alert
- Batch Scoring: upload CSV, score transactions, download predictions, optionally create alerts
- Alert Management: move alerts through Pending, Under Review, and Resolved
- Explainability: SHAP local explanation or global feature-importance fallback
- Model Monitoring: compare an incoming batch with training reference features
- Model Report: compare candidate models and inspect final test metrics

## Evaluation and interpretation

Fraud datasets are highly imbalanced. Accuracy can look excellent while the model misses many fraud cases. Use precision, recall, F1, MCC, and especially PR-AUC. Threshold selection is a business trade-off: higher recall can increase false alerts and analyst workload.

The chronological split better reflects future prediction than a random split, but it is still one historical holdout. For stronger evidence, repeat evaluation across multiple time windows and assess performance stability.

## Drift monitoring

PSI bands in the dashboard are heuristics:
- PSI < 0.10: generally stable
- 0.10 to 0.25: watch
- PSI >= 0.25: investigate

Drift is not proof that model accuracy has degraded. Confirm with labeled outcomes when they become available. The app reports feature drift; it does not automatically retrain or deploy a new model.

## Security and production limitations

- This is not a production banking system and does not connect to a payment gateway.
- Do not upload real cardholder data, PAN, CVV, PIN, or personally identifiable information.
- SQLite is for a local demonstration. A production workflow needs access control, audit logging, secure secrets, a managed database, monitoring, and incident procedures.
- Analyst status changes are demonstration workflow actions, not bank decisions.
- Confirm dataset licensing and attribution before redistribution. The dataset is not included in this repository.

## Dataset

Use the Credit Card Fraud Detection dataset from Kaggle. Keep `creditcard.csv` out of GitHub unless you have verified redistribution rights and repository size constraints.
