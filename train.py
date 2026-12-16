
import argparse, json, sys, time, warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from src.config import (
    ARTIFACTS_DIR, MODEL_PATH, METADATA_PATH, REFERENCE_PATH,
    TEST_SAMPLE_PATH, FEATURE_COLUMNS, TARGET, RANDOM_STATE
)
from src.data_utils import load_dataset
from src.modeling import build_models, choose_threshold, evaluate_probabilities

def main():
    parser = argparse.ArgumentParser(description="Train and evaluate fraud detection models.")
    parser.add_argument("--data", required=True, help="Path to creditcard.csv")
    parser.add_argument("--artifacts", default=str(ARTIFACTS_DIR), help="Artifact output directory")
    args = parser.parse_args()

    output_dir = Path(args.artifacts)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_dataset(args.data).sort_values("Time").reset_index(drop=True)

    print(f"Rows: {len(df):,} | Fraud: {int(df[TARGET].sum()):,} | Fraud rate: {df[TARGET].mean():.4%}")
    print(f"Exact duplicate rows (reported, not automatically removed): {int(df.duplicated().sum()):,}")

    # Chronological 70/10/20 split: train, validation, final holdout test.
    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.80)
    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET]
    X_val, y_val = val_df[FEATURE_COLUMNS], val_df[TARGET]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET]

    if y_train.nunique() < 2 or y_val.nunique() < 2 or y_test.nunique() < 2:
        raise ValueError("A chronological split has only one class in a partition. Review the dataset ordering.")

    comparison = []
    fitted = {}
    for name, estimator in build_models().items():
        print(f"Training {name}...")
        started = time.time()
        estimator.fit(X_train, y_train)
        val_prob = estimator.predict_proba(X_val)[:, 1]
        threshold, f2 = choose_threshold(y_val.to_numpy(), val_prob)
        from sklearn.metrics import average_precision_score, roc_auc_score
        row = {
            "model": name,
            "validation_pr_auc": float(average_precision_score(y_val, val_prob)),
            "validation_roc_auc": float(roc_auc_score(y_val, val_prob)),
            "validation_f2": f2,
            "selected_threshold": threshold,
            "training_seconds": round(time.time() - started, 2)
        }
        comparison.append(row)
        fitted[name] = (estimator, threshold)
        print(row)

    comparison_df = pd.DataFrame(comparison).sort_values(
        ["validation_pr_auc", "validation_f2"], ascending=False
    )
    winner_name = comparison_df.iloc[0]["model"]
    winner, threshold = fitted[winner_name]
    print(f"Selected model: {winner_name}", flush=True)

    # Keep the model fitted on the earliest training window. Validation selects the
    # model and threshold; the later final test window remains untouched.
    X_development = X_train
    print("Selected model and validation threshold; scoring untouched future holdout...", flush=True)

    test_prob = winner.predict_proba(X_test)[:, 1]
    print("Holdout probabilities generated; calculating metrics...", flush=True)
    test_metrics = evaluate_probabilities(y_test.to_numpy(), test_prob, threshold)
    test_predictions = (test_prob >= threshold).astype(int)
    report = classification_report(
        y_test, test_predictions, target_names=["Legitimate", "Fraud"],
        output_dict=True, zero_division=0
    )

    print("Metrics complete; saving artifacts...", flush=True)
    joblib.dump(winner, output_dir / "fraud_model.joblib")
    print("Model saved", flush=True)
    comparison_df.to_csv(output_dir / "model_comparison.csv", index=False)
    print("Comparison saved", flush=True)

    reference = X_development.sample(
        n=min(20000, len(X_development)), random_state=RANDOM_STATE
    )
    reference.to_csv(output_dir / "reference_features.csv", index=False)
    print("Reference sample saved", flush=True)

    # Keep a balanced demo sample so the simulator includes fraud examples as well
    # as legitimate examples whenever both classes exist in the holdout.
    fraud_demo = X_test.loc[y_test[y_test == 1].index].sample(
        n=min(150, int((y_test == 1).sum())), random_state=RANDOM_STATE
    )
    legit_demo = X_test.loc[y_test[y_test == 0].index].sample(
        n=min(150, int((y_test == 0).sum())), random_state=RANDOM_STATE
    )
    demo = pd.concat([fraud_demo, legit_demo]).sample(frac=1, random_state=RANDOM_STATE).copy()
    demo["Class"] = y_test.loc[demo.index]
    demo.to_csv(output_dir / "demo_test_sample.csv", index=False)
    print("Demo sample saved", flush=True)

    metadata = {
        "selected_model": winner_name,
        "decision_threshold": float(threshold),
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET,
        "split_strategy": "Chronological 70% train / 10% validation / 20% final test",
        "dataset_rows": int(len(df)),
        "fraud_rows": int(df[TARGET].sum()),
        "duplicate_rows_reported_not_removed": int(df.duplicated().sum()),
        "train_rows": int(len(train_df)),
        "validation_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "test_metrics": test_metrics,
        "classification_report": report,
        "comparison": comparison
    }
    (output_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
    print("\\nFINAL TEST METRICS")
    print(json.dumps(test_metrics, indent=2))
    print(f"\\nArtifacts saved to: {output_dir.resolve()}")

if __name__ == "__main__":
    main()
