
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import average_precision_score, fbeta_score, precision_score, recall_score

def build_models():
    models = {
        "Logistic Regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced", max_iter=1500,
                solver="liblinear", random_state=42
            ))
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=80, min_samples_leaf=2,
            class_weight="balanced_subsample",
            max_features="sqrt", max_samples=0.5, random_state=42, n_jobs=2
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=80, min_samples_leaf=2,
            class_weight="balanced",
            max_features="sqrt", random_state=42, n_jobs=2
        )
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=120, max_depth=3, learning_rate=0.07,
            subsample=0.85, colsample_bytree=0.85,
            objective="binary:logistic", eval_metric="aucpr",
            scale_pos_weight=577, random_state=42,
            n_jobs=-1
        )
    except Exception:
        pass
    return models

def choose_threshold(y_true, probabilities):
    # Threshold selection uses validation data only. F2 weights recall more than precision.
    candidates = np.unique(np.r_[np.linspace(0.02, 0.98, 97), 0.5])
    best_threshold, best_score = 0.5, -1
    for threshold in candidates:
        pred = (probabilities >= threshold).astype(int)
        score = fbeta_score(y_true, pred, beta=2, zero_division=0)
        if score > best_score:
            best_threshold, best_score = float(threshold), float(score)
    return best_threshold, float(best_score)

def evaluate_probabilities(y_true, probabilities, threshold):
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        matthews_corrcoef, roc_auc_score, average_precision_score,
        confusion_matrix
    )
    pred = (probabilities >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
        "true_positives": int(((y_true == 1) & (pred == 1)).sum()),
        "false_positives": int(((y_true == 0) & (pred == 1)).sum()),
        "false_negatives": int(((y_true == 1) & (pred == 0)).sum()),
        "true_negatives": int(((y_true == 0) & (pred == 0)).sum())
    }
