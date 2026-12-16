
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

def population_stability_index(reference, current, bins=10):
    ref = pd.to_numeric(pd.Series(reference), errors="coerce").dropna().to_numpy()
    cur = pd.to_numeric(pd.Series(current), errors="coerce").dropna().to_numpy()
    if len(ref) < 20 or len(cur) < 20:
        return np.nan
    quantiles = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(quantiles) < 3:
        return 0.0
    quantiles[0] = -np.inf
    quantiles[-1] = np.inf
    ref_counts = np.histogram(ref, bins=quantiles)[0].astype(float)
    cur_counts = np.histogram(cur, bins=quantiles)[0].astype(float)
    ref_pct = np.clip(ref_counts / ref_counts.sum(), 1e-6, None)
    cur_pct = np.clip(cur_counts / cur_counts.sum(), 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))

def compare_feature_distributions(reference_df, current_df, columns):
    rows = []
    for col in columns:
        ref = pd.to_numeric(reference_df[col], errors="coerce").dropna()
        cur = pd.to_numeric(current_df[col], errors="coerce").dropna()
        if len(ref) < 20 or len(cur) < 20:
            continue
        psi = population_stability_index(ref, cur)
        ks_stat, ks_p = ks_2samp(ref, cur)
        rows.append({
            "feature": col,
            "psi": psi,
            "ks_statistic": float(ks_stat),
            "ks_p_value": float(ks_p),
            "status": "Investigate" if psi >= 0.25 else ("Watch" if psi >= 0.10 else "Stable")
        })
    return pd.DataFrame(rows).sort_values("psi", ascending=False)

def performance_metrics_if_labeled(df, probability_column="fraud_probability"):
    from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score
    if "Class" not in df.columns:
        return None
    y = df["Class"].astype(int)
    p = df[probability_column].astype(float)
    pred = (p >= 0.5).astype(int)
    return {
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y, p))
    }
