
import json, sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from src.config import (
    ARTIFACTS_DIR, MODEL_PATH, METADATA_PATH, REFERENCE_PATH,
    TEST_SAMPLE_PATH, DB_PATH, FEATURE_COLUMNS
)
from src.data_utils import validate_prediction_frame
from src.monitoring import compare_feature_distributions
from src.alerts import init_db, create_alert, get_alerts, update_alert

st.set_page_config(page_title="FraudGuard | Risk Monitoring", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {background: #f7f9fc; padding: 14px; border-radius: 10px;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_assets():
    if not MODEL_PATH.exists() or not METADATA_PATH.exists() or not REFERENCE_PATH.exists():
        return None
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text())
    reference = pd.read_csv(REFERENCE_PATH)
    init_db(DB_PATH)
    return model, metadata, reference

assets = load_assets()
st.title("FraudGuard")
st.caption("Credit Card Fraud Detection and Risk Monitoring | Educational prototype")

if assets is None:
    st.error("Model artifacts are missing. Run the Colab notebook or train.py first. See README.md.")
    st.stop()

model, metadata, reference = assets
threshold_default = float(metadata["decision_threshold"])

def risk_band(probability):
    if probability < 0.30:
        return "Low"
    if probability < 0.70:
        return "Medium"
    return "High"

def score_frame(frame, threshold):
    clean = validate_prediction_frame(frame)
    probs = model.predict_proba(clean)[:, 1]
    result = frame.copy()
    result["fraud_probability"] = probs
    result["risk_level"] = [risk_band(p) for p in probs]
    result["prediction"] = np.where(probs >= threshold, "Potential Fraud", "Likely Legitimate")
    return result

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Select module", [
        "Overview", "Transaction Simulator", "Batch Scoring",
        "Alert Management", "Explainability", "Model Monitoring", "Model Report"
    ])
    threshold = st.slider(
        "Decision threshold", 0.01, 0.99, threshold_default, 0.01,
        help="Changing this threshold changes the displayed decision. It does not retrain the model."
    )
    st.caption(f"Selected model: {metadata['selected_model']}")
    st.caption(f"Training threshold: {threshold_default:.3f}")

if page == "Overview":
    metrics = metadata["test_metrics"]
    alerts = get_alerts(DB_PATH)
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Test PR-AUC", f"{metrics['pr_auc']:.3f}")
    c2.metric("Test recall", f"{metrics['recall']:.1%}")
    c3.metric("Test precision", f"{metrics['precision']:.1%}")
    c4.metric("Alerts logged", f"{len(alerts):,}")
    st.subheader("Model snapshot")
    st.write(f"**Selected model:** {metadata['selected_model']}")
    st.write(f"**Evaluation split:** {metadata['split_strategy']}")
    cm = np.array(metrics["confusion_matrix"])
    cm_df = pd.DataFrame(cm, index=["Actual legitimate","Actual fraud"], columns=["Predicted legitimate","Predicted fraud"])
    st.plotly_chart(px.imshow(cm_df, text_auto=True, aspect="auto", title="Final holdout confusion matrix"), use_container_width=True)
    st.info("This dashboard uses historical anonymized transactions. It is not connected to a bank or payment processor.")

elif page == "Transaction Simulator":
    st.subheader("Simulate a transaction")
    st.write("Choose a labeled example from the held-out test sample. Its actual label is shown only for this educational demonstration.")
    if TEST_SAMPLE_PATH.exists():
        demo = pd.read_csv(TEST_SAMPLE_PATH)
        demo["sample_label"] = demo["Class"].map({0:"Legitimate",1:"Fraud"})
        choice = st.selectbox("Choose demo transaction", demo.index, format_func=lambda i: f"Test sample {i} | historical label: {demo.loc[i,'sample_label']}")
        row = demo.loc[[choice]]
        actual = int(row["Class"].iloc[0])
        scored = score_frame(row[FEATURE_COLUMNS], threshold)
        prob = float(scored["fraud_probability"].iloc[0])
        st.metric("Predicted fraud probability", f"{prob:.2%}")
        st.metric("Model decision", scored["prediction"].iloc[0])
        st.write(f"Risk category: **{risk_band(prob)}**")
        st.caption(f"Historical actual label: {'Fraud' if actual else 'Legitimate'}")
        if st.button("Create review alert"):
            alert_id = create_alert(DB_PATH, f"DEMO-{choice}", prob, risk_band(prob), scored["prediction"].iloc[0])
            st.success(f"Alert #{alert_id} created.")
    else:
        st.warning("Demo sample is missing. Retrain the model to create it.")

elif page == "Batch Scoring":
    st.subheader("Upload transaction CSV")
    st.write("CSV must contain Time, V1 to V28, and Amount. Class is optional and is used only for retrospective evaluation.")
    upload = st.file_uploader("Upload CSV", type=["csv"])
    if upload:
        incoming = pd.read_csv(upload)
        try:
            result = score_frame(incoming, threshold)
            st.dataframe(result.head(100), use_container_width=True)
            st.download_button("Download scored transactions", result.to_csv(index=False), "scored_transactions.csv", "text/csv")
            if st.button("Create alerts for high-risk predictions"):
                flagged = result[result["fraud_probability"] >= threshold]
                for idx, row in flagged.iterrows():
                    create_alert(DB_PATH, f"UPLOAD-{idx}", row["fraud_probability"], row["risk_level"], row["prediction"])
                st.success(f"Created {len(flagged)} alerts.")
            if "Class" in incoming.columns:
                from src.monitoring import performance_metrics_if_labeled
                labeled = result.copy()
                perf = performance_metrics_if_labeled(labeled)
                st.subheader("Retrospective performance (labels supplied)")
                st.json(perf)
        except Exception as exc:
            st.error(str(exc))

elif page == "Alert Management":
    st.subheader("Fraud alert queue")
    alerts = get_alerts(DB_PATH)
    if alerts.empty:
        st.info("No alerts yet. Create one from the simulator or batch scoring page.")
    else:
        st.dataframe(alerts, use_container_width=True)
        alert_ids = alerts["alert_id"].tolist()
        selected = st.selectbox("Select alert ID", alert_ids)
        current = alerts.loc[alerts.alert_id == selected].iloc[0]
        new_status = st.selectbox("Update status", ["Pending","Under Review","Resolved"], index=["Pending","Under Review","Resolved"].index(current["status"]))
        note = st.text_area("Analyst note", value=current["analyst_note"] or "")
        if st.button("Save review"):
            update_alert(DB_PATH, selected, new_status, note)
            st.success("Alert updated. Refresh the page to see the latest queue.")

elif page == "Explainability":
    st.subheader("Explain a model prediction")
    st.write("SHAP is used when installed. If SHAP is unavailable or incompatible, the app displays model feature importance where supported.")
    if TEST_SAMPLE_PATH.exists():
        demo = pd.read_csv(TEST_SAMPLE_PATH)
        idx = st.selectbox("Select held-out transaction", demo.index)
        row = demo.loc[[idx], FEATURE_COLUMNS]
        probability = float(model.predict_proba(row)[0,1])
        st.metric("Fraud probability", f"{probability:.2%}")
        try:
            import shap
            with st.spinner("Calculating SHAP values..."):
                explainer = shap.TreeExplainer(model)
                values = explainer.shap_values(row)
                if isinstance(values, list):
                    vals = np.asarray(values[1]).reshape(-1)
                else:
                    arr = np.asarray(values)
                    vals = arr[0, :, 1] if arr.ndim == 3 else arr.reshape(-1)
                explanation = pd.DataFrame({"feature": FEATURE_COLUMNS, "shap_value": vals})
                explanation["absolute_impact"] = explanation["shap_value"].abs()
                explanation = explanation.sort_values("absolute_impact", ascending=False).head(12)
                st.plotly_chart(px.bar(explanation.sort_values("shap_value"), x="shap_value", y="feature", orientation="h", title="SHAP contribution (positive values push toward fraud)"), use_container_width=True)
                st.caption("SHAP contributions explain this model output relative to the explainer's background/reference behavior. They are not causal explanations.")
        except Exception as exc:
            if hasattr(model, "feature_importances_"):
                importance = pd.DataFrame({"feature": FEATURE_COLUMNS, "importance": model.feature_importances_}).sort_values("importance", ascending=False).head(15)
                st.warning(f"SHAP could not run ({type(exc).__name__}). Showing global feature importance instead.")
                st.plotly_chart(px.bar(importance.sort_values("importance"), x="importance", y="feature", orientation="h", title="Global feature importance"), use_container_width=True)
            else:
                st.warning("This model does not expose built-in feature importance. Install a compatible SHAP version to inspect local explanations.")
    else:
        st.warning("Demo sample not found. Retrain the model.")

elif page == "Model Monitoring":
    st.subheader("Feature drift monitoring")
    st.write("Upload an unlabeled or labeled batch with the same model input features. PSI and KS statistics compare the incoming batch with the training reference sample.")
    monitor_upload = st.file_uploader("Upload monitoring batch CSV", type=["csv"], key="monitor_upload")
    if monitor_upload:
        current = pd.read_csv(monitor_upload)
        try:
            current_features = validate_prediction_frame(current)
            drift = compare_feature_distributions(reference, current_features, FEATURE_COLUMNS)
            st.dataframe(drift, use_container_width=True)
            if not drift.empty:
                st.plotly_chart(px.bar(drift.head(15), x="psi", y="feature", orientation="h", color="status", title="Features with highest PSI"), use_container_width=True)
                flagged = int((drift["status"] == "Investigate").sum())
                st.metric("Features requiring investigation (PSI ≥ 0.25)", flagged)
            st.caption("PSI guide: below 0.10 stable, 0.10–0.25 watch, 0.25 or higher investigate. These are common heuristics, not universal guarantees. KS p-values are sensitive to sample size.")
            if "Class" in current.columns:
                st.subheader("Performance when labels are available")
                scored = score_frame(current, threshold)
                from src.monitoring import performance_metrics_if_labeled
                st.json(performance_metrics_if_labeled(scored))
        except Exception as exc:
            st.error(str(exc))
    else:
        st.info("No live feed is connected. Upload a batch to run a monitoring check.")

elif page == "Model Report":
    st.subheader("Model comparison and final holdout results")
    comparison_path = ARTIFACTS_DIR / "model_comparison.csv"
    if comparison_path.exists():
        st.dataframe(pd.read_csv(comparison_path), use_container_width=True)
    st.json(metadata["test_metrics"])
    st.write("The final test partition is chronological and should remain untouched during model selection. Repeatedly tuning against it invalidates its role as a holdout.")
