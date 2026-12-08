import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(page_title="Predictive Maintenance System", layout="wide")

st.title("Predictive Maintenance - Two-Stage Failure Detection")

tab1, tab2, tab3 = st.tabs(["Interactive What-If Tuning", "Batch CSV Prediction", "Models Summary"])

FEATURE_COLS = [
    "Type",
    "Air temperature [C]",
    "Process temperature [C]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Temp_diff_C",
    "Power_W",
    "Wear_x_Torque",
]

TYPE_OPTIONS = {
    "L (-0.744063)": -0.744063,
    "M (0.741940)": 0.741940,
    "H (2.227943)": 2.227943,
}

FAILURE_CLASSES = {
    0: "Failure Type 0",
    1: "Failure Type 1",
    2: "Failure Type 2",
    3: "Failure Type 3",
    4: "Failure Type 4",
}

def load_models():
    s1_model = joblib.load("stage1_gb_model.pkl") if os.path.exists("stage1_gb_model.pkl") else None
    s2_model = joblib.load("stage2_rf_model.pkl") if os.path.exists("stage2_rf_model.pkl") else None
    return s1_model, s2_model

def prepare_features(df):
    data = df.copy()
    if "Temp_diff_C" not in data.columns:
        data["Temp_diff_C"] = data["Process temperature [C]"] - data["Air temperature [C]"]
    if "Power_W" not in data.columns:
        data["Power_W"] = data["Torque [Nm]"] * (data["Rotational speed [rpm]"] * 2 * np.pi / 60)
    if "Wear_x_Torque" not in data.columns:
        data["Wear_x_Torque"] = data["Tool wear [min]"] * data["Torque [Nm]"]
    return data[FEATURE_COLS]

s1_model, s2_model = load_models()

with tab1:
    st.subheader("Live Feature Tuning & Real-Time Prediction")

    preset_col1, preset_col2 = st.columns([2, 1])
    with preset_col1:
        preset = st.selectbox(
            "Load Sample Preset (Optional)",
            ["Normal Operating Point (Mean = 0)", "High Stress / Potential Failure Point"]
        )
    with preset_col2:
        threshold = st.slider("Stage 1 Decision Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)

    default_val = 0.0 if preset == "Normal Operating Point (Mean = 0)" else 2.0

    col1, col2, col3 = st.columns(3)
    with col1:
        type_label = st.selectbox("Type (Scaled)", list(TYPE_OPTIONS.keys()))
        machine_type = TYPE_OPTIONS[type_label]
        air_temp = st.slider("Air temperature [C] (Scaled)", -3.5, 3.5, default_val, 0.05)
        process_temp = st.slider("Process temperature [C] (Scaled)", -3.5, 3.5, default_val, 0.05)
    with col2:
        rpm = st.slider("Rotational speed [rpm] (Scaled)", -3.5, 4.5, default_val, 0.05)
        torque = st.slider("Torque [Nm] (Scaled)", -3.5, 4.5, default_val, 0.05)
        tool_wear = st.slider("Tool wear [min] (Scaled)", -2.5, 3.0, default_val, 0.05)
    with col3:
        temp_diff = st.slider("Temp_diff_C (Scaled)", -3.5, 3.5, default_val, 0.05)
        power_w = st.slider("Power_W (Scaled)", -3.5, 4.5, default_val, 0.05)
        wear_torque = st.slider("Wear_x_Torque (Scaled)", -2.5, 4.5, default_val, 0.05)

    processed_input = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature [C]": air_temp,
        "Process temperature [C]": process_temp,
        "Rotational speed [rpm]": rpm,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
        "Temp_diff_C": temp_diff,
        "Power_W": power_w,
        "Wear_x_Torque": wear_torque,
    }])[FEATURE_COLS]

    st.markdown("---")
    res_col1, res_col2 = st.columns(2)

    if s1_model is None or s2_model is None:
        st.warning("Model files ('stage1_gb_model.pkl' or 'stage2_rf_model.pkl') not found in the directory.")
    else:
        s1_prob = float(s1_model.predict_proba(processed_input)[0][1])
        s1_pred = 1 if s1_prob >= threshold else 0

        with res_col1:
            st.markdown("### Stage 1: Failure Detection")
            st.metric(label="Failure Probability", value=f"{s1_prob * 100:.2f}%", delta=f"Threshold: {threshold * 100:.0f}%")
            if s1_pred == 0:
                st.success("Status: Normal Operation (No Failure)")
            else:
                st.error("Status: Failure Detected!")

        with res_col2:
            st.markdown("### Stage 2: Failure Type Diagnosis")
            if s1_pred == 0:
                st.info("Stage 2 Standby — Triggered automatically when Stage 1 detects a failure.")
            else:
                s2_pred = int(s2_model.predict(processed_input)[0])
                s2_proba = s2_model.predict_proba(processed_input)[0]
                st.warning(f"Predicted Failure Type: **Class {s2_pred}** ({FAILURE_CLASSES.get(s2_pred, '')})")
                
                proba_df = pd.DataFrame({
                    "Failure Class": [f"Class {c}" for c in s2_model.classes_],
                    "Probability": s2_proba
                }).set_index("Failure Class")
                st.bar_chart(proba_df)

with tab2:
    st.subheader("Batch Prediction from Processed CSV")
    uploaded_file = st.file_uploader("Upload Processed CSV file (e.g., stage1_processed_val.csv)", type=["csv"])
    
    if uploaded_file is not None:
        df_upload = pd.read_csv(uploaded_file)
        st.write("Uploaded Data Preview:", df_upload.head())
        
        if s1_model is None or s2_model is None:
            st.warning("Model files ('stage1_gb_model.pkl' or 'stage2_rf_model.pkl') not found in the directory.")
        else:
            missing_cols = [c for c in FEATURE_COLS if c not in df_upload.columns]
            if missing_cols:
                st.error(f"Missing required columns in CSV: {missing_cols}")
            else:
                X_batch = prepare_features(df_upload)
                s1_preds = s1_model.predict(X_batch)
                s1_probs = s1_model.predict_proba(X_batch)[:, 1]
                
                output_df = df_upload.copy()
                output_df["Stage1_Failure_Pred"] = s1_preds
                output_df["Stage1_Failure_Prob"] = np.round(s1_probs, 4)
                output_df["Stage2_Failure_Type_Code"] = "No Failure"
                
                failure_mask = s1_preds == 1
                if failure_mask.sum() > 0:
                    s2_preds = s2_model.predict(X_batch[failure_mask])
                    output_df.loc[failure_mask, "Stage2_Failure_Type_Code"] = s2_preds
                    
                st.write("Prediction Results:", output_df)
                
                csv_export = output_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Predictions CSV",
                    data=csv_export,
                    file_name="two_stage_predictions.csv",
                    mime="text/csv"
                )

with tab3:
    st.subheader("Selected Production Models")
    
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.markdown("### Stage 1: Binary Failure Detection")
        st.info("Selected Model: **Gradient Boosting (Without SMOTE)**")
        st.write("- Validation Accuracy: **0.9927** | Precision: **0.9767** | Recall: **0.8077**")
        st.write("- Validation F1-score: **0.8842** | ROC-AUC: **0.9764** | PR-AUC: **0.8906**")
        st.write("- Best overall balance: **11 total errors** on validation")
        
    with col_s2:
        st.markdown("### Stage 2: Multi-Class Failure Classification")
        st.info("Selected Model: **Random Forest (Without SMOTE)**")
        st.write("- Best Params: `n_estimators=100`, `max_depth=None`, `min_samples_leaf=1`, `max_features='sqrt'`")
        st.write("- Validation Macro F1: **0.9255** | ROC-AUC: **0.9946**")
        st.write("- Test Accuracy: **0.98** | Test Macro F1: **0.98**")
        
    st.markdown("### Stage 2 Models Comparison (Validation)")
    stage2_comparison = pd.DataFrame({
        "Model": [
            "Random Forest", "Random Forest",
            "Decision Tree", "Logistic Regression",
            "Logistic Regression", "Decision Tree"
        ],
        "SMOTE": [
            "Without SMOTE", "With SMOTE",
            "Without SMOTE", "With SMOTE",
            "Without SMOTE", "With SMOTE"
        ],
        "Precision": [0.9556, 0.9556, 0.9400, 0.9244, 0.9082, 0.8733],
        "Recall": [0.9152, 0.9152, 0.9034, 0.8827, 0.8709, 0.8852],
        "F1-Score": [0.9255, 0.9255, 0.9091, 0.8933, 0.8770, 0.8720],
        "ROC-AUC": [0.9946, 0.9906, 0.9450, 0.9673, 0.9675, 0.9339],
    })
    st.dataframe(stage2_comparison, use_container_width=True)