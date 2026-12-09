# Smart Factory Predictive Maintenance — Two-Stage ML Web App

An interactive **Streamlit** web application for real-time and batch predictive maintenance in smart manufacturing systems. The application integrates a two-stage machine learning pipeline to first detect potential equipment failures and subsequently diagnose the specific failure type.

---

## System Architecture

1. **Stage 1 — Binary Failure Detection (`stage1_gb_model.pkl`)**
   - **Algorithm:** Gradient Boosting Classifier (Without SMOTE)
   - **Objective:** Predict whether a machine reading indicates normal operation (`0`) or an impending failure (`1`).
   - **Validation Performance:** Accuracy: `99.27%` | Precision: `0.9767` | Recall: `0.8077` | F1-Score: `0.8842` | ROC-AUC: `0.9764` | PR-AUC: `0.8906`

2. **Stage 2 — Multi-Class Failure Classification (`stage2_rf_model.pkl`)**
   - **Algorithm:** Random Forest Classifier (Without SMOTE)
   - **Objective:** Triggered automatically when Stage 1 detects a failure (`1`) to classify the exact failure category (`Class 0` to `Class 4`).
   - **Performance:** Validation Macro-F1: `0.9255` | ROC-AUC: `0.9946` | Test Accuracy & Macro-F1: `98.00%`

---

## Repository Structure

```text
├── app.py                   # Main Streamlit web application
├── stage1_gb_model.pkl      # Trained Stage 1 Gradient Boosting model
├── stage2_rf_model.pkl      # Trained Stage 2 Random Forest model
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation and setup guide 

Streamlit APP Link: https://smartfactorycontrolsystem.streamlit.app/
