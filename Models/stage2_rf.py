"""
Stage 2 - Random Forest (Failure Type, 5 classes, failure rows only)
Train/CV/tuning on train only. Test used once at the end.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score)

# ----------------------------------------------------------------
# 0) Paths: عدّلي BASE لو الملفات في مكان تاني (أو الرابط بتاع github raw)
# ----------------------------------------------------------------
BASE = "data/processed/"
TARGET = "Failure Type"
ID_COL = "row_id"
SEED = 42

train = pd.read_csv(BASE + "stage2_processed_train.csv")
val = pd.read_csv(BASE + "stage2_processed_val.csv")
test = pd.read_csv(BASE + "stage2_processed_test.csv")


def split_xy(df):
    # لو row_id عمود في الملف ناخده، لو مش موجود نستخدم الـ index
    ids = df[ID_COL] if ID_COL in df.columns else pd.Series(df.index, name=ID_COL)
    drop_cols = [c for c in [TARGET, ID_COL] if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df[TARGET]
    return X, y, ids


X_train, y_train, _ = split_xy(train)
X_val, y_val, _ = split_xy(val)
X_test, y_test, id_test = split_xy(test)

print("Train:", X_train.shape, "| Val:", X_val.shape, "| Test:", X_test.shape)
print("Class distribution (train):\n", y_train.value_counts(), "\n")

# ----------------------------------------------------------------
# 1) Hyperparameter tuning + CV (على الـ train بس)
#    imbalance: class_weight='balanced' (الطريقة الوحيدة)
# ----------------------------------------------------------------
min_class = int(y_train.value_counts().min())
n_splits = max(2, min(5, min_class))
cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)

param_grid = {
    "n_estimators": [100, 300],
    "max_depth": [None, 5, 10],
    "min_samples_leaf": [1, 2, 5],
    "max_features": ["sqrt", "log2"],
}

rf = RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1)

grid = GridSearchCV(rf, param_grid, scoring="f1_macro", cv=cv,
                    n_jobs=-1, refit=True, return_train_score=False)
grid.fit(X_train, y_train)

best_rf = grid.best_estimator_
best_idx = grid.best_index_
cv_macro_f1 = grid.cv_results_["mean_test_score"][best_idx]
cv_macro_f1_std = grid.cv_results_["std_test_score"][best_idx]

print("Best params:", grid.best_params_)
print(f"CV macro-F1 (train, {n_splits}-fold): {cv_macro_f1:.4f} +/- {cv_macro_f1_std:.4f}\n")

# Sanity check على الـ val (للمعلومية بس، مش بنختار بيه حاجة)
print(f"Val macro-F1 (sanity only): {f1_score(y_val, best_rf.predict(X_val), average='macro'):.4f}\n")

# ----------------------------------------------------------------
# 2) Test evaluation (مرة واحدة)
# ----------------------------------------------------------------
y_pred = best_rf.predict(X_test)
test_macro_f1 = f1_score(y_test, y_pred, average="macro")

print("=== Test Classification Report ===")
print(classification_report(y_test, y_pred, zero_division=0))
print(f"Test macro-F1: {test_macro_f1:.4f}")

# Confusion matrix
labels = best_rf.classes_
cm = confusion_matrix(y_test, y_pred, labels=labels)
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues",
                                                       xticks_rotation=45)
ax.set_title("Stage 2 RF - Confusion Matrix (Test)")
plt.tight_layout()
plt.savefig("stage2_rf_confusion_matrix.png", dpi=150)
plt.show()

# Feature importance
imp = pd.Series(best_rf.feature_importances_, index=X_train.columns).sort_values()
fig, ax = plt.subplots(figsize=(7, max(4, 0.35 * len(imp))))
imp.plot(kind="barh", ax=ax)
ax.set_title("Stage 2 RF - Feature Importance")
plt.tight_layout()
plt.savefig("stage2_rf_feature_importance.png", dpi=150)
plt.show()
print("\nTop features:\n", imp.sort_values(ascending=False).head(10))

# ----------------------------------------------------------------
# 3) Predictions file: row_id + y_pred
# ----------------------------------------------------------------
preds = pd.DataFrame({ID_COL: id_test.values, "y_pred": y_pred})
preds.to_csv("preds_stage2_rf.csv", index=False)
print("\nSaved preds_stage2_rf.csv", preds.shape)

# ----------------------------------------------------------------
# 4) Metrics summary (للتسليم)
# ----------------------------------------------------------------
print("\n=== Summary ===")
print(f"macro-F1 (CV, train): {cv_macro_f1:.4f}")
print(f"macro-F1 (test):      {test_macro_f1:.4f}")
