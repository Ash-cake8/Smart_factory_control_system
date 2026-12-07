"""
Stage 2 - Logistic Regression (المودل الإضافي): class_weight vs SMOTE + SHAP
- Tuning + CV على الـ train بس (SMOTE جوه الـ CV)
- التقييم على الـ val بس (الـ test مش بنلمسه)

pip install imbalanced-learn shap
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score, accuracy_score)

BASE = "data/processed/"
TARGET = "Failure Type"
ID_COL = "row_id"
SEED = 42
EXTRA_LEAK_COLS = []  # نفس اللي استخدمتيه قبل كده

train = pd.read_csv(BASE + "stage2_processed_train.csv")
val = pd.read_csv(BASE + "stage2_processed_val.csv")


def split_xy(df):
    ids = df[ID_COL] if ID_COL in df.columns else pd.Series(df.index, name=ID_COL)
    y = df[TARGET]
    X = df.drop(columns=[c for c in [TARGET, ID_COL] if c in df.columns])
    return X, y, ids


X_train, y_train, _ = split_xy(train)
X_val, y_val, id_val = split_xy(val)

leak_cols = sorted(set([c for c in X_train.columns
                        if any(k in c.lower() for k in ["target", "failure"])]
                       + EXTRA_LEAK_COLS))
if leak_cols:
    print("WARNING: dropping suspicious columns:", leak_cols)
    X_train = X_train.drop(columns=leak_cols, errors="ignore")
    X_val = X_val.drop(columns=leak_cols, errors="ignore")

print("Features used:", X_train.columns.tolist())
print("Class distribution (train):\n", y_train.value_counts(), "\n")

# ----------------------------------------------------------------
# CV setup
# ----------------------------------------------------------------
min_class = int(y_train.value_counts().min())
n_splits = max(2, min(5, min_class))
cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
min_in_fold = int(min_class * (n_splits - 1) / n_splits)
k_neighbors = max(1, min(5, min_in_fold - 1))
print(f"CV folds: {n_splits} | SMOTE k_neighbors: {k_neighbors}\n")

lr_grid = {"lr__C": [0.01, 0.1, 1, 10, 100]}


def evaluate(name, grid):
    i = grid.best_index_
    y_pred = grid.best_estimator_.predict(X_val)
    res = {
        "model": name,
        "best_params": grid.best_params_,
        "cv_macro_f1_mean": round(grid.cv_results_["mean_test_score"][i], 4),
        "cv_macro_f1_std": round(grid.cv_results_["std_test_score"][i], 4),
        "val_macro_f1": round(f1_score(y_val, y_pred, average="macro"), 4),
        "val_weighted_f1": round(f1_score(y_val, y_pred, average="weighted"), 4),
        "val_accuracy": round(accuracy_score(y_val, y_pred), 4),
    }
    return res, y_pred


# A) class_weight='balanced'
pipe_cw = ImbPipeline([
    ("scaler", StandardScaler()),
    ("lr", LogisticRegression(class_weight="balanced", max_iter=3000,
                              random_state=SEED)),
])
grid_cw = GridSearchCV(pipe_cw, lr_grid, scoring="f1_macro", cv=cv,
                       n_jobs=-1, refit=True)
grid_cw.fit(X_train, y_train)
res_cw, pred_cw = evaluate("stage2_logreg_class_weight", grid_cw)

# B) SMOTE (على الـ train بس جوه كل fold) - من غير class_weight
pipe_sm = ImbPipeline([
    ("scaler", StandardScaler()),
    ("smote", SMOTE(k_neighbors=k_neighbors, random_state=SEED)),
    ("lr", LogisticRegression(max_iter=3000, random_state=SEED)),
])
grid_sm = GridSearchCV(pipe_sm, lr_grid, scoring="f1_macro", cv=cv,
                       n_jobs=-1, refit=True)
grid_sm.fit(X_train, y_train)
res_sm, pred_sm = evaluate("stage2_logreg_smote", grid_sm)

# ----------------------------------------------------------------
# Results
# ----------------------------------------------------------------
results = pd.DataFrame([res_cw, res_sm])
results.to_csv("results_stage2_logreg_compare.csv", index=False)
print("=== Comparison (CV on train, eval on val) ===")
print(results.drop(columns="best_params").to_string(index=False))

print("\n=== Val Classification Report (SMOTE) ===")
print(classification_report(y_val, pred_sm, zero_division=0))

pd.DataFrame({ID_COL: id_val.values, "y_pred": pred_cw}) \
    .to_csv("preds_stage2_logreg_val.csv", index=False)
pd.DataFrame({ID_COL: id_val.values, "y_pred": pred_sm}) \
    .to_csv("preds_stage2_logreg_smote_val.csv", index=False)

best_pipe = grid_sm.best_estimator_
best_lr = best_pipe.named_steps["lr"]
labels = best_lr.classes_

cm = confusion_matrix(y_val, pred_sm, labels=labels)
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues",
                                                       xticks_rotation=45)
ax.set_title("Stage 2 LogReg + SMOTE - Confusion Matrix (Val)")
plt.tight_layout()
plt.savefig("stage2_logreg_smote_val_confusion_matrix.png", dpi=150)
plt.show()

# ----------------------------------------------------------------
# SHAP (Linear) على مودل الـ SMOTE
# ----------------------------------------------------------------
scaler = best_pipe.named_steps["scaler"]
cols = X_train.columns
bg = pd.DataFrame(scaler.transform(X_train), columns=cols)
X_shap_raw = X_val.sample(n=min(300, len(X_val)), random_state=SEED)
X_shap = pd.DataFrame(scaler.transform(X_shap_raw), columns=cols)

explainer = shap.LinearExplainer(best_lr, bg)
sv = explainer.shap_values(X_shap)
sv_list = sv if isinstance(sv, list) else [sv[:, :, k] for k in range(sv.shape[2])]

shap.summary_plot(sv_list, X_shap, plot_type="bar", class_names=list(labels),
                  show=False)
plt.title("SHAP - Mean |impact| per feature (LogReg + SMOTE)")
plt.tight_layout()
plt.savefig("stage2_logreg_smote_shap_bar.png", dpi=150, bbox_inches="tight")
plt.show()

for k, cls in enumerate(labels):
    shap.summary_plot(sv_list[k], X_shap, show=False)
    plt.title(f"SHAP - class: {cls}")
    plt.tight_layout()
    safe = str(cls).replace(" ", "_").replace("/", "_")
    plt.savefig(f"stage2_logreg_smote_shap_{safe}.png", dpi=150,
                bbox_inches="tight")
    plt.show()

mean_abs = np.mean([np.abs(s).mean(axis=0) for s in sv_list], axis=0)
print("\nTop features by SHAP:\n",
      pd.Series(mean_abs, index=cols).sort_values(ascending=False).head(10))

print("\nSaved: results_stage2_logreg_compare.csv, preds_stage2_logreg_val.csv, "
      "preds_stage2_logreg_smote_val.csv + plots")
