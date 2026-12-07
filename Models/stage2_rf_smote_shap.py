"""
Stage 2 - Random Forest: class_weight vs SMOTE + SHAP
- Tuning + CV على الـ train بس (SMOTE جوه الـ CV عن طريق Pipeline)
- التقييم على الـ val بس (الـ test مش بنلمسه)

pip install imbalanced-learn shap
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score, accuracy_score)

BASE = "data/processed/"
TARGET = "Failure Type"
ID_COL = "row_id"
SEED = 42
EXTRA_LEAK_COLS = []  # نفس اللي استخدمتيه في الملف السابق لو لقيتي أعمدة مسرّبة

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

# k_neighbors لازم يكون أقل من عدد عينات أصغر class جوه الـ fold بتاع التدريب
min_in_fold = int(min_class * (n_splits - 1) / n_splits)
k_neighbors = max(1, min(5, min_in_fold - 1))
print(f"CV folds: {n_splits} | SMOTE k_neighbors: {k_neighbors}\n")

rf_grid = {
    "n_estimators": [100, 300],
    "max_depth": [None, 5, 10],
    "min_samples_leaf": [1, 2, 5],
    "max_features": ["sqrt", "log2"],
}


def evaluate(name, grid):
    i = grid.best_index_
    cv_f1 = grid.cv_results_["mean_test_score"][i]
    cv_std = grid.cv_results_["std_test_score"][i]
    y_pred = grid.best_estimator_.predict(X_val)
    res = {
        "model": name,
        "best_params": grid.best_params_,
        "cv_macro_f1_mean": round(cv_f1, 4),
        "cv_macro_f1_std": round(cv_std, 4),
        "val_macro_f1": round(f1_score(y_val, y_pred, average="macro"), 4),
        "val_weighted_f1": round(f1_score(y_val, y_pred, average="weighted"), 4),
        "val_accuracy": round(accuracy_score(y_val, y_pred), 4),
    }
    return res, y_pred


# ----------------------------------------------------------------
# A) Baseline: class_weight='balanced'
# ----------------------------------------------------------------
grid_cw = GridSearchCV(
    RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1),
    rf_grid, scoring="f1_macro", cv=cv, n_jobs=-1, refit=True)
grid_cw.fit(X_train, y_train)
res_cw, pred_cw = evaluate("stage2_rf_class_weight", grid_cw)

# ----------------------------------------------------------------
# B) SMOTE (على الـ train بس، جوه كل fold) - من غير class_weight
# ----------------------------------------------------------------
pipe = ImbPipeline([
    ("smote", SMOTE(k_neighbors=k_neighbors, random_state=SEED)),
    ("rf", RandomForestClassifier(random_state=SEED, n_jobs=-1)),
])
smote_grid = {f"rf__{k}": v for k, v in rf_grid.items()}
grid_sm = GridSearchCV(pipe, smote_grid, scoring="f1_macro", cv=cv,
                       n_jobs=-1, refit=True)
grid_sm.fit(X_train, y_train)
res_sm, pred_sm = evaluate("stage2_rf_smote", grid_sm)

# ----------------------------------------------------------------
# Results table (الاتنين جنب بعض)
# ----------------------------------------------------------------
results = pd.DataFrame([res_cw, res_sm])
results.to_csv("results_stage2_rf_compare.csv", index=False)
print("=== Comparison (CV on train, eval on val) ===")
print(results.drop(columns="best_params").to_string(index=False))

print("\n=== Val Classification Report (SMOTE) ===")
print(classification_report(y_val, pred_sm, zero_division=0))

# Predictions files
pd.DataFrame({ID_COL: id_val.values, "y_pred": pred_cw}) \
    .to_csv("preds_stage2_rf_val.csv", index=False)
pd.DataFrame({ID_COL: id_val.values, "y_pred": pred_sm}) \
    .to_csv("preds_stage2_rf_smote_val.csv", index=False)

# Confusion matrix (SMOTE)
best_pipe = grid_sm.best_estimator_
best_rf = best_pipe.named_steps["rf"]
labels = best_rf.classes_
cm = confusion_matrix(y_val, pred_sm, labels=labels)
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues",
                                                       xticks_rotation=45)
ax.set_title("Stage 2 RF + SMOTE - Confusion Matrix (Val)")
plt.tight_layout()
plt.savefig("stage2_rf_smote_val_confusion_matrix.png", dpi=150)
plt.show()

# ----------------------------------------------------------------
# SHAP (Tree) على مودل الـ SMOTE
# ----------------------------------------------------------------
X_shap = X_val.sample(n=min(300, len(X_val)), random_state=SEED)
explainer = shap.TreeExplainer(best_rf)
sv = explainer.shap_values(X_shap)

# الإصدارات القديمة بترجع list، والجديدة بترجع array (samples, features, classes)
if isinstance(sv, list):
    sv_list = sv
else:
    sv_list = [sv[:, :, k] for k in range(sv.shape[2])]

# 1) Global: متوسط تأثير كل feature على كل الـ classes
shap.summary_plot(sv_list, X_shap, plot_type="bar", class_names=list(labels),
                  show=False)
plt.title("SHAP - Mean |impact| per feature (RF + SMOTE)")
plt.tight_layout()
plt.savefig("stage2_rf_smote_shap_bar.png", dpi=150, bbox_inches="tight")
plt.show()

# 2) Beeswarm لكل class
for k, cls in enumerate(labels):
    shap.summary_plot(sv_list[k], X_shap, show=False)
    plt.title(f"SHAP - class: {cls}")
    plt.tight_layout()
    safe = str(cls).replace(" ", "_").replace("/", "_")
    plt.savefig(f"stage2_rf_smote_shap_{safe}.png", dpi=150, bbox_inches="tight")
    plt.show()

# Top features حسب SHAP
mean_abs = np.mean([np.abs(s).mean(axis=0) for s in sv_list], axis=0)
shap_rank = pd.Series(mean_abs, index=X_shap.columns).sort_values(ascending=False)
print("\nTop features by SHAP:\n", shap_rank.head(10))

print("\nSaved: results_stage2_rf_compare.csv, preds_stage2_rf_val.csv, "
      "preds_stage2_rf_smote_val.csv + plots")
