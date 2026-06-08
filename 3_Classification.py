import os
os.environ["LOKY_MAX_CPU_COUNT"] = "1"

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, ConfusionMatrixDisplay,
)
import shap

RANDOM_STATE = 42
sns.set_theme(style="whitegrid")
pd.set_option('display.max_columns', None)
# =============================================================================
# 1. Load preprocessed artifacts
# =============================================================================
artifacts = joblib.load("preprocessed_artifacts.joblib")
X_train = artifacts["X_train"]
X_test  = artifacts["X_test"]
y_train = artifacts["y_train"]
y_test  = artifacts["y_test"]
print(f"Train: {X_train.shape}  |  Test: {X_test.shape}")
print(f"Train class balance:\n{y_train.value_counts(normalize=True).round(3)}")

# =============================================================================
# 2. Define candidate models
# =============================================================================
pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=1,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        scale_pos_weight=pos_weight,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
    ),
}

# =============================================================================
# 3. 5-fold stratified cross-validation on the three base models
# =============================================================================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

cv_results = []
for name, model in models.items():
    scores = cross_val_score(
        model, X_train, y_train,
        cv=cv, scoring="roc_auc", n_jobs=1,
    )
    cv_results.append({
        "model":        name,
        "cv_auc_mean":  scores.mean(),
        "cv_auc_std":   scores.std(),
    })

cv_df = pd.DataFrame(cv_results).sort_values("cv_auc_mean", ascending=False)
print("\nCross-validation results (training set):")
print(cv_df.round(4))

# =============================================================================
# 4. Hyperparameter tuning of Random Forest with GridSearchCV
# =============================================================================
rf_grid = {
    "n_estimators":      [200, 300],
    "max_depth":         [None, 6],
    "min_samples_split": [2, 5],
    "max_features":      ["sqrt"],
}

rf_search = GridSearchCV(
    RandomForestClassifier(
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=1,
    ),
    rf_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=1,
    verbose=1,
)
rf_search.fit(X_train, y_train)

print(f"\nBest RF params:  {rf_search.best_params_}")
print(f"Best RF CV AUC:  {rf_search.best_score_:.4f}")

# Capture CV AUC for the tuned model from GridSearchCV internals
tuned_cv_auc_mean = rf_search.best_score_
tuned_cv_auc_std  = rf_search.cv_results_["std_test_score"][rf_search.best_index_]
print(f"Tuned RF CV AUC: {tuned_cv_auc_mean:.4f} +/- {tuned_cv_auc_std:.4f}")

# Add tuned model to models dict and cv_df
models["Random Forest (tuned)"] = rf_search.best_estimator_

tuned_row = pd.DataFrame([{
    "model":       "Random Forest (tuned)",
    "cv_auc_mean": tuned_cv_auc_mean,
    "cv_auc_std":  tuned_cv_auc_std,
}])
cv_df = (pd.concat([cv_df, tuned_row], ignore_index=True)
           .sort_values("cv_auc_mean", ascending=False)
           .reset_index(drop=True))

print("\nFull CV AUC table (including tuned RF):")
print(cv_df.round(4))

# =============================================================================
# 5. Train all models and evaluate on held-out test set
# =============================================================================
final_results = []
fitted        = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    fitted[name] = model

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    final_results.append({
        "model":     name,
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall":    recall_score(y_test, y_pred),
        "f1":        f1_score(y_test, y_pred),
        "roc_auc":   roc_auc_score(y_test, y_proba),
    })

results_df = (pd.DataFrame(final_results)
                .sort_values("roc_auc", ascending=False)
                .reset_index(drop=True))
print("\nTest set performance:")
print(results_df.round(3))
results_df.to_csv("classification_metrics.csv", index=False)

# =============================================================================
# 6. Merge CV AUC into the final results table for the report
# =============================================================================
full_table = results_df.merge(
    cv_df[["model", "cv_auc_mean", "cv_auc_std"]],
    on="model", how="left",
)
full_table["cv_auc_str"] = (
    full_table["cv_auc_mean"].round(4).astype(str)
    + " +/- "
    + full_table["cv_auc_std"].round(4).astype(str)
)
print("\nFull report table:")
print(full_table[["model", "cv_auc_str", "roc_auc",
                  "accuracy", "precision", "recall", "f1"]].round(3))
full_table.to_csv("classification_full_table.csv", index=False)

# =============================================================================
# 7. ROC curves for all models
# =============================================================================
plt.figure(figsize=(7, 6))
for name, model in fitted.items():
    y_proba    = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc         = roc_auc_score(y_test, y_proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves on Held-Out Test Set")
plt.legend(loc="lower right", fontsize=8)
plt.tight_layout()
plt.savefig("fig5_roc_curves.png", dpi=150)
plt.show()

# =============================================================================
# 8. Confusion matrix and classification report for the best model
# =============================================================================
best_name   = results_df.iloc[0]["model"]
best_model  = fitted[best_name]
y_pred_best = best_model.predict(X_test)

print(f"\nBest model: {best_name}")
print(classification_report(y_test, y_pred_best,
                             target_names=["No disease", "Disease"]))

disp = ConfusionMatrixDisplay(
    confusion_matrix(y_test, y_pred_best),
    display_labels=["No Disease", "Disease"],
)
disp.plot(cmap="Blues", values_format="d")
plt.title(f"Confusion Matrix: {best_name}")
plt.tight_layout()
plt.savefig("fig6_confusion_matrix.png", dpi=150)
plt.show()

# =============================================================================
# 9. Feature importance and SHAP values
#    Handles both Logistic Regression and tree-based models
# =============================================================================
if best_name == "Logistic Regression":
    # Coefficients plot (unchanged)
    coef = pd.Series(best_model.coef_[0],
                     index=X_train.columns).sort_values()
    plt.figure(figsize=(8, 6))
    coef.plot.barh()
    plt.title("Logistic Regression Coefficients (Feature Importance)")
    plt.xlabel("Coefficient Value")
    plt.tight_layout()
    plt.savefig("fig7_feature_importance.png", dpi=150)
    plt.show()

    # SHAP using modern Explainer API (more robust across versions)
    explainer   = shap.Explainer(best_model, X_train)
    shap_object = explainer(X_test)

    # Convert to plain float64 array to avoid the rint TypeError
    shap_values = np.array(shap_object.values, dtype=np.float64)

    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig("fig8_shap_summary.png", dpi=150)
    plt.show()

elif "Forest" in best_name or "XGBoost" in best_name:
    # Tree models: use built-in feature importances
    importances = pd.Series(
        best_model.feature_importances_,
        index=X_train.columns,
    ).sort_values()

    plt.figure(figsize=(8, 6))
    importances.plot.barh()
    plt.title(f"Feature Importance: {best_name}")
    plt.tight_layout()
    plt.savefig("fig7_feature_importance.png", dpi=150)
    plt.show()

    # SHAP for tree models
    explainer   = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(X_test)

    # shap_values may be a list (for RF binary) or an array (for XGBoost)
    sv = shap_values[1] if isinstance(shap_values, list) else shap_values
    shap.summary_plot(sv, X_test, show=False)
    plt.tight_layout()
    plt.savefig("fig8_shap_summary.png", dpi=150)
    plt.show()

# =============================================================================
# 10. Save best model and all fitted models
# =============================================================================
joblib.dump(best_model, "best_classifier.joblib")
joblib.dump(fitted,     "all_fitted_classifiers.joblib")

print(f"\nBest model saved: {best_name}")
print("All fitted models saved to all_fitted_classifiers.joblib")
