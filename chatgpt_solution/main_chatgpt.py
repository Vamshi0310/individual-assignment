"""
MLNN Individual Assignment (2026A) - ChatGPT-Assisted Pipeline
Author: Vamshi Achana (Student ID: 24179744)

Description:
    End-to-end classification pipeline on MLNN_assignment_data_2026A.xlsx comparing
    Random Forest and XGBoost across two train-test splits (80/20 and 70/30).
    Uses format-preserving data cleaning, leakage-free median imputation, GridSearchCV
    hyperparameter tuning, and generates all EDA and evaluation plots.
"""

import os
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

sns.set_theme(style="whitegrid", context="notebook")


def resolve_paths():
    """Locate dataset and ensure output directory exists regardless of CWD."""
    script_dir = Path(__file__).resolve().parent
    output_dir = script_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    candidate_data_paths = [
        script_dir.parent / "data" / "MLNN_assignment_data_2026A.xlsx",
        script_dir / "MLNN_assignment_data_2026A.xlsx",
        Path.cwd() / "data" / "MLNN_assignment_data_2026A.xlsx",
        Path.cwd() / "MLNN_assignment_data_2026A.xlsx",
    ]
    for path in candidate_data_paths:
        if path.exists():
            return path, output_dir

    raise FileNotFoundError(
        "Could not locate 'MLNN_assignment_data_2026A.xlsx'. "
        "Please place it inside the 'data/' directory."
    )


def load_raw_excel(filepath: Path) -> pd.DataFrame:
    """Load Excel sheet dynamically locating the true header row."""
    raw = pd.read_excel(filepath, header=None, dtype=object)
    header_idx = None
    for idx, row in raw.iterrows():
        row_str = row.astype(str).str.lower()
        if row_str.str.contains("pregnancies").any():
            header_idx = idx
            break

    if header_idx is None:
        raise ValueError("Header row containing 'Pregnancies' was not found.")

    df = raw.iloc[header_idx + 1 :].copy()
    df.columns = [str(col).strip() for col in raw.iloc[header_idx]]
    df = df.dropna(how="all").reset_index(drop=True)
    return df


def clean_numeric_entry(val, strip_units_pattern=None):
    """
    Standardize malformed numeric strings without discarding valid observations:
    - Strips surrounding quotes and whitespace
    - Converts word 'zero' to 0
    - Removes unit suffixes (e.g., mg/dL, mmHg, kg/m2)
    - Replaces European comma decimals with dots
    - Maps explicit missing placeholders to NaN
    """
    if pd.isna(val):
        return np.nan

    s = str(val).strip().strip('"').strip("'").strip()
    if s == "" or s.lower() in {"?", "n/a", "na", "missing", "null", "none", "nan"}:
        return np.nan

    if s.lower() == "zero":
        return 0.0

    if strip_units_pattern:
        s = re.sub(strip_units_pattern, "", s, flags=re.IGNORECASE).strip()

    s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return np.nan


def standardize_target(val):
    """Map heterogeneous binary target representations to 0 and 1."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    positive_tokens = {"1", "1.0", "positive", "pos", "yes", "true"}
    negative_tokens = {"0", "0.0", "negative", "neg", "no", "false"}
    if s in positive_tokens:
        return 1
    if s in negative_tokens:
        return 0
    return np.nan


def preprocess_dataset(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Clean column names, parse malformed values, handle invalid zeros/outliers, and deduplicate."""
    rename_map = {
        "Pregnancies": "Pregnancies",
        "glucose_level (mg/dL)": "Glucose",
        "Blood Pressure": "BloodPressure",
        "SKIN_THICKNESS": "SkinThickness",
        "Insulin (mu U/ml)": "Insulin",
        "BMI": "BMI",
        "Diabetes_Pedigree_Func": "DiabetesPedigreeFunction",
        "Age": "Age",
        "Outcome / Target": "Outcome",
    }
    df = df_raw.rename(columns=rename_map).copy()

    # Parse malformed strings into numeric values
    df["Pregnancies"] = df["Pregnancies"].apply(clean_numeric_entry)
    df["Glucose"] = df["Glucose"].apply(lambda x: clean_numeric_entry(x, r"mg/dL"))
    df["BloodPressure"] = df["BloodPressure"].apply(lambda x: clean_numeric_entry(x, r"mmHg"))
    df["SkinThickness"] = df["SkinThickness"].apply(clean_numeric_entry)
    df["Insulin"] = df["Insulin"].apply(clean_numeric_entry)
    df["BMI"] = df["BMI"].apply(lambda x: clean_numeric_entry(x, r"kg/m2"))
    df["DiabetesPedigreeFunction"] = df["DiabetesPedigreeFunction"].apply(clean_numeric_entry)
    df["Age"] = df["Age"].apply(clean_numeric_entry)
    df["Outcome"] = df["Outcome"].apply(standardize_target)

    # Drop rows only if target itself is missing
    df = df.dropna(subset=["Outcome"]).copy()
    df["Outcome"] = df["Outcome"].astype(int)

    # Remove exact duplicates uncovered after format standardization
    dup_count = df.duplicated().sum()
    print(f"[ChatGPT Pipeline] Raw rows: {len(df_raw)} | Exact duplicates removed: {dup_count}")
    df = df.drop_duplicates(keep="first").reset_index(drop=True)

    # Replace sentinel/impossible clinical values with NaN for leakage-free imputation later
    df.loc[df["BloodPressure"] <= 0, "BloodPressure"] = np.nan   # covers -999 and 0 mmHg
    df.loc[df["Glucose"] <= 0, "Glucose"] = np.nan
    df.loc[df["SkinThickness"] <= 0, "SkinThickness"] = np.nan
    df.loc[df["Insulin"] <= 0, "Insulin"] = np.nan
    df.loc[df["BMI"] <= 0, "BMI"] = np.nan
    df.loc[(df["Age"] <= 0) | (df["Age"] > 120), "Age"] = np.nan  # covers -25 and 500

    print(f"[ChatGPT Pipeline] Clean dataset shape: {df.shape}")
    print("[ChatGPT Pipeline] Missing values per feature after clinical validation:")
    print(df.isna().sum())
    return df


def generate_eda_plots(df: pd.DataFrame, output_dir: Path):
    """Create and save at least three well-formatted EDA plots."""
    # Plot 1: Target Class Imbalance
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    counts = df["Outcome"].value_counts().sort_index()
    bars = ax.bar(
        ["Non-Diabetic (0)", "Diabetic (1)"],
        counts.values,
        color=["#4C72B0", "#DD8452"],
        edgecolor="black",
        width=0.55,
    )
    for bar in bars:
        height = bar.get_height()
        pct = 100.0 * height / len(df)
        ax.annotate(
            f"{int(height)} ({pct:.1f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Target Class Distribution (Class Imbalance Check)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Number of Patients", fontsize=11)
    ax.set_ylim(0, max(counts.values) * 1.15)
    plt.tight_layout()
    plt.savefig(output_dir / "chatgpt_eda_class_balance.png", dpi=300)
    plt.close()

    # Plot 2: Input Feature Distributions by Outcome
    features = [c for c in df.columns if c != "Outcome"]
    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    axes = axes.flatten()
    for i, col in enumerate(features):
        sns.histplot(
            data=df,
            x=col,
            hue="Outcome",
            kde=True,
            bins=22,
            palette={0: "#4C72B0", 1: "#DD8452"},
            alpha=0.55,
            ax=axes[i],
        )
        axes[i].set_title(col, fontsize=11, fontweight="bold")
        axes[i].set_xlabel("")
        axes[i].set_ylabel("Count" if i % 4 == 0 else "")
    fig.suptitle("Input Feature Distributions Stratified by Diabetes Outcome", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "chatgpt_eda_feature_distributions.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Plot 3: Pearson Correlation Matrix
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    corr = df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.8, "label": "Pearson r"},
        ax=ax,
    )
    ax.set_title("Feature & Target Correlation Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "chatgpt_eda_correlation_matrix.png", dpi=300)
    plt.close()


def plot_convergence_curves(
    rf_params: dict,
    xgb_params: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    split_label: str,
    output_dir: Path,
):
    """
    Plot training vs. validation log-loss and ROC-AUC as a function of
    epochs / tree iterations (n_estimators) using an internal validation split.
    """
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.20, stratify=y_train, random_state=RANDOM_STATE
    )
    imp = SimpleImputer(strategy="median")
    X_tr_imp = imp.fit_transform(X_tr)
    X_val_imp = imp.transform(X_val)

    # 1. XGBoost boosting rounds convergence
    pos_weight = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    xgb_clean_params = {k.replace("clf__", ""): v for k, v in xgb_params.items()}
    xgb_clean_params["n_estimators"] = 250
    xgb_clean_params["eval_metric"] = ["logloss", "auc"]
    xgb_clean_params["scale_pos_weight"] = pos_weight
    xgb_clean_params["random_state"] = RANDOM_STATE
    xgb_clean_params["n_jobs"] = -1

    xgb_conv = XGBClassifier(**xgb_clean_params)
    xgb_conv.fit(
        X_tr_imp,
        y_tr,
        eval_set=[(X_tr_imp, y_tr), (X_val_imp, y_val)],
        verbose=False,
    )
    evals = xgb_conv.evals_result()
    rounds = np.arange(1, len(evals["validation_0"]["logloss"]) + 1)

    # 2. Random Forest n_estimators convergence via warm_start
    rf_clean_params = {k.replace("clf__", ""): v for k, v in rf_params.items()}
    rf_clean_params.pop("n_estimators", None)
    rf_clean_params["warm_start"] = True
    rf_clean_params["class_weight"] = "balanced"
    rf_clean_params["random_state"] = RANDOM_STATE
    rf_clean_params["n_jobs"] = -1

    rf_steps = list(range(10, 260, 10))
    rf_tr_loss, rf_val_loss, rf_tr_auc, rf_val_auc = [], [], [], []
    rf_conv = RandomForestClassifier(n_estimators=10, **rf_clean_params)

    for n_est in rf_steps:
        rf_conv.set_params(n_estimators=n_est)
        rf_conv.fit(X_tr_imp, y_tr)
        tr_prob = rf_conv.predict_proba(X_tr_imp)[:, 1]
        val_prob = rf_conv.predict_proba(X_val_imp)[:, 1]
        rf_tr_loss.append(log_loss(y_tr, tr_prob))
        rf_val_loss.append(log_loss(y_val, val_prob))
        rf_tr_auc.append(roc_auc_score(y_tr, tr_prob))
        rf_val_auc.append(roc_auc_score(y_val, val_prob))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # XGB Log-loss
    axes[0, 0].plot(rounds, evals["validation_0"]["logloss"], label="Train Log-Loss", color="#1f77b4")
    axes[0, 0].plot(rounds, evals["validation_1"]["logloss"], label="Validation Log-Loss", color="#d62728")
    axes[0, 0].set_title(f"XGBoost Log-Loss vs. Epochs ({split_label})", fontweight="bold")
    axes[0, 0].set_xlabel("Boosting Round (Epoch)")
    axes[0, 0].set_ylabel("Log-Loss")
    axes[0, 0].legend()

    # XGB AUC
    axes[0, 1].plot(rounds, evals["validation_0"]["auc"], label="Train ROC-AUC", color="#1f77b4")
    axes[0, 1].plot(rounds, evals["validation_1"]["auc"], label="Validation ROC-AUC", color="#d62728")
    axes[0, 1].set_title(f"XGBoost ROC-AUC vs. Epochs ({split_label})", fontweight="bold")
    axes[0, 1].set_xlabel("Boosting Round (Epoch)")
    axes[0, 1].set_ylabel("ROC-AUC")
    axes[0, 1].legend()

    # RF Log-loss
    axes[1, 0].plot(rf_steps, rf_tr_loss, marker="o", markersize=3, label="Train Log-Loss", color="#2ca02c")
    axes[1, 0].plot(rf_steps, rf_val_loss, marker="s", markersize=3, label="Validation Log-Loss", color="#ff7f0e")
    axes[1, 0].set_title(f"Random Forest Log-Loss vs. Trees ({split_label})", fontweight="bold")
    axes[1, 0].set_xlabel("Number of Trees (n_estimators)")
    axes[1, 0].set_ylabel("Log-Loss")
    axes[1, 0].legend()

    # RF AUC
    axes[1, 1].plot(rf_steps, rf_tr_auc, marker="o", markersize=3, label="Train ROC-AUC", color="#2ca02c")
    axes[1, 1].plot(rf_steps, rf_val_auc, marker="s", markersize=3, label="Validation ROC-AUC", color="#ff7f0e")
    axes[1, 1].set_title(f"Random Forest ROC-AUC vs. Trees ({split_label})", fontweight="bold")
    axes[1, 1].set_xlabel("Number of Trees (n_estimators)")
    axes[1, 1].set_ylabel("ROC-AUC")
    axes[1, 1].legend()

    plt.tight_layout()
    safe_tag = split_label.replace("/", "_")
    plt.savefig(output_dir / f"chatgpt_convergence_{safe_tag}.png", dpi=300)
    plt.close()


def evaluate_and_plot_split(df: pd.DataFrame, test_size: float, output_dir: Path):
    """Tune, train, and evaluate RF and XGBoost for a given train-test split fraction."""
    split_label = f"{int((1 - test_size) * 100)}/{int(test_size * 100)}"
    X = df.drop(columns=["Outcome"])
    y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    # Random Forest Pipeline & GridSearchCV
    rf_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    rf_grid = {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [4, 6, 8, None],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
    }
    rf_search = GridSearchCV(rf_pipe, rf_grid, cv=cv, scoring="roc_auc", n_jobs=-1)
    rf_search.fit(X_train, y_train)

    # XGBoost Pipeline & GridSearchCV
    xgb_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", XGBClassifier(
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])
    xgb_grid = {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [3, 4, 5],
        "clf__learning_rate": [0.03, 0.05, 0.1],
        "clf__subsample": [0.8, 1.0],
        "clf__colsample_bytree": [0.8, 1.0],
    }
    xgb_search = GridSearchCV(xgb_pipe, xgb_grid, cv=cv, scoring="roc_auc", n_jobs=-1)
    xgb_search.fit(X_train, y_train)

    plot_convergence_curves(
        rf_search.best_params_, xgb_search.best_params_, X_train, y_train, split_label, output_dir
    )

    models = {"Random Forest": rf_search.best_estimator_, "XGBoost": xgb_search.best_estimator_}
    results = []

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for idx, (name, model) in enumerate(models.items()):
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        results.append({
            "GenAI_Tool": "ChatGPT",
            "Split": split_label,
            "Model": name,
            "CV_ROC_AUC": round(rf_search.best_score_ if name == "Random Forest" else xgb_search.best_score_, 4),
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
            "F1_Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
            "ROC_AUC": round(roc_auc_score(y_test, y_prob), 4),
            "PR_AUC": round(average_precision_score(y_test, y_prob), 4),
            "Test_LogLoss": round(log_loss(y_test, y_prob), 4),
            "Best_Params": str(rf_search.best_params_ if name == "Random Forest" else xgb_search.best_params_),
        })

        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues" if idx == 0 else "Oranges",
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["Actual 0", "Actual 1"],
            cbar=False,
            ax=axes[idx],
        )
        axes[idx].set_title(f"{name} Confusion Matrix ({split_label})", fontweight="bold")
        axes[idx].set_ylabel("Actual Label")
        axes[idx].set_xlabel("Predicted Label")

    plt.tight_layout()
    plt.savefig(output_dir / f"chatgpt_confusion_matrices_{split_label.replace('/', '_')}.png", dpi=300)
    plt.close()

    # Feature importance plot for best models on 80/20 split
    if split_label == "80/20":
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        feature_names = X.columns
        for idx, (name, model) in enumerate(models.items()):
            importances = model.named_steps["clf"].feature_importances_
            order = np.argsort(importances)
            axes[idx].barh(feature_names[order], importances[order], color="#4C72B0" if idx == 0 else "#DD8452")
            axes[idx].set_title(f"{name} Feature Importance (80/20)", fontweight="bold")
            axes[idx].set_xlabel("Relative Importance")
        plt.tight_layout()
        plt.savefig(output_dir / "chatgpt_feature_importance_80_20.png", dpi=300)
        plt.close()

    return results


def main():
    data_path, output_dir = resolve_paths()
    df_raw = load_raw_excel(data_path)
    df_clean = preprocess_dataset(df_raw)

    generate_eda_plots(df_clean, output_dir)

    all_results = []
    for test_size in [0.20, 0.30]:
        all_results.extend(evaluate_and_plot_split(df_clean, test_size, output_dir))

    summary_df = pd.DataFrame(all_results)
    summary_df.to_csv(output_dir / "chatgpt_results_summary.csv", index=False)
    print("\n=== ChatGPT Pipeline Final Results ===")
    print(summary_df.drop(columns=["Best_Params"]).to_string(index=False))


if __name__ == "__main__":
    main()