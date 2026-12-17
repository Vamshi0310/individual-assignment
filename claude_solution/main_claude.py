"""
MLNN Individual Assignment (2026A) - Claude-Assisted Pipeline
Author: Vamshi Achana (Student ID: 24179744)

Description:
    Modular, audit-logged ML pipeline on MLNN_assignment_data_2026A.xlsx.
    Implements format-preserving parsing, multivariate IterativeImputer (MICE)
    inside leakage-free pipelines, RandomizedSearchCV hyperparameter tuning,
    epoch-wise loss/AUC convergence analysis, and comparative ROC/PR evaluation
    across 80/20 and 70/30 stratified splits.
"""

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

sns.set_theme(style="ticks", context="notebook")


@dataclass
class CleaningAudit:
    """Tracks every format modification rather than silently dropping records."""
    units_stripped: int = 0
    commas_converted: int = 0
    quotes_stripped: int = 0
    words_converted: int = 0
    explicit_missing: int = 0
    clinical_zeros_flagged: int = 0
    implausible_outliers_flagged: int = 0
    duplicates_removed: int = 0
    details: Dict[str, int] = field(default_factory=dict)


def locate_project_paths() -> Tuple[Path, Path]:
    """Resolve dataset path and output directory safely."""
    script_dir = Path(__file__).resolve().parent
    output_dir = script_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    candidates = [
        script_dir.parent / "data" / "MLNN_assignment_data_2026A.xlsx",
        script_dir / "MLNN_assignment_data_2026A.xlsx",
        Path.cwd() / "data" / "MLNN_assignment_data_2026A.xlsx",
        Path.cwd() / "MLNN_assignment_data_2026A.xlsx",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate, output_dir
    raise FileNotFoundError("Dataset 'MLNN_assignment_data_2026A.xlsx' not found.")


def load_dataset(filepath: Path) -> pd.DataFrame:
    """Load tabular Excel file, detecting the header row automatically."""
    raw = pd.read_excel(filepath, header=None, dtype=object)
    header_row = next(
        (idx for idx, r in raw.iterrows() if r.astype(str).str.contains("Pregnancies", case=False).any()),
        None,
    )
    if header_row is None:
        raise ValueError("Unable to identify dataset header row.")

    df = raw.iloc[header_row + 1 :].copy()
    df.columns = [str(c).strip() for c in raw.iloc[header_row]]
    return df.dropna(how="all").reset_index(drop=True)


def parse_and_audit_dataset(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, CleaningAudit]:
    """Parse dirty formats into clean numeric types while recording an audit trail."""
    audit = CleaningAudit()
    col_map = {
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
    df = df_raw.rename(columns=col_map).copy()
    unit_regex = re.compile(r"(mg/dL|mmHg|kg/m2)", flags=re.IGNORECASE)

    def parse_value(val):
        if pd.isna(val):
            audit.explicit_missing += 1
            return np.nan
        raw_str = str(val).strip()
        if '"' in raw_str or "'" in raw_str:
            audit.quotes_stripped += 1
            raw_str = raw_str.strip('"').strip("'").strip()

        low = raw_str.lower()
        if low in {"", "?", "n/a", "na", "missing", "null", "none", "nan"}:
            audit.explicit_missing += 1
            return np.nan
        if low == "zero":
            audit.words_converted += 1
            return 0.0
        if unit_regex.search(raw_str):
            audit.units_stripped += 1
            raw_str = unit_regex.sub("", raw_str).strip()
        if "," in raw_str:
            audit.commas_converted += 1
            raw_str = raw_str.replace(",", ".")
        try:
            return float(raw_str)
        except ValueError:
            return np.nan

    numeric_cols = [c for c in df.columns if c != "Outcome"]
    for col in numeric_cols:
        df[col] = df[col].apply(parse_value)

    target_map = {
        "1": 1, "1.0": 1, "positive": 1, "pos": 1, "yes": 1, "true": 1,
        "0": 0, "0.0": 0, "negative": 0, "neg": 0, "no": 0, "false": 0,
    }
    df["Outcome"] = df["Outcome"].astype(str).str.strip().str.lower().map(target_map)
    df = df.dropna(subset=["Outcome"]).copy()
    df["Outcome"] = df["Outcome"].astype(int)

    # Deduplicate after standardization to eliminate cross-split data leakage
    audit.duplicates_removed = int(df.duplicated().sum())
    df = df.drop_duplicates(keep="first").reset_index(drop=True)

    # Flag physiological zeros and impossible outliers as NaN for MICE imputation
    for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        mask_zero = df[col] == 0
        audit.clinical_zeros_flagged += int(mask_zero.sum())
        df.loc[mask_zero, col] = np.nan

    outlier_bp = df["BloodPressure"] < 0
    outlier_age = (df["Age"] <= 0) | (df["Age"] > 120)
    audit.implausible_outliers_flagged += int(outlier_bp.sum() + outlier_age.sum())
    df.loc[outlier_bp, "BloodPressure"] = np.nan
    df.loc[outlier_age, "Age"] = np.nan

    print("=== Claude Pipeline Data Audit ===")
    print(f"Quotes stripped: {audit.quotes_stripped} | Units stripped: {audit.units_stripped} | "
          f"Commas fixed: {audit.commas_converted} | 'zero' words parsed: {audit.words_converted}")
    print(f"Duplicates removed: {audit.duplicates_removed} | Clinical zeros flagged: {audit.clinical_zeros_flagged} | "
          f"Impossible outliers flagged (-999/-25/500): {audit.implausible_outliers_flagged}")
    print(f"Final clean shape: {df.shape}")
    return df, audit


def generate_eda_suite(df: pd.DataFrame, output_dir: Path):
    """Generate 4 publication-quality EDA plots."""
    # 1. Class Imbalance & Missingness Overview
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    counts = df["Outcome"].value_counts().sort_index()
    bars = axes[0].bar(["Negative (0)", "Positive (1)"], counts.values, color=["#3B75AF", "#EF8636"], edgecolor="black")
    for b in bars:
        axes[0].text(
            b.get_x() + b.get_width() / 2, b.get_height() + 6,
            f"{int(b.get_height())} ({100*b.get_height()/len(df):.1f}%)",
            ha="center", fontweight="bold"
        )
    axes[0].set_title("Class Balance After Deduplication", fontweight="bold")
    axes[0].set_ylabel("Patient Count")
    axes[0].set_ylim(0, max(counts.values) * 1.15)

    missing_pct = (df.drop(columns=["Outcome"]).isna().mean() * 100).sort_values(ascending=True)
    axes[1].barh(missing_pct.index, missing_pct.values, color="#6A5ACD", edgecolor="black")
    for i, val in enumerate(missing_pct.values):
        axes[1].text(val + 0.5, i, f"{val:.1f}%", va="center", fontsize=9)
    axes[1].set_title("Missingness Rate After Clinical Validation", fontweight="bold")
    axes[1].set_xlabel("Percentage Missing (%)")
    axes[1].set_xlim(0, max(missing_pct.values) * 1.2)
    plt.tight_layout()
    plt.savefig(output_dir / "claude_eda_imbalance_and_missingness.png", dpi=300)
    plt.close()

    # 2. Boxplots by Outcome (Outlier & Separation Inspection)
    features = [c for c in df.columns if c != "Outcome"]
    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    for i, col in enumerate(features):
        sns.boxplot(
            data=df, x="Outcome", y=col, hue="Outcome", legend=False,
            palette={0: "#3B75AF", 1: "#EF8636"}, ax=axes.flatten()[i]
        )
        axes.flatten()[i].set_title(col, fontweight="bold")
        axes.flatten()[i].set_xlabel("Outcome (0=Neg, 1=Pos)")
    fig.suptitle("Feature Distributions & Outliers by Diabetes Outcome", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "claude_eda_boxplots_by_outcome.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Feature Histograms with KDE
    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    for i, col in enumerate(features):
        sns.histplot(
            data=df, x=col, hue="Outcome", kde=True, stat="density", common_norm=False,
            palette={0: "#3B75AF", 1: "#EF8636"}, alpha=0.45, ax=axes.flatten()[i]
        )
        axes.flatten()[i].set_title(f"{col} Density", fontweight="bold")
    fig.suptitle("Normalized Feature Density Curves by Class", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "claude_eda_density_distributions.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 4. Spearman Correlation Matrix (robust to skewed clinical variables)
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    corr = df.corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
        square=True, linewidths=0.5, cbar_kws={"shrink": 0.8, "label": "Spearman rho"}, ax=ax
    )
    ax.set_title("Spearman Rank Correlation Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "claude_eda_correlation_matrix.png", dpi=300)
    plt.close()


def plot_epoch_convergence(
    rf_best: dict, xgb_best: dict, X_train: pd.DataFrame, y_train: pd.Series, split_label: str, output_dir: Path
):
    """Plot training vs. validation Log-Loss and ROC-AUC across iterations/epochs."""
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.20, stratify=y_train, random_state=RANDOM_STATE
    )
    imputer = IterativeImputer(max_iter=15, random_state=RANDOM_STATE)
    X_tr_imp = imputer.fit_transform(X_tr)
    X_val_imp = imputer.transform(X_val)

    pos_weight = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    xgb_kwargs = {k.replace("clf__", ""): v for k, v in xgb_best.items()}
    xgb_kwargs.update({
        "n_estimators": 300,
        "eval_metric": ["logloss", "auc"],
        "scale_pos_weight": pos_weight,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    })
    xgb_model = XGBClassifier(**xgb_kwargs)
    xgb_model.fit(X_tr_imp, y_tr, eval_set=[(X_tr_imp, y_tr), (X_val_imp, y_val)], verbose=False)
    evals = xgb_model.evals_result()
    epochs = np.arange(1, len(evals["validation_0"]["logloss"]) + 1)

    rf_kwargs = {k.replace("clf__", ""): v for k, v in rf_best.items()}
    rf_kwargs.pop("n_estimators", None)
    rf_kwargs.update({"warm_start": True, "class_weight": "balanced", "random_state": RANDOM_STATE, "n_jobs": -1})
    rf_steps = list(range(10, 310, 15))
    rf_tr_ll, rf_val_ll, rf_tr_auc, rf_val_auc = [], [], [], []
    rf_model = RandomForestClassifier(n_estimators=10, **rf_kwargs)

    for n_trees in rf_steps:
        rf_model.set_params(n_estimators=n_trees)
        rf_model.fit(X_tr_imp, y_tr)
        p_tr = rf_model.predict_proba(X_tr_imp)[:, 1]
        p_val = rf_model.predict_proba(X_val_imp)[:, 1]
        rf_tr_ll.append(log_loss(y_tr, p_tr))
        rf_val_ll.append(log_loss(y_val, p_val))
        rf_tr_auc.append(roc_auc_score(y_tr, p_tr))
        rf_val_auc.append(roc_auc_score(y_val, p_val))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes[0, 0].plot(epochs, evals["validation_0"]["logloss"], label="Train", color="#3B75AF")
    axes[0, 0].plot(epochs, evals["validation_1"]["logloss"], label="Validation", color="#D62728")
    axes[0, 0].set_title(f"XGBoost Log-Loss Convergence ({split_label})", fontweight="bold")
    axes[0, 0].set_xlabel("Boosting Epoch")
    axes[0, 0].set_ylabel("Log-Loss")
    axes[0, 0].legend()

    axes[0, 1].plot(epochs, evals["validation_0"]["auc"], label="Train", color="#3B75AF")
    axes[0, 1].plot(epochs, evals["validation_1"]["auc"], label="Validation", color="#D62728")
    axes[0, 1].set_title(f"XGBoost ROC-AUC vs. Epochs ({split_label})", fontweight="bold")
    axes[0, 1].set_xlabel("Boosting Epoch")
    axes[0, 1].set_ylabel("ROC-AUC")
    axes[0, 1].legend()

    axes[1, 0].plot(rf_steps, rf_tr_ll, marker="o", markersize=3, label="Train", color="#2CA02C")
    axes[1, 0].plot(rf_steps, rf_val_ll, marker="s", markersize=3, label="Validation", color="#FF7F0E")
    axes[1, 0].set_title(f"Random Forest Log-Loss Convergence ({split_label})", fontweight="bold")
    axes[1, 0].set_xlabel("Number of Trees (n_estimators)")
    axes[1, 0].set_ylabel("Log-Loss")
    axes[1, 0].legend()

    axes[1, 1].plot(rf_steps, rf_tr_auc, marker="o", markersize=3, label="Train", color="#2CA02C")
    axes[1, 1].plot(rf_steps, rf_val_auc, marker="s", markersize=3, label="Validation", color="#FF7F0E")
    axes[1, 1].set_title(f"Random Forest ROC-AUC vs. Trees ({split_label})", fontweight="bold")
    axes[1, 1].set_xlabel("Number of Trees (n_estimators)")
    axes[1, 1].set_ylabel("ROC-AUC")
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig(output_dir / f"claude_convergence_{split_label.replace('/', '_')}.png", dpi=300)
    plt.close()


def run_split_experiment(df: pd.DataFrame, test_size: float, output_dir: Path) -> List[dict]:
    """Run RandomizedSearchCV tuning, evaluation, confusion matrices, and ROC/PR curves."""
    split_label = f"{int((1 - test_size) * 100)}/{int(test_size * 100)}"
    X = df.drop(columns=["Outcome"])
    y = df["Outcome"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    rf_pipe = Pipeline([
        ("imputer", IterativeImputer(max_iter=15, random_state=RANDOM_STATE)),
        ("clf", RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    rf_dist = {
        "clf__n_estimators": [150, 250, 350],
        "clf__max_depth": [4, 6, 8, 10, None],
        "clf__min_samples_split": [2, 5, 10, 15],
        "clf__min_samples_leaf": [1, 2, 4, 6],
        "clf__max_features": ["sqrt", "log2", 0.6],
    }
    rf_search = RandomizedSearchCV(
        rf_pipe, rf_dist, n_iter=30, cv=cv, scoring="roc_auc", random_state=RANDOM_STATE, n_jobs=-1
    )
    rf_search.fit(X_train, y_train)

    xgb_pipe = Pipeline([
        ("imputer", IterativeImputer(max_iter=15, random_state=RANDOM_STATE)),
        ("clf", XGBClassifier(
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])
    xgb_dist = {
        "clf__n_estimators": [100, 150, 250],
        "clf__max_depth": [2, 3, 4, 5],
        "clf__learning_rate": [0.02, 0.05, 0.08, 0.12],
        "clf__min_child_weight": [1, 3, 5],
        "clf__subsample": [0.7, 0.85, 1.0],
        "clf__colsample_bytree": [0.7, 0.85, 1.0],
        "clf__reg_alpha": [0.0, 0.1, 0.5],
        "clf__reg_lambda": [1.0, 2.0, 5.0],
    }
    xgb_search = RandomizedSearchCV(
        xgb_pipe, xgb_dist, n_iter=35, cv=cv, scoring="roc_auc", random_state=RANDOM_STATE, n_jobs=-1
    )
    xgb_search.fit(X_train, y_train)

    plot_epoch_convergence(
        rf_search.best_params_, xgb_search.best_params_, X_train, y_train, split_label, output_dir
    )

    models = {"Random Forest": rf_search.best_estimator_, "XGBoost": xgb_search.best_estimator_}
    records = []

    # Confusion Matrices + ROC/PR Curves
    fig_cm, ax_cm = plt.subplots(1, 2, figsize=(11, 4.5))
    fig_roc, ax_roc = plt.subplots(1, 2, figsize=(12, 5))

    for idx, (name, model) in enumerate(models.items()):
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        roc_val = roc_auc_score(y_test, y_prob)
        pr_val = average_precision_score(y_test, y_prob)

        records.append({
            "GenAI_Tool": "Claude",
            "Split": split_label,
            "Model": name,
            "CV_ROC_AUC": round(rf_search.best_score_ if name == "Random Forest" else xgb_search.best_score_, 4),
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
            "F1_Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
            "ROC_AUC": round(roc_val, 4),
            "PR_AUC": round(pr_val, 4),
            "Test_LogLoss": round(log_loss(y_test, y_prob), 4),
            "Best_Params": str(rf_search.best_params_ if name == "Random Forest" else xgb_search.best_params_),
        })

        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(
            cm, annot=True, fmt="d",
            cmap="Blues" if idx == 0 else "Greens",
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["Actual 0", "Actual 1"],
            cbar=False, ax=ax_cm[idx],
        )
        ax_cm[idx].set_title(f"{name} Confusion Matrix ({split_label})", fontweight="bold")
        ax_cm[idx].set_ylabel("Actual Label")
        ax_cm[idx].set_xlabel("Predicted Label")

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        ax_roc[0].plot(fpr, tpr, label=f"{name} (AUC = {roc_val:.3f})", linewidth=2)
        ax_roc[1].plot(rec, prec, label=f"{name} (AP = {pr_val:.3f})", linewidth=2)

    fig_cm.tight_layout()
    fig_cm.savefig(output_dir / f"claude_confusion_matrices_{split_label.replace('/', '_')}.png", dpi=300)
    plt.close(fig_cm)

    ax_roc[0].plot([0, 1], [0, 1], "k--", alpha=0.6)
    ax_roc[0].set_title(f"ROC Curves ({split_label})", fontweight="bold")
    ax_roc[0].set_xlabel("False Positive Rate")
    ax_roc[0].set_ylabel("True Positive Rate (Recall)")
    ax_roc[0].legend()

    ax_roc[1].set_title(f"Precision-Recall Curves ({split_label})", fontweight="bold")
    ax_roc[1].set_xlabel("Recall")
    ax_roc[1].set_ylabel("Precision")
    ax_roc[1].legend()

    fig_roc.tight_layout()
    fig_roc.savefig(output_dir / f"claude_roc_pr_curves_{split_label.replace('/', '_')}.png", dpi=300)
    plt.close(fig_roc)

    if split_label == "80/20":
        fig_fi, ax_fi = plt.subplots(1, 2, figsize=(13, 5))
        cols = X.columns
        for idx, (name, model) in enumerate(models.items()):
            imp = model.named_steps["clf"].feature_importances_
            order = np.argsort(imp)
            ax_fi[idx].barh(cols[order], imp[order], color="#3B75AF" if idx == 0 else "#2CA02C")
            ax_fi[idx].set_title(f"{name} Feature Importance (80/20)", fontweight="bold")
            ax_fi[idx].set_xlabel("Relative Importance")
        fig_fi.tight_layout()
        fig_fi.savefig(output_dir / "claude_feature_importance_80_20.png", dpi=300)
        plt.close(fig_fi)

    return records


def main():
    data_path, output_dir = locate_project_paths()
    df_raw = load_dataset(data_path)
    df_clean, _ = parse_and_audit_dataset(df_raw)

    generate_eda_suite(df_clean, output_dir)

    all_records = []
    for test_size in [0.20, 0.30]:
        all_records.extend(run_split_experiment(df_clean, test_size, output_dir))

    summary_df = pd.DataFrame(all_records)
    summary_df.to_csv(output_dir / "claude_results_summary.csv", index=False)
    print("\n=== Claude Pipeline Final Results ===")
    print(summary_df.drop(columns=["Best_Params"]).to_string(index=False))


if __name__ == "__main__":
    main()