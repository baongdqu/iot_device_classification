"""
Stage 3.1: Time-aware hyperparameter tuning and feature pruning.

Protocol:
- Search on 16-09-23 -> validate on 16-09-24.
- Compare feature sets on 16-09-25.
- Refit selected models on 16-09-23 through 16-09-25.
- Use 16-09-26 only for the final report.
"""

import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score, make_scorer
from metrics_utils import macro_f1_score_fixed_labels


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PREPROCESSED_DIR = os.path.join(BASE_DIR, "data_preprocessed")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
FIGURES_DIR = os.path.join(REPORTS_DIR, "figures")
MODELS_DIR = os.path.join(BASE_DIR, "models")

RANDOM_STATE = 42
FIT_DAYS = ["16-09-23.csv", "16-09-24.csv"]
VALIDATION_DAY = "16-09-25.csv"
TEST_DAY = "16-09-26.csv"


class ForwardDaySplit:
    """Expanding-window splitter that never trains on a later day."""

    def __init__(self, day_order):
        self.day_order = list(day_order)

    def get_n_splits(self, X=None, y=None, groups=None):
        return max(0, len(self.day_order) - 1)

    def split(self, X, y=None, groups=None):
        if groups is None:
            raise ValueError("ForwardDaySplit requires source_file groups.")

        groups = np.asarray(groups)
        for split_index in range(1, len(self.day_order)):
            train_days = self.day_order[:split_index]
            validation_day = self.day_order[split_index]

            train_indices = np.flatnonzero(np.isin(groups, train_days))
            validation_indices = np.flatnonzero(groups == validation_day)

            if len(train_indices) == 0 or len(validation_indices) == 0:
                raise ValueError(
                    f"Empty chronological fold: train={train_days}, "
                    f"validation={validation_day}."
                )
            yield train_indices, validation_indices


def score_model(model, X, y_true, labels):
    """Return held-out classification metrics as percentages."""
    predictions = model.predict(X)
    return {
        "Accuracy (%)": round(accuracy_score(y_true, predictions) * 100, 2),
        "Macro F1 (%)": round(
            macro_f1_score_fixed_labels(y_true, predictions, labels) * 100,
            2,
        ),
    }


def run_random_search(name, estimator, parameter_space, X, y, groups, labels):
    """Search on the chronological 23 -> 24 split; refit on both days."""
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=parameter_space,
        n_iter=8,
        scoring=make_scorer(macro_f1_score_fixed_labels, labels=labels),
        cv=ForwardDaySplit(FIT_DAYS),
        random_state=RANDOM_STATE,
        n_jobs=1,
        refit=True,
        verbose=1,
        return_train_score=False,
    )
    search.fit(X, y, groups=groups)
    print(
        f"[*] {name}: best Macro F1 on 16-09-24 = "
        f"{search.best_score_ * 100:.2f}%"
    )
    print(f"    Best parameters: {search.best_params_}")

    cv_results = pd.DataFrame(search.cv_results_)
    cv_results.insert(0, "Model", name)
    return search, cv_results


def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("=" * 72)
    print("TIME-AWARE HYPERPARAMETER TUNING & FEATURE PRUNING")
    print("=" * 72)

    train_df = pd.read_csv(os.path.join(PREPROCESSED_DIR, "train.csv"))
    test_df = pd.read_csv(os.path.join(PREPROCESSED_DIR, "test.csv"))
    with open(
        os.path.join(PREPROCESSED_DIR, "dataset_metadata.json"),
        "r",
        encoding="utf-8",
    ) as f:
        metadata = json.load(f)

    if "source_file" not in train_df.columns:
        raise ValueError(
            "train.csv is missing source_file. Run the updated preprocess.py first."
        )

    scaled_cols = metadata["scaled_columns"]
    raw_feature_cols = metadata["feature_columns"]
    device_labels = np.arange(len(metadata["device_classes"]))

    fit_df = train_df[train_df["source_file"].isin(FIT_DAYS)].copy()
    val_df = train_df[train_df["source_file"] == VALIDATION_DAY].copy()

    if fit_df.empty or val_df.empty:
        raise ValueError(
            "Could not form the 23-24 fit and 25 validation sets. "
            "Check source_file in train.csv."
        )

    present_fit_days = set(fit_df["source_file"].unique())
    if present_fit_days != set(FIT_DAYS):
        raise ValueError(
            f"Expected fit days {FIT_DAYS}, found {sorted(present_fit_days)}."
        )

    print(f"Fit days {FIT_DAYS}: {len(fit_df):,} windows")
    print(f"Validation day {VALIDATION_DAY}: {len(val_df):,} windows")
    print(f"Final test day {TEST_DAY}: {len(test_df):,} windows")

    X_fit = fit_df[scaled_cols].to_numpy()
    y_fit = fit_df["device_label"].to_numpy()
    fit_groups = fit_df["source_file"].to_numpy()

    X_val = val_df[scaled_cols].to_numpy()
    y_val = val_df["device_label"].to_numpy()

    # Tune full-feature models using day 23 for fitting and day 24 for selection.
    rf_parameters = {
        "n_estimators": [100, 150, 200],
        "max_depth": [15, 20, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", 0.8],
        "class_weight": [None, "balanced_subsample"],
    }
    dt_parameters = {
        "max_depth": [8, 12, 15, 20, None],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 2, 5, 10],
        "max_features": [None, "sqrt", 0.8],
        "class_weight": [None, "balanced"],
        "criterion": ["gini", "entropy"],
    }

    rf_search, rf_cv_results = run_random_search(
        "Random Forest Full 15",
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        rf_parameters,
        X_fit,
        y_fit,
        fit_groups,
        device_labels,
    )
    dt_search, dt_cv_results = run_random_search(
        "Decision Tree Full 15",
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        dt_parameters,
        X_fit,
        y_fit,
        fit_groups,
        device_labels,
    )

    cv_results_path = os.path.join(
        REPORTS_DIR, "hyperparameter_search_cv_results.csv"
    )
    pd.concat([rf_cv_results, dt_cv_results], ignore_index=True).to_csv(
        cv_results_path, index=False
    )

    tuning_summary = []
    for name, search in [
        ("Random Forest Full 15", rf_search),
        ("Decision Tree Full 15", dt_search),
    ]:
        val_metrics = score_model(search.best_estimator_, X_val, y_val, device_labels)
        tuning_summary.append(
            {
                "Model": name,
                "Search validation day": "16-09-24.csv",
                "Search Macro F1 (%)": round(search.best_score_ * 100, 2),
                "Day 25 validation Accuracy (%)": val_metrics["Accuracy (%)"],
                "Day 25 validation Macro F1 (%)": val_metrics["Macro F1 (%)"],
                "Best parameters": json.dumps(
                    search.best_params_, ensure_ascii=False
                ),
            }
        )

    pd.DataFrame(tuning_summary).to_csv(
        os.path.join(REPORTS_DIR, "hyperparameter_tuning_validation_results.csv"),
        index=False,
    )
    joblib.dump(
        rf_search.best_estimator_,
        os.path.join(MODELS_DIR, "random_forest_tuned_fit_23_24.joblib"),
    )
    joblib.dump(
        dt_search.best_estimator_,
        os.path.join(MODELS_DIR, "decision_tree_tuned_fit_23_24.joblib"),
    )

    # Rank features using a Random Forest fitted only on days 23-24.
    importances = rf_search.best_estimator_.feature_importances_
    ranked_indices = np.argsort(importances)[::-1]

    importance_df = pd.DataFrame(
        {
            "Feature": [raw_feature_cols[i] for i in ranked_indices],
            "Importance": [float(importances[i]) for i in ranked_indices],
        }
    )
    importance_df.to_csv(
        os.path.join(REPORTS_DIR, "feature_importance_fit_23_24.csv"),
        index=False,
    )

    print("\n[*] Feature importance from fit days 23-24:")
    for rank, idx in enumerate(ranked_indices, start=1):
        print(
            f"    {rank:2d}. {raw_feature_cols[idx]:20s} "
            f"({importances[idx]:.4f})"
        )

    feature_sets = {
        "Full 15 Features": list(scaled_cols),
        "Top 8 Features": [scaled_cols[i] for i in ranked_indices[:8]],
        "Top 5 Minimal Features": [scaled_cols[i] for i in ranked_indices[:5]],
    }

    pruning_rows = []
    print("\n[*] Compare feature sets on validation day 25:")
    for set_name, columns in feature_sets.items():
        X_train_subset = fit_df[columns].to_numpy()
        X_val_subset = val_df[columns].to_numpy()

        rf = RandomForestClassifier(
            **rf_search.best_params_,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        start = time.time()
        rf.fit(X_train_subset, y_fit)
        rf_fit_seconds = time.time() - start
        rf_metrics = score_model(rf, X_val_subset, y_val, device_labels)

        dt = DecisionTreeClassifier(
            **dt_search.best_params_,
            random_state=RANDOM_STATE,
        )
        start = time.time()
        dt.fit(X_train_subset, y_fit)
        dt_fit_seconds = time.time() - start
        dt_metrics = score_model(dt, X_val_subset, y_val, device_labels)

        selected_names = [
            raw_feature_cols[scaled_cols.index(column)] for column in columns
        ]
        pruning_rows.append(
            {
                "Feature Set": set_name,
                "Num Features": len(columns),
                "Features": json.dumps(selected_names, ensure_ascii=False),
                "RF Validation Accuracy (%)": rf_metrics["Accuracy (%)"],
                "RF Validation Macro F1 (%)": rf_metrics["Macro F1 (%)"],
                "DT Validation Accuracy (%)": dt_metrics["Accuracy (%)"],
                "DT Validation Macro F1 (%)": dt_metrics["Macro F1 (%)"],
                "RF Fit Time (s)": round(rf_fit_seconds, 3),
                "DT Fit Time (s)": round(dt_fit_seconds, 3),
            }
        )
        print(
            f"    {set_name}: DT val Acc={dt_metrics['Accuracy (%)']:.2f}%, "
            f"Macro F1={dt_metrics['Macro F1 (%)']:.2f}%"
        )

    pruning_df = pd.DataFrame(pruning_rows)
    pruning_df.to_csv(
        os.path.join(REPORTS_DIR, "feature_pruning_validation_results.csv"),
        index=False,
    )

    # Validation-only chart; day 26 is not used to choose the feature set.
    fig, ax = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(pruning_df))
    width = 0.2
    series = [
        ("RF Validation Accuracy (%)", "RF Accuracy"),
        ("RF Validation Macro F1 (%)", "RF Macro F1"),
        ("DT Validation Accuracy (%)", "DT Accuracy"),
        ("DT Validation Macro F1 (%)", "DT Macro F1"),
    ]
    for offset, (column, label) in enumerate(series):
        ax.bar(
            positions + (offset - 1.5) * width,
            pruning_df[column],
            width,
            label=label,
        )

    ax.set_ylabel("Score (%)")
    ax.set_title("Feature pruning comparison on validation day 25")
    ax.set_xticks(positions)
    ax.set_xticklabels(pruning_df["Feature Set"])
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig(
        os.path.join(FIGURES_DIR, "feature_pruning_validation_comparison.png"),
        dpi=300,
    )
    plt.close()

    # Refit on all training days, then evaluate each final candidate on day 26.
    X_all = train_df[scaled_cols].to_numpy()
    y_all = train_df["device_label"].to_numpy()
    X_test_full = test_df[scaled_cols].to_numpy()
    y_test = test_df["device_label"].to_numpy()

    final_rf = RandomForestClassifier(
        **rf_search.best_params_,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    final_dt = DecisionTreeClassifier(
        **dt_search.best_params_,
        random_state=RANDOM_STATE,
    )

    start = time.time()
    final_rf.fit(X_all, y_all)
    rf_final_fit_seconds = time.time() - start

    start = time.time()
    final_dt.fit(X_all, y_all)
    dt_final_fit_seconds = time.time() - start

    top8_columns = feature_sets["Top 8 Features"]
    X_all_top8 = train_df[top8_columns].to_numpy()
    X_test_top8 = test_df[top8_columns].to_numpy()

    edge_dt = DecisionTreeClassifier(
        **dt_search.best_params_,
        random_state=RANDOM_STATE,
    )
    start = time.time()
    edge_dt.fit(X_all_top8, y_all)
    edge_final_fit_seconds = time.time() - start

    joblib.dump(
        final_rf,
        os.path.join(MODELS_DIR, "random_forest_tuned_full15.joblib"),
    )
    joblib.dump(
        final_dt,
        os.path.join(MODELS_DIR, "decision_tree_tuned_full15.joblib"),
    )
    edge_model_path = os.path.join(MODELS_DIR, "edge_decision_tree_top8.joblib")
    joblib.dump(edge_dt, edge_model_path)

    final_test_models = [
        ("Tuned Random Forest Full 15", final_rf, X_test_full, rf_final_fit_seconds),
        ("Tuned Decision Tree Full 15", final_dt, X_test_full, dt_final_fit_seconds),
        ("Tuned Decision Tree Top 8 Edge", edge_dt, X_test_top8, edge_final_fit_seconds),
    ]

    final_test_rows = []
    for name, model, X_test, fit_seconds in final_test_models:
        metrics = score_model(model, X_test, y_test, device_labels)
        final_test_rows.append(
            {
                "Model": name,
                "Test day": TEST_DAY,
                **metrics,
                "Final fit time (s)": round(fit_seconds, 3),
            }
        )
        print(
            f"[*] Final test {name}: Accuracy={metrics['Accuracy (%)']:.2f}%, "
            f"Macro F1={metrics['Macro F1 (%)']:.2f}%"
        )

    pd.DataFrame(final_test_rows).to_csv(
        os.path.join(REPORTS_DIR, "hyperparameter_tuning_final_test_results.csv"),
        index=False,
    )

    top8_validation = pruning_df.loc[
        pruning_df["Feature Set"] == "Top 8 Features"
    ].iloc[0]
    top8_names = [
        raw_feature_cols[scaled_cols.index(column)] for column in top8_columns
    ]
    edge_test = next(
        row
        for row in final_test_rows
        if row["Model"] == "Tuned Decision Tree Top 8 Edge"
    )

    edge_metadata = {
        "num_features": len(top8_columns),
        "selected_features": top8_names,
        "scaled_columns": top8_columns,
        "macro_f1_label_count": len(device_labels),
        "macro_f1_definition": (
            "Macro F1 over all device labels from dataset_metadata.json; "
            "labels absent from y_true and y_pred score zero"
        ),
        "validation_day": VALIDATION_DAY,
        "validation_accuracy": float(
            top8_validation["DT Validation Accuracy (%)"]
        ),
        "validation_macro_f1": float(
            top8_validation["DT Validation Macro F1 (%)"]
        ),
        "test_day": TEST_DAY,
        "test_accuracy": float(edge_test["Accuracy (%)"]),
        "test_macro_f1": float(edge_test["Macro F1 (%)"]),
        "file_size_kb": os.path.getsize(edge_model_path) / 1024,
        "best_params": dt_search.best_params_,
    }
    edge_metadata_path = os.path.join(MODELS_DIR, "edge_model_metadata.json")
    if os.path.exists(edge_metadata_path):
        with open(edge_metadata_path, "r", encoding="utf-8") as f:
            previous_edge_metadata = json.load(f)
        if "cpu_benchmark" in previous_edge_metadata:
            edge_metadata["cpu_benchmark"] = previous_edge_metadata["cpu_benchmark"]

    with open(
        edge_metadata_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(edge_metadata, f, indent=4, ensure_ascii=False)

    print("\n[*] Saved search results, validation comparison, tuned models, and Edge Top 8.")
    print(f"    Search CV results: {cv_results_path}")
    print(f"    Edge model size: {edge_metadata['file_size_kb']:.1f} KB")
    print("=" * 72)


if __name__ == "__main__":
    main()
