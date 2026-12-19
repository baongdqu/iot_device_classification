"""
Stage 3.1: Time-aware hyperparameter tuning and feature pruning (20-Day Dataset)

Protocol:
- Search / fit on 14 days (16-09-23 through 16-10-06).
- Validate on 3 days (16-10-07 through 16-10-09).
- Refit selected models on 17 days (Train + Val).
- Evaluate on 3 days Hold-out Test (16-10-10 through 16-10-12).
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

FIT_DAYS = [
    "16-09-23.csv", "16-09-24.csv", "16-09-25.csv", "16-09-26.csv",
    "16-09-27.csv", "16-09-28.csv", "16-09-29.csv", "16-09-30.csv",
    "16-10-01.csv", "16-10-02.csv", "16-10-03.csv", "16-10-04.csv",
    "16-10-05.csv", "16-10-06.csv"
]
VAL_DAYS = [
    "16-10-07.csv", "16-10-08.csv", "16-10-09.csv"
]
TEST_DAYS = [
    "16-10-10.csv", "16-10-11.csv", "16-10-12.csv"
]


class ForwardDaySplit:
    """Expanding-window splitter that never trains on a later day."""

    def __init__(self, day_order):
        self.day_order = list(day_order)
        self.step = max(1, len(self.day_order) // 5)
        self.splits = list(range(self.step, len(self.day_order), self.step))

    def get_n_splits(self, X=None, y=None, groups=None):
        return len(self.splits)

    def split(self, X, y=None, groups=None):
        if groups is None:
            raise ValueError("ForwardDaySplit requires source_file groups.")

        groups = np.asarray(groups)
        for split_index in self.splits:
            train_days = self.day_order[:split_index]
            val_days = self.day_order[split_index:split_index + self.step]

            train_indices = np.flatnonzero(np.isin(groups, train_days))
            val_indices = np.flatnonzero(np.isin(groups, val_days))

            if len(train_indices) == 0 or len(val_indices) == 0:
                continue
            yield train_indices, val_indices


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
    """Search using ForwardDaySplit CV on Train set."""
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=parameter_space,
        n_iter=3,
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
        f"[*] {name}: best Macro F1 on CV = "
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
    print("TIME-AWARE HYPERPARAMETER TUNING & FEATURE PRUNING (20-DAY DATASET)")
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
    val_df = train_df[train_df["source_file"].isin(VAL_DAYS)].copy()

    if fit_df.empty or val_df.empty:
        raise ValueError(
            "Could not form the fit (14d) and validation (3d) sets. "
            "Check source_file in train.csv."
        )

    print(f"Fit days ({len(FIT_DAYS)}d): {len(fit_df):,} windows")
    print(f"Validation days ({len(VAL_DAYS)}d): {len(val_df):,} windows")
    print(f"Final test days ({len(TEST_DAYS)}d): {len(test_df):,} windows")

    X_fit = fit_df[scaled_cols].to_numpy()
    y_fit = fit_df["device_label"].to_numpy()
    fit_groups = fit_df["source_file"].to_numpy()

    # Subsample 150k rows for fast hyperparameter CV search
    if len(fit_df) > 150000:
        np.random.seed(RANDOM_STATE)
        sub_idx = np.random.choice(len(fit_df), 150000, replace=False)
        X_fit_sub, y_fit_sub, fit_groups_sub = X_fit[sub_idx], y_fit[sub_idx], fit_groups[sub_idx]
    else:
        X_fit_sub, y_fit_sub, fit_groups_sub = X_fit, y_fit, fit_groups

    X_val = val_df[scaled_cols].to_numpy()
    y_val = val_df["device_label"].to_numpy()

    # Tune full-feature models
    rf_parameters = {
        "n_estimators": [50, 80],
        "max_depth": [15, 20],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
        "max_features": ["sqrt", 0.8],
        "class_weight": [None, "balanced_subsample"],
    }
    dt_parameters = {
        "max_depth": [12, 15, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 5],
        "max_features": [None, "sqrt", 0.8],
        "class_weight": [None, "balanced"],
        "criterion": ["gini", "entropy"],
    }

    rf_search, rf_cv_results = run_random_search(
        "Random Forest Full 15",
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
        rf_parameters,
        X_fit_sub,
        y_fit_sub,
        fit_groups_sub,
        device_labels,
    )
    dt_search, dt_cv_results = run_random_search(
        "Decision Tree Full 15",
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        dt_parameters,
        X_fit_sub,
        y_fit_sub,
        fit_groups_sub,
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
                "Validation days": f"{VAL_DAYS[0]}..{VAL_DAYS[-1]}",
                "Search Macro F1 (%)": round(search.best_score_ * 100, 2),
                "Validation Accuracy (%)": val_metrics["Accuracy (%)"],
                "Validation Macro F1 (%)": val_metrics["Macro F1 (%)"],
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

    # Rank features using a Random Forest fitted on 14d Train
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

    print("\n[*] Feature importance from 14d Train set:")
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
    print("\n[*] Compare feature sets on 3d Validation set:")
    for set_name, columns in feature_sets.items():
        X_train_subset = fit_df[columns].to_numpy()
        X_val_subset = val_df[columns].to_numpy()

        rf = RandomForestClassifier(
            **rf_search.best_params_,
            random_state=RANDOM_STATE,
            n_jobs=1,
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

    # Validation chart
    fig, ax = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(pruning_df))
    width = 0.2
    series = [
        ("RF Validation Accuracy (%)", "RF Accuracy"),
        ("RF Validation Macro F1 (%)", "RF Macro F1"),
        ("DT Validation Accuracy (%)", "DT Accuracy"),
        ("DT Validation Macro F1 (%)", "DT Macro F1"),
    ]
    colors = ["#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78"]

    for idx, (column, label) in enumerate(series):
        ax.bar(
            positions + (idx - 1.5) * width,
            pruning_df[column],
            width,
            label=label,
            color=colors[idx],
        )

    ax.set_title("Validation Metrics Across Feature Sets (3d Validation Set)")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(positions)
    ax.set_xticklabels(pruning_df["Feature Set"])
    ax.set_ylim(0, 105)
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(
        os.path.join(FIGURES_DIR, "feature_pruning_validation_comparison.png"),
        dpi=200,
    )
    plt.close(fig)

    # Refit final models on Train + Val (17 days) and evaluate on 3d Test set
    X_all = train_df[scaled_cols].to_numpy()
    y_all = train_df["device_label"].to_numpy()

    X_test_full = test_df[scaled_cols].to_numpy()
    y_test = test_df["device_label"].to_numpy()

    final_rf = RandomForestClassifier(
        **rf_search.best_params_,
        random_state=RANDOM_STATE,
        n_jobs=1,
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
    for name, model, X_test_data, fit_seconds in final_test_models:
        metrics = score_model(model, X_test_data, y_test, device_labels)
        final_test_rows.append(
            {
                "Model": name,
                "Test days": f"{TEST_DAYS[0]}..{TEST_DAYS[-1]}",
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
        "validation_days": f"{VAL_DAYS[0]}..{VAL_DAYS[-1]}",
        "validation_accuracy": float(
            top8_validation["DT Validation Accuracy (%)"]
        ),
        "validation_macro_f1": float(
            top8_validation["DT Validation Macro F1 (%)"]
        ),
        "test_days": f"{TEST_DAYS[0]}..{TEST_DAYS[-1]}",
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
