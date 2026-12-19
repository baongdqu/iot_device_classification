"""
Experiment: Addressing Extreme Class Imbalance (20-day Time-based Split)
========================================================================
Compares default vs balanced class/sample weighting on the exact same
time-based split (Train+Val: 14+3 days = 16-09-23..16-10-09, Test: 3 final days
16-10-10..16-10-12) WITHOUT altering the held-out test distribution.
Also evaluates 9-class Category-level classification as a complementary view.

Outputs:
- reports/imbalance_experiment_results.csv
- reports/imbalance_per_class_comparison.csv
"""

import json
import os
import time
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from metrics_utils import macro_f1_score_fixed_labels
from xgboost import XGBClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PREPROCESSED_DIR = os.path.join(BASE_DIR, "data_preprocessed")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
RANDOM_STATE = 42


def evaluate(name, model, X_tr, y_tr, X_te, y_te, labels, sample_weight=None):
    t0 = time.perf_counter()
    if sample_weight is not None:
        model.fit(X_tr, y_tr, sample_weight=sample_weight)
    else:
        model.fit(X_tr, y_tr)
    train_s = time.perf_counter() - t0
    y_pred = model.predict(X_te)
    return (
        {
            "Experiment": name,
            "Accuracy (%)": round(accuracy_score(y_te, y_pred) * 100, 2),
            "Balanced Acc (%)": round(balanced_accuracy_score(y_te, y_pred) * 100, 2),
            "Macro Precision (%)": round(precision_score(y_te, y_pred, labels=labels, average="macro", zero_division=0) * 100, 2),
            "Macro Recall (%)": round(recall_score(y_te, y_pred, labels=labels, average="macro", zero_division=0) * 100, 2),
            "Macro F1 (%)": round(macro_f1_score_fixed_labels(y_te, y_pred, labels) * 100, 2),
            "Weighted F1 (%)": round(f1_score(y_te, y_pred, average="weighted", zero_division=0) * 100, 2),
            "Train Time (s)": round(train_s, 2),
        },
        y_pred,
    )


def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    with open(os.path.join(PREPROCESSED_DIR, "dataset_metadata.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    train_df = pd.read_csv(os.path.join(PREPROCESSED_DIR, "train.csv"))
    test_df = pd.read_csv(os.path.join(PREPROCESSED_DIR, "test.csv"))

    scaled_cols = meta["scaled_columns"]
    device_classes = meta["device_classes"]
    device_labels = np.arange(len(device_classes))
    category_labels = np.arange(len(meta["category_classes"]))

    X_train = train_df[scaled_cols].to_numpy()
    y_train = train_df["device_label"].to_numpy()
    X_test = test_df[scaled_cols].to_numpy()
    y_test = test_df["device_label"].to_numpy()

    bal_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    runs = [
        ("Decision Tree (Default)", DecisionTreeClassifier(max_depth=15, min_samples_split=10, random_state=RANDOM_STATE), None),
        ("Decision Tree (Balanced)", DecisionTreeClassifier(max_depth=15, min_samples_split=10, class_weight="balanced", random_state=RANDOM_STATE), None),
        ("Random Forest (Default)", RandomForestClassifier(n_estimators=100, max_depth=20, random_state=RANDOM_STATE, n_jobs=1), None),
        ("Random Forest (Balanced)", RandomForestClassifier(n_estimators=100, max_depth=20, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1), None),
        ("XGBoost (Default)", XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6, tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1, eval_metric="mlogloss"), None),
        ("XGBoost (Balanced sample_weight)", XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6, tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1, eval_metric="mlogloss"), bal_weights),
    ]

    summary_rows = []
    preds = {}
    for name, mdl, sw in runs:
        print(f"[*] Running {name}...")
        row, y_pred = evaluate(
            name, mdl, X_train, y_train, X_test, y_test,
            labels=device_labels, sample_weight=sw,
        )
        summary_rows.append(row)
        preds[name] = y_pred
        print(f"    -> Acc={row['Accuracy (%)']}% | BalAcc={row['Balanced Acc (%)']}% | Macro F1={row['Macro F1 (%)']}%")

    # Complementary 9-class Category-level Random Forest
    y_tr_cat = train_df["category_label"].to_numpy()
    y_te_cat = test_df["category_label"].to_numpy()
    print("[*] Running Category-level Random Forest (9 classes)...")
    cat_row, _ = evaluate(
        "Random Forest — Category (9 classes)",
        RandomForestClassifier(n_estimators=100, max_depth=20, random_state=RANDOM_STATE, n_jobs=1),
        X_train,
        y_tr_cat,
        X_test,
        y_te_cat,
        labels=category_labels,
    )
    summary_rows.append(cat_row)
    print(f"    -> Acc={cat_row['Accuracy (%)']}% | BalAcc={cat_row['Balanced Acc (%)']}% | Macro F1={cat_row['Macro F1 (%)']}%")

    summary_df = pd.DataFrame(summary_rows)
    out_summary = os.path.join(REPORTS_DIR, "imbalance_experiment_results.csv")
    summary_df.to_csv(out_summary, index=False)
    print(f"\n[✓] Saved summary to {out_summary}")

    # Per-class F1 focus on minority classes + overall
    focus_classes = ["IPhone", "NEST Protect smoke alarm", "Withings Smart scale", "Belkin Wemo switch", "Belkin wemo motion sensor"]
    per_class_rows = []
    for cls_name in focus_classes:
        if cls_name not in device_classes:
            continue
        cls_id = device_classes.index(cls_name)
        train_n = int((y_train == cls_id).sum())
        test_n = int((y_test == cls_id).sum())
        row = {"Device": cls_name, "Train Samples": train_n, "Test Samples": test_n}
        for exp_name, y_pred in preds.items():
            f1 = f1_score(y_test == cls_id, y_pred == cls_id, zero_division=0) * 100
            row[f"{exp_name} F1 (%)"] = round(f1, 2)
        per_class_rows.append(row)

    per_class_df = pd.DataFrame(per_class_rows)
    out_pc = os.path.join(REPORTS_DIR, "imbalance_per_class_comparison.csv")
    per_class_df.to_csv(out_pc, index=False)
    print(f"[✓] Saved per-class comparison to {out_pc}")
    print("\n" + per_class_df.to_string(index=False))


if __name__ == "__main__":
    main()
