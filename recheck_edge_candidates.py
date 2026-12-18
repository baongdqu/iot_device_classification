"""Compare the current Top 5 and Top 8 Decision Tree candidates on 16-09-27.

The experiment trains on 16-09-23 through 16-09-26 and uses 16-09-27 as a
new chronological selection day. It uses the existing search parameters and
feature ranking, fits preprocessing only on training days, and leaves the
current preprocessing files and model artifacts untouched.
"""

import json
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

import preprocess


BASE_DIR = Path(__file__).resolve().parent
TRAIN_FILES = [
    "16-09-23.csv",
    "16-09-24.csv",
    "16-09-25.csv",
    "16-09-26.csv",
]
SELECTION_DAY = "16-09-27.csv"
RANDOM_STATE = 42


def fixed_class_metrics(y_true, y_pred, labels):
    """Compute metrics without warnings for classes absent from the day."""
    class_f1 = []
    class_f1_present = []
    weighted_f1_numerator = 0.0
    balanced_recall = []
    total_support = len(y_true)

    for label in labels:
        true_positive = int(np.count_nonzero((y_true == label) & (y_pred == label)))
        false_positive = int(np.count_nonzero((y_true != label) & (y_pred == label)))
        false_negative = int(np.count_nonzero((y_true == label) & (y_pred != label)))
        support = true_positive + false_negative
        denominator = 2 * true_positive + false_positive + false_negative
        score = 2 * true_positive / denominator if denominator else 0.0
        class_f1.append(score)
        if support:
            class_f1_present.append(score)
            balanced_recall.append(true_positive / support)
            weighted_f1_numerator += score * support

    return {
        "Accuracy (%)": round(float(np.mean(y_true == y_pred)) * 100, 2),
        "Macro F1 (21 classes) (%)": round(float(np.mean(class_f1)) * 100, 2),
        "Macro F1 (present classes) (%)": round(
            float(np.mean(class_f1_present)) * 100, 2
        ),
        "Balanced Accuracy (%)": round(float(np.mean(balanced_recall)) * 100, 2),
        "Weighted F1 (%)": round(
            weighted_f1_numerator / total_support * 100, 2
        ),
    }


def main():
    temporary_root = BASE_DIR / "tmp"
    temporary_root.mkdir(exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix="edge_candidate_recheck_", dir=temporary_root
    ) as temporary_dir:
        temporary_path = Path(temporary_dir)
        preprocessed_path = temporary_path / "data_preprocessed"

        preprocess.TRAIN_FILES = TRAIN_FILES
        preprocess.TEST_FILES = [SELECTION_DAY]
        preprocess.OUTPUT_DIR = str(preprocessed_path)
        preprocess.main()

        train_df = pd.read_csv(preprocessed_path / "train.csv")
        test_df = pd.read_csv(preprocessed_path / "test.csv")
        with (preprocessed_path / "dataset_metadata.json").open(
            encoding="utf-8"
        ) as metadata_file:
            metadata = json.load(metadata_file)
        with (BASE_DIR / "models" / "edge_model_metadata.json").open(
            encoding="utf-8"
        ) as model_metadata_file:
            model_metadata = json.load(model_metadata_file)

        feature_ranking = pd.read_csv(
            BASE_DIR / "reports" / "feature_importance_fit_23_24.csv"
        )["Feature"].tolist()
        feature_sets = {
            "Top 5": feature_ranking[:5],
            "Top 8": feature_ranking[:8],
        }
        scaled_columns = metadata["scaled_columns"]
        labels = np.arange(len(metadata["device_classes"]))
        active_test_labels = np.unique(test_df["device_label"].to_numpy())
        y_train = train_df["device_label"].to_numpy()
        y_test = test_df["device_label"].to_numpy()
        rows = []

        for candidate, features in feature_sets.items():
            columns = [f"{feature}_scaled" for feature in features]
            if not set(columns).issubset(scaled_columns):
                raise ValueError(f"Unknown scaled feature in {candidate}: {columns}")

            model = DecisionTreeClassifier(
                **model_metadata["best_params"],
                random_state=RANDOM_STATE,
            )
            model.fit(train_df[columns].to_numpy(), y_train)
            predictions = model.predict(test_df[columns].to_numpy())
            metrics = fixed_class_metrics(y_test, predictions, labels)

            model_path = temporary_path / f"{candidate.lower().replace(' ', '_')}.joblib"
            joblib.dump(model, model_path)
            rows.append(
                {
                    "Candidate": candidate,
                    "Train days": ", ".join(TRAIN_FILES),
                    "Selection day": SELECTION_DAY,
                    "Train samples": len(train_df),
                    "Selection samples": len(test_df),
                    "Classes represented in selection": len(active_test_labels),
                    **metrics,
                    "Feature count": len(features),
                    "Features": ", ".join(features),
                    "Tree depth": model.get_depth(),
                    "Tree leaves": model.get_n_leaves(),
                    "Artifact size (KiB)": round(
                        os.path.getsize(model_path) / 1024, 1
                    ),
                    "Decision Tree parameters": json.dumps(
                        model_metadata["best_params"], sort_keys=True
                    ),
                }
            )

        result_path = BASE_DIR / "reports" / "edge_candidate_recheck_day27.csv"
        pd.DataFrame(rows).to_csv(result_path, index=False)

    print(f"Saved candidate comparison: {result_path}")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
