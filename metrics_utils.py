"""Shared metric helpers for a fixed, explicit class universe."""

from sklearn.metrics import f1_score


def macro_f1_score_fixed_labels(y_true, y_pred, labels):
    """Return macro F1 over every supplied label, including absent classes.

    Classes with no true samples and no predictions receive an F1 of zero and
    remain in the macro average. Pass encoded IDs from dataset metadata so
    benchmark, tuning, and notebook results use the same class universe.
    """
    fixed_labels = list(labels)
    if not fixed_labels:
        raise ValueError("labels must contain at least one class")
    if len(set(fixed_labels)) != len(fixed_labels):
        raise ValueError("labels must not contain duplicates")

    return f1_score(
        y_true,
        y_pred,
        labels=fixed_labels,
        average="macro",
        zero_division=0,
    )
