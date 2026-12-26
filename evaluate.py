"""Reproducible cross-validation and per-class evaluation for the Iris classifier."""
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score


def _model():
    return RandomForestClassifier(n_estimators=100, random_state=42)


def _cv():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def evaluate():
    """Return stratified five-fold accuracy scores."""
    data = load_iris()
    return cross_val_score(_model(), data.data, data.target, cv=_cv(), scoring="accuracy")


def summarize_predictions(y_true, y_pred, target_names):
    """Return class-wise metrics; labels must be contiguous zero-based class indices."""
    names = list(target_names)
    truth = list(y_true)
    predicted = list(y_pred)

    if not names or any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("target_names must contain at least one non-empty class name")
    if len(set(names)) != len(names):
        raise ValueError("target_names must be unique")
    if not truth or len(truth) != len(predicted):
        raise ValueError("y_true and y_pred must be non-empty and have equal lengths")
    valid_labels = set(range(len(names)))
    if any(label not in valid_labels for label in truth + predicted):
        raise ValueError("prediction labels must match the zero-based target_names indices")

    report = classification_report(
        truth,
        predicted,
        labels=list(range(len(names))),
        target_names=names,
        output_dict=True,
        zero_division=0,
    )
    return {
        "per_class": {
            name: {
                "precision": float(report[name]["precision"]),
                "recall": float(report[name]["recall"]),
                "f1_score": float(report[name]["f1-score"]),
                "support": int(report[name]["support"]),
            }
            for name in names
        },
        "confusion_matrix": confusion_matrix(
            truth, predicted, labels=list(range(len(names)))
        ).tolist(),
        "labels": names,
    }


def main():
    data = load_iris()
    scores = evaluate()
    predictions = cross_val_predict(_model(), data.data, data.target, cv=_cv())
    details = summarize_predictions(data.target, predictions, data.target_names)

    print("Fold accuracies:", ", ".join(f"{score:.1%}" for score in scores))
    print(f"Mean accuracy: {scores.mean():.1%}")
    print(f"Standard deviation: {scores.std():.1%}")
    print("\nPer-class metrics (out-of-fold predictions):")
    for name, metrics in details["per_class"].items():
        print(
            f"{name}: precision={metrics['precision']:.1%}, "
            f"recall={metrics['recall']:.1%}, f1={metrics['f1_score']:.1%}, "
            f"support={metrics['support']}"
        )
    print("\nConfusion matrix (rows=true, columns=predicted):")
    print(details["confusion_matrix"])


if __name__ == "__main__":
    main()
