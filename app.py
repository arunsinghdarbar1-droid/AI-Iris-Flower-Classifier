import argparse
import json
import math

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

# Generous sanity limit; the largest value in the dataset is 7.9 cm.
MAX_CM = 30.0


def measurement(text):
    """Parse one measurement in centimetres, rejecting impossible values."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f'{text!r} is not a number') from None
    if not math.isfinite(value) or not 0 < value <= MAX_CM:
        raise argparse.ArgumentTypeError(f'{text!r} must be above 0 and at most {MAX_CM:g} cm')
    return value


def train():
    """Return the dataset, fitted model, holdout accuracy and evaluation details."""
    data = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42, stratify=data.target)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, labels=[0, 1, 2], average='macro', zero_division=0)
    metrics = {
        'macro_precision': float(precision),
        'macro_recall': float(recall),
        'macro_f1': float(f1),
        'confusion_matrix': confusion_matrix(y_test, predictions, labels=[0, 1, 2]).tolist(),
        'class_order': [str(name) for name in data.target_names],
    }
    return data, model, accuracy_score(y_test, predictions), metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description='Predict an iris species from four measurements (cm).')
    parser.add_argument('measurements', type=measurement, nargs=4,
                        help='Sepal length, sepal width, petal length, petal width')
    parser.add_argument('--json', action='store_true',
                        help='Print the prediction and model metrics as JSON')
    args = parser.parse_args(argv)
    data, model, accuracy, metrics = train()
    prediction = int(model.predict([args.measurements])[0])
    confidence = float(model.predict_proba([args.measurements])[0][prediction])
    result = {
        'prediction': str(data.target_names[prediction]),
        'confidence': confidence,
        'test_accuracy': float(accuracy),
        'evaluation': metrics,
        'measurements_cm': args.measurements,
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f'Test accuracy: {accuracy:.1%}')
        print(f'Macro precision / recall / F1: {metrics["macro_precision"]:.1%} / '
              f'{metrics["macro_recall"]:.1%} / {metrics["macro_f1"]:.1%}')
        print(f'Prediction: {result["prediction"]} (model confidence: {confidence:.1%})')


if __name__ == '__main__':
    main()
