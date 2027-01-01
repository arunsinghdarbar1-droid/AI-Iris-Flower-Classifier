# AI Iris Flower Classifier

A small supervised machine learning demo using scikit-learn's built-in Iris dataset and a Random Forest classifier. The model trains on 80% of the dataset and reports accuracy on a stratified 20% holdout.

## Requirements

- Python 3.11 is the version exercised by the repository's GitHub Actions workflow.
- Dependencies listed in `requirements.txt`.

## Run a prediction

Install the project dependency:

```bash
python -m pip install -r requirements.txt
```

Pass four measurements in centimetres, in this order: sepal length, sepal width, petal length and petal width.

```bash
python app.py 5.1 3.5 1.4 0.2
```

For machine-readable output:

```bash
python app.py 5.1 3.5 1.4 0.2 --json
```

The JSON response contains the predicted species, the model's predicted-class probability, holdout accuracy, macro precision/recall/F1, the confusion matrix with its class order, and the submitted measurements. The probability is the Random Forest's `predict_proba` output; it is not a calibrated guarantee that a prediction is correct.

## Evaluation protocol

The training function uses scikit-learn's built-in Iris dataset and a reproducible stratified train/test split:

- Test fraction: 20%
- Split seed: `random_state=42`
- Classifier: `RandomForestClassifier(n_estimators=100, random_state=42)`
- Reported metric: accuracy on the held-out test split

The test suite checks that this fixed holdout accuracy is at least 0.85. The command also reports macro-averaged precision, recall and F1, plus a 3×3 confusion matrix in Setosa / Versicolor / Virginica order. These metrics are computed on the same 30-flower holdout; they are useful for inspecting class-level errors but are not independent validation. The holdout contains only 30 flowers, so this is a small educational check rather than evidence of production performance. A single split does not show how the model performs across every possible sample.

## Input validation

All four measurements must be finite numbers greater than 0 and no more than 30 cm. The upper bound is a generous input sanity check, not a learned biological limit. Invalid values are rejected by the command-line parser.

## Tests

Install development dependencies and run the automated tests:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The tests cover a known Setosa example, JSON output structure and evaluation-metric shape/ranges, invalid measurements and a minimum holdout-accuracy regression check.

## Scope and limitations

This is an educational classifier, not a production or medical tool. It uses the small built-in Iris dataset, a single fixed holdout split and one Random Forest configuration. It does not include cross-validation, hyperparameter tuning, model calibration or a confusion-matrix report.
