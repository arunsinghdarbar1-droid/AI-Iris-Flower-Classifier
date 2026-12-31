# AI Iris Flower Classifier

A small supervised machine-learning demo using scikit-learn's built-in Iris dataset and a Random Forest classifier. It predicts a species from four flower measurements and reports a holdout-set accuracy.

## Requirements

- Python 3.11 or newer
- Dependencies in `requirements.txt`

## Install and run

```bash
python -m pip install -r requirements.txt
python app.py 5.1 3.5 1.4 0.2
```

Inputs are **sepal length, sepal width, petal length and petal width**, in that order, measured in centimetres.

For machine-readable output:

```bash
python app.py 5.1 3.5 1.4 0.2 --json
```

The JSON output contains the predicted species, the model's probability for the predicted class, the holdout accuracy and the supplied measurements.

## Evaluation setup

The training routine uses scikit-learn's built-in Iris dataset and a stratified train/test split:

| Setting | Value |
| --- | --- |
| Test fraction | 20% |
| Split random state | 42 |
| Split strategy | Stratified by species |
| Model | `RandomForestClassifier` |
| Number of trees | 100 |
| Model random state | 42 |
| Reported metric | Accuracy on the held-out test split |

The split and model seeds make the demo's run reproducible with compatible dependency versions. The test split contains only 30 flowers, so its accuracy is a small-sample estimate, not evidence of production performance. No generalisation claim is made from this single split.

The JSON `confidence` value is the fitted forest's predicted class probability; it should not be interpreted as a calibrated probability that a prediction is correct.

## Input validation

Each measurement must be finite, greater than 0 and no more than 30 cm. This is a generous sanity bound for the demo, not a claim that all values within that interval are valid Iris measurements.

## Tests

Install the development dependencies and run the test suite:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The tests cover a known example prediction, JSON output shape, invalid measurements and a minimum holdout-accuracy regression guard. The accuracy guard is a deterministic smoke check for this fixed dataset/split, not a substitute for broader model evaluation.

## Scope and limitations

- Educational command-line example; not a production classifier.
- Uses the small, built-in Iris dataset rather than a separately collected field dataset.
- Evaluation uses one stratified holdout split; there is no cross-validation or external test set.
- Predictions can be unreliable for measurements outside the dataset's distribution.
