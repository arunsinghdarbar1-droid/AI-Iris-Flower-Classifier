import pytest

import evaluate


def test_classwise_metrics_and_confusion_matrix():
    result = evaluate.summarize_predictions(
        [0, 0, 1, 1],
        [0, 1, 1, 1],
        ["setosa", "versicolor"],
    )

    assert result["labels"] == ["setosa", "versicolor"]
    assert result["confusion_matrix"] == [[1, 1], [0, 2]]
    assert result["per_class"]["setosa"] == {
        "precision": 1.0,
        "recall": 0.5,
        "f1_score": 2 / 3,
        "support": 2,
    }
    assert result["per_class"]["versicolor"]["recall"] == 1.0


def test_confusion_matrix_accounts_for_every_sample():
    truth = [0, 0, 1, 1, 2, 2]
    predicted = [0, 1, 1, 2, 2, 0]
    result = evaluate.summarize_predictions(
        truth, predicted, ["setosa", "versicolor", "virginica"]
    )

    assert sum(map(sum, result["confusion_matrix"])) == len(truth)
    assert [sum(row) for row in result["confusion_matrix"]] == [2, 2, 2]


@pytest.mark.parametrize(
    ("truth", "predicted", "names"),
    [
        ([], [], ["setosa"]),
        ([0, 1], [0], ["setosa", "versicolor"]),
        ([0, 2], [0, 1], ["setosa", "versicolor"]),
        ([0], [0], []),
        ([0], [0], ["setosa", "setosa"]),
    ],
)
def test_invalid_evaluation_inputs_raise_value_error(truth, predicted, names):
    with pytest.raises(ValueError):
        evaluate.summarize_predictions(truth, predicted, names)
