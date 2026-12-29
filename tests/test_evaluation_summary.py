import pytest

from evaluate import summarize_predictions


def test_summary_reports_per_class_metrics_and_confusion_matrix():
    result = summarize_predictions(
        y_true=[0, 0, 1, 1, 2, 2],
        y_pred=[0, 1, 1, 1, 0, 2],
        target_names=["setosa", "versicolor", "virginica"],
    )

    assert result["labels"] == ["setosa", "versicolor", "virginica"]
    assert result["confusion_matrix"] == [
        [1, 1, 0],
        [0, 2, 0],
        [1, 0, 1],
    ]
    assert result["per_class"]["setosa"] == {
        "precision": 0.5,
        "recall": 0.5,
        "f1_score": pytest.approx(0.5),
        "support": 2,
    }
    assert result["per_class"]["virginica"]["support"] == 2


@pytest.mark.parametrize(
    ("y_true", "y_pred", "names"),
    [
        ([], [], ["setosa"]),
        ([0, 1], [0], ["setosa", "versicolor"]),
        ([0, 2], [0, 1], ["setosa", "versicolor"]),
        ([0], [0], []),
        ([0], [0], ["  "]),
        ([0], [0], ["setosa", "setosa"]),
    ],
)
def test_summary_rejects_invalid_inputs(y_true, y_pred, names):
    with pytest.raises(ValueError):
        summarize_predictions(y_true, y_pred, names)


def test_summary_includes_zero_support_classes():
    result = summarize_predictions(
        y_true=[0, 0, 1],
        y_pred=[0, 1, 1],
        target_names=["setosa", "versicolor", "virginica"],
    )

    virginica = result["per_class"]["virginica"]
    assert virginica["support"] == 0
    assert virginica["precision"] == 0.0
    assert virginica["recall"] == 0.0
    assert virginica["f1_score"] == 0.0
    assert result["confusion_matrix"][2] == [0, 0, 0]
