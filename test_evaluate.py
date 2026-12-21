from evaluate import evaluate


def test_stratified_evaluation_is_bounded_and_repeatable():
    scores = evaluate()
    assert len(scores) == 5
    assert all(0 <= score <= 1 for score in scores)
    assert (scores == evaluate()).all()
