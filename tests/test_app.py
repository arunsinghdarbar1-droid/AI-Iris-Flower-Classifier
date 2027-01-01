import json

import pytest

import app


def test_predicts_setosa(capsys):
    app.main(['5.1', '3.5', '1.4', '0.2'])
    output = capsys.readouterr().out
    assert 'Prediction: setosa' in output
    assert 'model confidence:' in output
    assert 'Macro precision / recall / F1:' in output


def test_json_output_is_machine_readable(capsys):
    app.main(['5.1', '3.5', '1.4', '0.2', '--json'])
    result = json.loads(capsys.readouterr().out)

    assert result['prediction'] == 'setosa'
    assert result['measurements_cm'] == [5.1, 3.5, 1.4, 0.2]
    assert 0.0 <= result['confidence'] <= 1.0
    assert 0.0 <= result['test_accuracy'] <= 1.0
    evaluation = result['evaluation']
    assert set(evaluation) == {
        'macro_precision', 'macro_recall', 'macro_f1', 'confusion_matrix', 'class_order'
    }
    assert evaluation['class_order'] == ['setosa', 'versicolor', 'virginica']
    assert len(evaluation['confusion_matrix']) == 3
    assert all(len(row) == 3 for row in evaluation['confusion_matrix'])
    assert all(0.0 <= evaluation[key] <= 1.0
               for key in ('macro_precision', 'macro_recall', 'macro_f1'))


@pytest.mark.parametrize('bad', ['-5', '0', 'nan', 'inf', '999', 'abc'])
def test_rejects_impossible_measurement(bad, capsys):
    with pytest.raises(SystemExit) as error:
        app.main(['--', bad, '3.5', '1.4', '0.2'])
    assert error.value.code == 2
    assert 'measurements' in capsys.readouterr().err


def test_holdout_accuracy_does_not_regress():
    assert app.train()[2] >= 0.85
