import pytest

import app


def test_predicts_setosa(capsys):
    app.main(['5.1', '3.5', '1.4', '0.2'])
    assert 'Prediction: setosa' in capsys.readouterr().out


@pytest.mark.parametrize('bad', ['-5', '0', 'nan', 'inf', '999', 'abc'])
def test_rejects_impossible_measurement(bad, capsys):
    with pytest.raises(SystemExit) as error:
        app.main(['--', bad, '3.5', '1.4', '0.2'])
    assert error.value.code == 2
    assert 'measurements' in capsys.readouterr().err


def test_holdout_accuracy_does_not_regress():
    assert app.train()[2] >= 0.85
