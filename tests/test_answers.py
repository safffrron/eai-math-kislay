import pytest

from eaimath import answers


@pytest.fixture(autouse=True)
def numeric_fallback(monkeypatch):
    monkeypatch.setattr(answers, '_math_verify', lambda: None)


@pytest.mark.parametrize('text', [
    '9' * 400, '-' + '9' * 400, '1e400', '9' * 400 + '/2',
    r'\frac{' + '9' * 400 + '}{2}', 'nan', 'inf', '-inf',
    '1/0', r'\frac{1}{0}', r'\frac{..}{2}',
])
def test_invalid_or_out_of_float_range_answers_do_not_crash(text):
    assert answers._as_number(text) is None
    assert not answers.answers_match(text, '42')
    assert not answers.answers_match('42', text)


@pytest.mark.parametrize('predicted,gold', [
    ('0.5', '1/2'), (r'\frac{1}{2}', '0.5'), ('1,234', '1234'),
    ('2.0000001', '2'), ('9' * 400, '9' * 400),
    (r'\frac{' + '1' + '0' * 400 + '}{2' + '0' * 400 + '}', '0.5'),
])
def test_existing_numeric_and_exact_string_matches_survive(predicted, gold):
    assert answers.answers_match(predicted, gold)


def test_wrong_and_missing_answers_remain_wrong():
    assert not answers.answers_match(None, '2')
    assert not answers.answers_match('2.001', '2')
    assert not answers.answers_match('9' * 400, '8' * 400)
