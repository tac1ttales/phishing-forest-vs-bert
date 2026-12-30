import numpy as np

from phish.data import clean, near_duplicate_groups
from phish.score import compare, measure


def test_clean_removes_clues_about_the_source():
    text = clean("Re: [Python-Dev] hello\nHi jose@monkey.org, see https://bad.example/x?id=9 by 2016")
    for clue in ("Python-Dev", "jose", "monkey", "bad.example", "2016", "Re:"):
        assert clue not in text
    assert "emailtoken" in text and "urltoken" in text and "hello" in text


def test_clean_keeps_ordinary_words():
    assert clean("Please   verify your account") == "Please verify your account"


def test_near_duplicates_share_a_group():
    a = "please verify your bank account today or it will be closed forever by our security team"
    b = a.replace("today", "tonight")
    c = "the meeting about the budget moved to thursday afternoon in the large room upstairs"
    groups = near_duplicate_groups([a, a, b, c, c + " again"], threshold=0.6)
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] == groups[4] != groups[0]


def test_measure_counts():
    m = measure([1, 1, 0, 0], [0.9, 0.2, 0.7, 0.1])
    assert (m["caught"], m["missed"], m["false_alarms"], m["cleared"]) == (1, 1, 1, 1)
    assert m["precision"] == m["recall"] == m["f1"] == 0.5


def test_compare_sees_a_clear_winner_and_a_tie():
    label = np.array([1, 0] * 200)
    perfect, coin = label.astype(float), np.tile([1.0, 1.0, 0.0, 0.0], 100)
    assert compare(label, coin, perfect, rounds=200)["low"] > 0
    tie = compare(label, coin, coin, rounds=200)
    assert tie["low"] == tie["high"] == 0
