import math

from projects.reviewdo.flag import CLEAN, summary


def test_the_clean_answer_is_the_schema_with_no_findings():
    assert CLEAN == '{"contracts": [], "findings": []}'


def test_a_row_is_flagged_when_the_clean_answer_is_less_likely_than_not():
    scored = [("bug", math.log(0.1)), ("bug", math.log(0.9)), ("clean", math.log(0.8)), ("clean", math.log(0.2)), ("clean", math.log(0.7)), ("clean", math.log(0.6))]
    made = summary(scored)
    assert made["bug flagged"] == 0.5 and made["clean flagged"] == 0.25
    assert made["bug rows"] == 2 and made["clean rows"] == 4


def test_ranking_is_the_share_of_bug_and_clean_pairs_in_the_right_order():
    scored = [("bug", math.log(0.1)), ("bug", math.log(0.75)), ("clean", math.log(0.8)), ("clean", math.log(0.7))]
    assert summary(scored)["ranking"] == 0.75
