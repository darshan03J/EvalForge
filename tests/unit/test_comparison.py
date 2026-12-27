from evalforge.scoring.comparison import compare_models


def test_model_a_wins():
    result = compare_models("GPT", "Claude", 90, 80)

    assert result.winner == "GPT"
    assert result.score_difference == 10


def test_model_b_wins():
    result = compare_models("GPT", "Claude", 70, 85)

    assert result.winner == "Claude"
    assert result.score_difference == -15


def test_equal_scores_produce_tie():
    result = compare_models("GPT", "Claude", 80, 80)

    assert result.winner == "Tie"
    assert result.score_difference == 0


def test_close_margin():
    result = compare_models("GPT", "Claude", 82, 80)

    assert result.margin == "Close"
