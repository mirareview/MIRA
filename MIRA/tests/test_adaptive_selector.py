from t2m_agent.optimizer.selector import select_adaptive_beam_rounds


def _row(round_idx, mean, scores):
    return {
        "round": round_idx,
        "score_requirement_hit": mean,
        "mf_requirement_checks": [{"p_yes": score} for score in scores],
    }


def test_adaptive_beam_keeps_mean_leader_and_tail_rescue():
    rounds = [
        _row(1, 0.82, [0.99, 0.99, 0.99, 0.31]),
        _row(2, 0.80, [0.81, 0.80, 0.80, 0.79]),
        _row(3, 0.79, [0.90, 0.85, 0.75, 0.66]),
    ]

    assert select_adaptive_beam_rounds(rounds, width=2) == [1, 2]


def test_adaptive_beam_fills_remaining_slots_by_mean():
    rounds = [
        _row(1, 0.82, [0.82, 0.82]),
        _row(2, 0.80, [0.80, 0.80]),
        _row(3, 0.79, [0.79, 0.79]),
    ]

    assert select_adaptive_beam_rounds(rounds, width=3) == [1, 2, 3]


def test_final_selection_uses_pass_rate_then_tail_then_minimum_then_order():
    from t2m_agent.optimizer.selector import select_best_round

    rows = [_row(1, 0.7, [0.7, 0.7, 0.7, 0.7]), _row(2, 0.7, [0.99, 0.99, 0.41, 0.41])]
    assert select_best_round(rows, mode="requirement_mean") == 0
    rows = [_row(1, 0.7, [0.9, 0.8, 0.7, 0.4]), _row(2, 0.7, [0.8, 0.8, 0.7, 0.5])]
    assert select_best_round(rows, mode="requirement_mean") == 1
    rows = [_row(1, 0.7, [0.7, 0.7]), _row(2, 0.7, [0.7, 0.7])]
    assert select_best_round(rows, mode="requirement_mean") == 0
