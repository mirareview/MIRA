from typing import Any, Dict, List, Tuple


def select_best_round(rounds: List[Dict[str, Any]], *, mode: str = "mean") -> int:
    if not rounds:
        return -1
    best_idx = 0
    best_score: Tuple[float, ...] = (float("-inf"),)
    for idx, row in enumerate(rounds):
        value = (
            _ranking_key(row)
            if mode == "requirement_mean"
            else (_float(row.get("score_requirement_hit")),)
        )
        if value > best_score:
            best_score = value
            best_idx = idx
    return best_idx


def select_adaptive_beam_rounds(
    rounds: List[Dict[str, Any]], *, width: int = 2
) -> List[int]:
    """Choose a mean leader plus complementary low-tail leaders.

    Returned values are one-based round numbers. Final selection still uses the
    verifier mean; tail quality is used only to preserve a useful rescue branch.
    """
    if not rounds or width <= 0:
        return []
    indexed = list(enumerate(rounds))
    mean_order = sorted(
        indexed,
        key=lambda pair: (
            _float(pair[1].get("score_requirement_hit")),
            _tail_score(pair[1]),
        ),
        reverse=True,
    )
    selected = [mean_order[0][0]]
    if width > 1:
        tail_order = sorted(
            indexed,
            key=lambda pair: (
                _tail_score(pair[1]),
                _float(pair[1].get("score_requirement_hit")),
            ),
            reverse=True,
        )
        for idx, _row in tail_order:
            if idx not in selected:
                selected.append(idx)
                break
    for idx, _row in mean_order:
        if len(selected) >= width:
            break
        if idx not in selected:
            selected.append(idx)
    return [int(rounds[idx].get("round", idx + 1)) for idx in selected[:width]]


def _ranking_key(row: Dict[str, Any]) -> Tuple[float, float, float, float]:
    checks = row.get("mf_requirement_checks")
    if not isinstance(checks, list) or not checks:
        score = _float(row.get("score_requirement_hit"))
        return (score, 0.0, score, score)
    pairs = [(check, _float(check.get("p_yes"))) for check in checks]
    pairs = [(check, score) for check, score in pairs if score != float("-inf")]
    if not pairs:
        score = _float(row.get("score_requirement_hit"))
        return (score, 0.0, score, score)
    scores = [score for _, score in pairs]
    sorted_scores = sorted(scores)
    row_mean = _float(row.get("score_requirement_hit"))
    mean_score = row_mean if row_mean != float("-inf") else sum(scores) / len(scores)
    passed = 0
    for check, score in pairs:
        if check.get("passed") is True or score >= 0.60:
            passed += 1
    pass_ratio = passed / len(scores)
    tail_n = max(1, len(sorted_scores) // 4)
    tail_score = sum(sorted_scores[:tail_n]) / tail_n
    min_score = sorted_scores[0]
    return (mean_score, pass_ratio, tail_score, min_score)


def _tail_score(row: Dict[str, Any]) -> float:
    checks = row.get("mf_requirement_checks")
    if not isinstance(checks, list) or not checks:
        return _float(row.get("score_requirement_hit"))
    scores = sorted(
        score
        for score in (
            _float(check.get("p_yes")) for check in checks if isinstance(check, dict)
        )
        if score != float("-inf")
    )
    if not scores:
        return _float(row.get("score_requirement_hit"))
    tail_n = max(1, len(scores) // 4)
    return sum(scores[:tail_n]) / tail_n


def _float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("-inf")
