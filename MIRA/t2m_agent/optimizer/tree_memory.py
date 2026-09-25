from __future__ import annotations

from typing import Any, Dict, Iterable, List


DIMENSION_MAP = {
    "style": "style",
    "instrumentation": "instrumentation_vocal",
    "vocal": "instrumentation_vocal",
    "instrumentation_vocal": "instrumentation_vocal",
    "mood": "mood",
    "rhythm": "rhythm",
    "harmony_melody": "harmony_melody",
    "structure": "structure_energy",
    "structure_energy": "structure_energy",
    "production": "production_texture",
    "production_texture": "production_texture",
}


def default_tree_memory(
    *,
    item_id: str,
    raw_prompt: str,
    augmented_prompt: str,
    requirements: Iterable[Any],
    deadband: float,
    max_signals: int,
) -> Dict[str, Any]:
    return {
        "version": "tree_feedback",
        "scope": "item",
        "item_id": item_id,
        "root_contract": {
            "raw_prompt": raw_prompt,
            "augmented_prompt": augmented_prompt,
            "requirements": [_requirement_payload(row) for row in requirements],
        },
        "policy": {
            "deadband": max(0.0, float(deadband)),
            "max_signals": max(1, int(max_signals)),
            "sibling_write_barrier": True,
            "cross_item_retrieval": False,
        },
        "nodes": {},
        "edges": {},
        "contrast_hubs": [],
        "routed_views": {},
    }


def record_tree_node(
    graph: Dict[str, Any],
    *,
    round_record: Dict[str, Any],
    requirements: Iterable[Any],
) -> Dict[str, Any]:
    round_idx = int(round_record.get("round") or 0)
    if round_idx <= 0:
        raise ValueError("tree-memory node requires a positive round")
    node_id = _node_id(round_idx)
    checks = _compact_checks(round_record.get("mf_requirement_checks", []))
    candidate = round_record.get("agent_candidate_repair") or {}
    strategy = str(
        candidate.get("branch_strategy")
        or candidate.get("intervention_family")
        or candidate.get("target_dimension")
        or round_record.get("search_action")
        or "generate"
    ).strip()
    parent_round = int(round_record.get("parent_round") or 0)
    node = {
        "node_id": node_id,
        "round": round_idx,
        "parent_round": parent_round,
        "search_stage": str(round_record.get("search_stage") or ""),
        "search_action": str(round_record.get("search_action") or ""),
        "strategy": strategy,
        "prompt": str(round_record.get("prompt") or ""),
        "score": _safe_float(round_record.get("score_requirement_hit")),
        "checks": checks,
        "passed": [str(row) for row in round_record.get("passed", [])],
        "failed": [str(row) for row in round_record.get("failed", [])],
        "incoming_edge": None,
    }
    parent = (
        graph.get("nodes", {}).get(_node_id(parent_round)) if parent_round else None
    )
    node["depth"] = int(parent.get("depth", 0)) + 1 if parent is not None else 0
    graph.setdefault("nodes", {})[node_id] = node

    if parent_round > 0:
        parent = graph.get("nodes", {}).get(_node_id(parent_round))
        if parent is None:
            raise ValueError(
                f"tree-memory parent round {parent_round} was not recorded"
            )
        edge = _build_edge(
            parent=parent,
            child=node,
            requirements=requirements,
            deadband=float((graph.get("policy") or {}).get("deadband", 0.0)),
        )
        graph.setdefault("edges", {})[edge["edge_id"]] = edge
        node["incoming_edge"] = edge["edge_id"]
    return node


def build_layer_contrast_views(
    graph: Dict[str, Any],
    *,
    layer_name: str,
    candidate_rounds: List[int],
    selected_rounds: List[int],
) -> Dict[int, Dict[str, Any]]:
    nodes = graph.get("nodes", {}) or {}
    candidates = [nodes.get(_node_id(round_idx)) for round_idx in candidate_rounds]
    candidates = [row for row in candidates if isinstance(row, dict)]
    if not candidates:
        return {}

    max_signals = int((graph.get("policy") or {}).get("max_signals", 4))
    deadband = float((graph.get("policy") or {}).get("deadband", 0.0))
    rankings = sorted(
        (
            {
                "round": int(row["round"]),
                "strategy": str(row.get("strategy") or ""),
                "score": _safe_float(row.get("score")),
                "tail_score": _tail_score(row.get("checks", [])),
            }
            for row in candidates
        ),
        key=lambda row: (row["score"], row["tail_score"]),
        reverse=True,
    )

    views: Dict[int, Dict[str, Any]] = {}
    for selected_round in selected_rounds:
        selected = nodes.get(_node_id(selected_round))
        if not isinstance(selected, dict):
            continue
        peers = [
            row for row in candidates if row.get("depth", 0) == selected.get("depth", 0)
        ]
        siblings = [row for row in peers if int(row["round"]) != int(selected_round)]
        relative = _relative_to_siblings(selected, siblings, deadband=deadband)
        edge = None
        incoming_edge = selected.get("incoming_edge")
        if incoming_edge:
            edge = (graph.get("edges") or {}).get(incoming_edge)
        view = {
            "memory_type": "parent_specific_contrast_view",
            "layer": layer_name,
            "selected_round": int(selected_round),
            "selected_strategy": str(selected.get("strategy") or ""),
            "candidate_rounds": [int(row["round"]) for row in peers],
            "relative_score_vs_siblings": relative["score_delta"],
            "advantages_vs_siblings": relative["advantages"][:max_signals],
            "weaknesses_vs_siblings": relative["weaknesses"][:max_signals],
            "improvements_from_parent": list(
                (edge or {}).get("improved_requirements", [])
            )[:max_signals],
            "regressions_from_parent": list(
                (edge or {}).get("regressed_requirements", [])
            )[:max_signals],
            "resolved_from_parent": list((edge or {}).get("resolved_requirements", []))[
                :max_signals
            ],
            "newly_weakened_from_parent": list(
                (edge or {}).get("newly_weakened_requirements", [])
            )[:max_signals],
            "preserve_next": _preserve_requirements(
                selected, edge, relative, max_signals=max_signals
            ),
            "repair_next": _repair_requirements(selected, max_signals=max_signals),
        }
        views[int(selected_round)] = view
        graph.setdefault("routed_views", {})[str(selected_round)] = view

    graph.setdefault("contrast_hubs", []).append(
        {
            "hub_id": f"contrast_{layer_name}_{len(graph.get('contrast_hubs', [])) + 1}",
            "layer": layer_name,
            "candidate_rounds": [int(row["round"]) for row in candidates],
            "selected_rounds": [int(row) for row in selected_rounds],
            "ranking": rankings,
            "views": {str(key): value for key, value in views.items()},
        }
    )
    return views


def _build_edge(
    *,
    parent: Dict[str, Any],
    child: Dict[str, Any],
    requirements: Iterable[Any],
    deadband: float,
) -> Dict[str, Any]:
    parent_checks = {
        str(row["requirement"]): float(row["p_yes"]) for row in parent.get("checks", [])
    }
    child_checks = {
        str(row["requirement"]): float(row["p_yes"]) for row in child.get("checks", [])
    }
    requirement_types = {
        str(getattr(row, "text", "")): DIMENSION_MAP.get(
            str(getattr(row, "type", "")).strip().lower()
        )
        for row in requirements
    }
    deltas: List[Dict[str, Any]] = []
    dimension_values: Dict[str, List[float]] = {}
    resolved: List[str] = []
    weakened: List[str] = []
    for requirement, child_score in child_checks.items():
        if requirement not in parent_checks:
            continue
        parent_score = parent_checks[requirement]
        delta = child_score - parent_score
        status = "stable"
        if delta > deadband + 1e-12:
            status = "improved"
        elif delta < -deadband - 1e-12:
            status = "regressed"
        row = {
            "requirement": requirement,
            "parent_p_yes": parent_score,
            "child_p_yes": child_score,
            "delta": delta,
            "status": status,
        }
        deltas.append(row)
        dimension = requirement_types.get(requirement)
        if dimension:
            dimension_values.setdefault(dimension, []).append(delta)
        if parent_score < 0.60 <= child_score:
            resolved.append(requirement)
        if parent_score >= 0.60 > child_score:
            weakened.append(requirement)
    deltas.sort(key=lambda row: abs(float(row["delta"])), reverse=True)
    improved = [row for row in deltas if row["status"] == "improved"]
    regressed = [row for row in deltas if row["status"] == "regressed"]
    return {
        "edge_id": f"edge_{parent['round']}_{child['round']}",
        "parent_round": int(parent["round"]),
        "child_round": int(child["round"]),
        "strategy": str(child.get("strategy") or ""),
        "overall_delta": _safe_float(child.get("score"))
        - _safe_float(parent.get("score")),
        "requirement_delta": deltas,
        "improved_requirements": improved,
        "regressed_requirements": regressed,
        "resolved_requirements": resolved,
        "newly_weakened_requirements": weakened,
        "dimension_delta": {
            dimension: sum(values) / len(values)
            for dimension, values in dimension_values.items()
            if values
        },
        "deadband": deadband,
    }


def _relative_to_siblings(
    selected: Dict[str, Any],
    siblings: List[Dict[str, Any]],
    *,
    deadband: float,
) -> Dict[str, Any]:
    if not siblings:
        return {"score_delta": 0.0, "advantages": [], "weaknesses": []}
    sibling_score = sum(_safe_float(row.get("score")) for row in siblings) / len(
        siblings
    )
    sibling_checks: Dict[str, List[float]] = {}
    for sibling in siblings:
        for row in sibling.get("checks", []):
            sibling_checks.setdefault(str(row["requirement"]), []).append(
                float(row["p_yes"])
            )
    advantages: List[Dict[str, Any]] = []
    weaknesses: List[Dict[str, Any]] = []
    for row in selected.get("checks", []):
        requirement = str(row["requirement"])
        if requirement not in sibling_checks:
            continue
        sibling_mean = sum(sibling_checks[requirement]) / len(
            sibling_checks[requirement]
        )
        delta = float(row["p_yes"]) - sibling_mean
        payload = {
            "requirement": requirement,
            "selected_p_yes": float(row["p_yes"]),
            "sibling_mean_p_yes": sibling_mean,
            "delta": delta,
        }
        if delta > deadband + 1e-12:
            advantages.append(payload)
        elif delta < -deadband - 1e-12:
            weaknesses.append(payload)
    advantages.sort(key=lambda row: float(row["delta"]), reverse=True)
    weaknesses.sort(key=lambda row: float(row["delta"]))
    return {
        "score_delta": _safe_float(selected.get("score")) - sibling_score,
        "advantages": advantages,
        "weaknesses": weaknesses,
    }


def _preserve_requirements(
    selected: Dict[str, Any],
    edge: Dict[str, Any] | None,
    relative: Dict[str, Any],
    *,
    max_signals: int,
) -> List[str]:
    regressed = {
        str(row.get("requirement"))
        for row in (edge or {}).get("regressed_requirements", [])
    }
    ordered: List[str] = []
    for row in relative.get("advantages", []):
        requirement = str(row.get("requirement") or "")
        if requirement and requirement not in regressed and requirement not in ordered:
            ordered.append(requirement)
    for requirement in (edge or {}).get("resolved_requirements", []):
        requirement = str(requirement)
        if requirement and requirement not in ordered:
            ordered.append(requirement)
    for row in sorted(
        selected.get("checks", []), key=lambda item: float(item["p_yes"]), reverse=True
    ):
        requirement = str(row["requirement"])
        if (
            float(row["p_yes"]) >= 0.60
            and requirement not in regressed
            and requirement not in ordered
        ):
            ordered.append(requirement)
    return ordered[:max_signals]


def _repair_requirements(selected: Dict[str, Any], *, max_signals: int) -> List[str]:
    checks = sorted(selected.get("checks", []), key=lambda row: float(row["p_yes"]))
    return [str(row["requirement"]) for row in checks[:max_signals]]


def _compact_checks(rows: Any) -> List[Dict[str, Any]]:
    if not isinstance(rows, list):
        return []
    out: List[Dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict) or not row.get("requirement"):
            continue
        out.append(
            {
                "requirement": str(row["requirement"]),
                "p_yes": _safe_float(row.get("p_yes")),
                "status": str(row.get("status") or ""),
            }
        )
    return out


def _tail_score(checks: Any) -> float:
    scores = sorted(
        float(row["p_yes"])
        for row in checks
        if isinstance(row, dict) and "p_yes" in row
    )
    if not scores:
        return 0.0
    count = max(1, len(scores) // 4)
    return sum(scores[:count]) / count


def _requirement_payload(row: Any) -> Dict[str, Any]:
    return {
        "text": str(getattr(row, "text", "")),
        "type": str(getattr(row, "type", "other")),
        "repair_priority": str(getattr(row, "repair_priority", "low")),
        "source": str(getattr(row, "source", "user_core")),
    }


def _node_id(round_idx: int) -> str:
    return f"round_{int(round_idx)}"


def _safe_float(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    return result if result == result else 0.0
