import json

from t2m_agent.optimizer.repair import PromptRepairer
from t2m_agent.optimizer.tree_memory import (
    build_layer_contrast_views,
    default_tree_memory,
    record_tree_node,
)
from t2m_agent.schemas import PromptState, Requirement


REQUIREMENTS = [
    Requirement("clear piano", type="instrumentation"),
    Requirement("warm atmosphere", type="mood"),
]


def _round(round_idx, parent_round, strategy, piano, warmth):
    checks = [
        {
            "requirement": "clear piano",
            "p_yes": piano,
            "status": "pass" if piano >= 0.6 else "fail",
        },
        {
            "requirement": "warm atmosphere",
            "p_yes": warmth,
            "status": "pass" if warmth >= 0.6 else "fail",
        },
    ]
    return {
        "round": round_idx,
        "parent_round": parent_round,
        "search_stage": "root" if parent_round == 0 else "horizontal_explore",
        "search_action": "generate" if parent_round == 0 else "rewrite",
        "prompt": f"prompt {round_idx}",
        "score_requirement_hit": (piano + warmth) / 2,
        "mf_requirement_checks": checks,
        "passed": [row["requirement"] for row in checks if row["status"] == "pass"],
        "failed": [row["requirement"] for row in checks if row["status"] == "fail"],
        "agent_candidate_repair": (
            {"branch_strategy": strategy} if parent_round else None
        ),
    }


def test_tree_memory_records_parent_child_edge_deltas():
    graph = default_tree_memory(
        item_id="item",
        raw_prompt="raw",
        augmented_prompt="augmented",
        requirements=REQUIREMENTS,
        deadband=0.03,
        max_signals=4,
    )
    record_tree_node(
        graph, round_record=_round(1, 0, "root", 0.50, 0.70), requirements=REQUIREMENTS
    )
    node = record_tree_node(
        graph,
        round_record=_round(2, 1, "sound_palette_first", 0.90, 0.60),
        requirements=REQUIREMENTS,
    )

    edge = graph["edges"][node["incoming_edge"]]
    assert abs(edge["overall_delta"] - 0.15) < 1e-9
    assert edge["resolved_requirements"] == ["clear piano"]
    assert edge["newly_weakened_requirements"] == []
    assert edge["improved_requirements"][0]["requirement"] == "clear piano"
    assert abs(edge["dimension_delta"]["instrumentation_vocal"] - 0.4) < 1e-9


def test_contrast_views_are_parent_specific_and_written_after_layer_barrier():
    graph = default_tree_memory(
        item_id="item",
        raw_prompt="raw",
        augmented_prompt="augmented",
        requirements=REQUIREMENTS,
        deadband=0.03,
        max_signals=2,
    )
    for row in (
        _round(1, 0, "root", 0.50, 0.70),
        _round(2, 1, "sound_palette_first", 0.90, 0.40),
        _round(3, 1, "motif_arrangement_first", 0.40, 0.90),
    ):
        record_tree_node(graph, round_record=row, requirements=REQUIREMENTS)

    views = build_layer_contrast_views(
        graph,
        layer_name="horizontal_frontier",
        candidate_rounds=[1, 2, 3],
        selected_rounds=[2, 3],
    )

    assert set(views) == {2, 3}
    assert views[2]["advantages_vs_siblings"][0]["requirement"] == "clear piano"
    assert views[3]["advantages_vs_siblings"][0]["requirement"] == "warm atmosphere"
    assert views[2] != views[3]
    assert graph["contrast_hubs"][0]["selected_rounds"] == [2, 3]
    assert graph["routed_views"]["2"] == views[2]


class _CaptureTextProvider:
    def __init__(self):
        self.prompt = ""

    def text_complete(self, prompt, temperature=0.0):
        del temperature
        self.prompt = prompt
        return json.dumps(
            {
                "candidate_music_prompt": "Warm instrumental jazz with a clearly foregrounded piano and restrained drums.",
                "lyrics_block": "",
                "vocal_mode": "instrumental",
            }
        )


def test_agentic_repair_receives_only_routed_contrast_view():
    text = _CaptureTextProvider()
    repairer = PromptRepairer(text)
    view = {
        "memory_type": "parent_specific_contrast_view",
        "selected_round": 2,
        "advantages_vs_siblings": [{"requirement": "clear piano", "delta": 0.4}],
        "weaknesses_vs_siblings": [{"requirement": "warm atmosphere", "delta": -0.2}],
    }
    result = repairer.refine_candidate(
        original_prompt="instrumental jazz",
        current_state=PromptState("instrumental jazz", "instrumental jazz"),
        passed=["clear piano"],
        failed_checks=[
            {"requirement": "warm atmosphere", "p_yes": 0.4, "status": "fail"}
        ],
        targeted_qa=[],
        allow_lyrics_block=False,
        locked_passed=[],
        locked_repair_phrases=[],
        persistent_failed=[],
        recent_experience_notes=[],
        branch_strategy="controlled_reframe",
        contrastive_memory_view=view,
    )

    assert '"selected_round": 2' in text.prompt
    assert "parent-specific contrast memory" in text.prompt
    assert result["tree_contrastive_memory_view"] == view


def test_memory_compares_only_same_depth_and_treats_deadband_as_stable():
    graph = default_tree_memory(
        item_id="x",
        raw_prompt="x",
        augmented_prompt="x",
        requirements=REQUIREMENTS,
        deadband=0.03,
        max_signals=4,
    )
    for row in (
        _round(1, 0, "root", 0.10, 0.10),
        _round(2, 1, "a", 0.50, 0.50),
        _round(3, 1, "b", 0.53, 0.53),
    ):
        record_tree_node(graph, round_record=row, requirements=REQUIREMENTS)
    views = build_layer_contrast_views(
        graph,
        layer_name="frontier",
        candidate_rounds=[1, 2, 3],
        selected_rounds=[1, 2, 3],
    )
    assert views[1]["candidate_rounds"] == [1]
    assert (
        views[1]["advantages_vs_siblings"] == views[1]["weaknesses_vs_siblings"] == []
    )
    assert views[2]["candidate_rounds"] == [2, 3]
    assert views[2]["weaknesses_vs_siblings"] == []
    assert views[3]["advantages_vs_siblings"] == []
    assert "prompt" not in str(views[2])
