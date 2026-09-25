from t2m_agent.tools.gate import EvidenceGate
from t2m_agent.tools.protocol import (
    EvidenceCard,
    ToolLoopFinal,
    ToolLoopTrace,
    ToolResult,
)


def test_gate_accepts_supported_addendum():
    trace = ToolLoopTrace(
        original_prompt="study music",
        tool_results=[
            ToolResult(
                tool_use_id="toolu_001",
                name="scene_to_music_lookup",
                content={"scene_query": "study", "usable_for_prompt": True},
            )
        ],
        final=ToolLoopFinal(
            evidence_cards=[
                EvidenceCard(
                    source_tool="scene_to_music_lookup",
                    source_query="study",
                    claim="soft drums",
                    support="study music with soft drums",
                    confidence=0.8,
                )
            ],
            prompt_addendum="Use soft drums and calm focus energy.",
        ),
    )
    out = EvidenceGate().validate(trace)
    assert out.prompt_addendum
    assert len(out.accepted_cards) == 1


def test_gate_blocks_copy_language():
    trace = ToolLoopTrace(
        original_prompt="like artist",
        final=ToolLoopFinal(
            evidence_cards=[
                EvidenceCard(
                    source_tool="music_reference_lookup",
                    source_query="artist",
                    claim="warm synths",
                    support="warm synths",
                    confidence=0.8,
                )
            ],
            prompt_addendum="Copy the exact style with warm synths.",
        ),
    )
    out = EvidenceGate().validate(trace)
    assert out.prompt_addendum == ""
