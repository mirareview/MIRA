import re
from dataclasses import dataclass, field
from typing import List

from t2m_agent.tools.protocol import EvidenceCard, ToolLoopTrace


BLOCKED_PHRASES = (
    " copy ",
    " imitate ",
    " exactly like ",
    " clone ",
    " sound exactly ",
)


@dataclass
class GatedAddendum:
    prompt_addendum: str
    accepted_cards: List[EvidenceCard] = field(default_factory=list)
    rejected_cards: List[dict] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


class EvidenceGate:
    def validate(self, trace: ToolLoopTrace) -> GatedAddendum:
        addendum = _clean(trace.final.prompt_addendum)
        if not addendum:
            return GatedAddendum(prompt_addendum="", notes=["empty addendum"])

        padded = f" {addendum.casefold()} "
        if any(token in padded for token in BLOCKED_PHRASES):
            return GatedAddendum(
                prompt_addendum="", notes=["blocked unsafe copy/imitate language"]
            )

        accepted: List[EvidenceCard] = []
        rejected: List[dict] = []
        for card in trace.final.evidence_cards:
            if not card.claim or not card.support:
                rejected.append(
                    {"card": card.to_dict(), "reason": "missing claim/support"}
                )
                continue
            if not card.usable_for_prompt:
                rejected.append({"card": card.to_dict(), "reason": "not usable"})
                continue
            if card.confidence < 0.45:
                rejected.append({"card": card.to_dict(), "reason": "low confidence"})
                continue
            accepted.append(card)

        if not accepted:
            return GatedAddendum(
                prompt_addendum="",
                rejected_cards=rejected,
                notes=["no accepted evidence cards"],
            )

        forbidden_queries = _source_queries(trace)
        addendum_low = addendum.casefold()
        for query in forbidden_queries:
            if len(query) >= 4 and query.casefold() in addendum_low:
                addendum = re.sub(re.escape(query), "", addendum, flags=re.IGNORECASE)
        addendum = _clean(addendum)
        if not addendum:
            return GatedAddendum(
                prompt_addendum="",
                accepted_cards=accepted,
                rejected_cards=rejected,
                notes=["addendum became empty after reference-name removal"],
            )
        return GatedAddendum(
            prompt_addendum=addendum,
            accepted_cards=accepted,
            rejected_cards=rejected,
            notes=["accepted"],
        )


def compose_fallback_addendum(trace: ToolLoopTrace) -> str:
    grouped = {
        "genre_style": [],
        "style_detail": [],
        "production_mix": [],
        "instrumentation_timbre": [],
        "mood_energy": [],
    }
    for result in trace.tool_results:
        content = result.content if isinstance(result.content, dict) else {}
        traits = content.get("verified_traits")
        if not isinstance(traits, list) or not content.get("usable_for_prompt", False):
            continue
        for row in traits:
            if not isinstance(row, dict):
                continue
            trait = _clean(row.get("trait"))
            category = _clean(row.get("category"))
            if trait and category in grouped and trait not in grouped[category]:
                grouped[category].append(trait)
    phrases = []
    if grouped["genre_style"]:
        phrases.append("style anchors: " + ", ".join(grouped["genre_style"][:4]))
    if grouped["style_detail"]:
        phrases.append("style details: " + ", ".join(grouped["style_detail"][:4]))
    if grouped["instrumentation_timbre"]:
        phrases.append(
            "timbre/instrumentation: "
            + ", ".join(grouped["instrumentation_timbre"][:4])
        )
    if grouped["production_mix"]:
        phrases.append(
            "production and space: " + ", ".join(grouped["production_mix"][:4])
        )
    if grouped["mood_energy"]:
        phrases.append("mood/energy: " + ", ".join(grouped["mood_energy"][:4]))
    if not phrases:
        return ""
    return "Style: use reference-grounded " + "; ".join(phrases[:4]) + "."


def _source_queries(trace: ToolLoopTrace) -> List[str]:
    queries: List[str] = []
    for result in trace.tool_results:
        content = result.content if isinstance(result.content, dict) else {}
        for key in ("entity", "query", "scene_query"):
            value = _clean(content.get(key))
            if value:
                queries.append(value)
    return queries


def _clean(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()
