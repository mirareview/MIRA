import json
import re
from typing import Any, Dict, List

from t2m_agent.tools.gate import EvidenceGate, compose_fallback_addendum
from t2m_agent.tools.planner import compose_plan_addendum, merge_reference_plans
from t2m_agent.tools.protocol import (
    EvidenceCard,
    ToolLoopFinal,
    ToolLoopTrace,
    ToolUse,
    extract_json_object,
)
from t2m_agent.tools.registry import ToolRegistry


ROUTER_PROMPT = """You are an Anthropic-style tool router for a text-to-music prompt. Return ONLY JSON.

Tools:
{tools_json}

Prompt:
{prompt}

Context:
{context_json}

Messages:
{messages_json}

Policy:
- Named artist/song/album or style reference -> music_reference_lookup
- Specific local reference audio or exact track preview need -> track_audio_evidence
- Scene/function/visual/use-case intent -> scene_to_music_lookup only when that scene/function is vague and needs stylistic translation
- Do not call scene_to_music_lookup merely to restate explicit duration, instrumentation, breakdown, ending, BPM, or structure requirements
- Tool augmentation must preserve the original prompt unchanged and only expand vague reference/style/scene wording
- Use no tools for generic genre-only prompts with enough detail
- Max {budget} tool uses total

If tools are needed:
{{"type":"tool_use","tool_uses":[{{"id":"toolu_001","name":"music_reference_lookup","input":{{"entity":"...","reference_type":"artist","reason":"..."}}}}]}}

If no tools are needed:
{{"type":"final","tool_uses":[],"evidence_cards":[],"prompt_addendum":"","notes":"No grounding needed."}}
"""

FUSION_PROMPT = """Fuse tool results into a compact text-to-music generation plan. Return ONLY JSON.

Prompt:
{prompt}

Tool results:
{tool_results_json}

Rules:
- Prefer tool_result.reference_plan over flat verified_traits.
- prompt_addendum: English, compact generation plan bullets, only expanding vague reference/style/scene parts.
- Do not restate or rewrite explicit user requirements from the prompt.
- Do not add duration, BPM, key, exact timestamps, bar counts, or new structure.
- Do not include artist names, song names, copy/imitate/exactly-like language
- If no usable evidence, prompt_addendum must be ""
- Every claim in prompt_addendum needs an evidence_card with matching support
- notes: short explanation

Shape:
{{"type":"final","reference_plan":{{"style_anchor":[],"arrangement_plan":[],"sound_design":[],"rhythm_groove":[],"mix_space":[],"mood_energy":[],"avoid":[]}},"evidence_cards":[{{"source_tool":"...","source_query":"...","claim":"...","support":"...","confidence":0.0,"usable_for_prompt":true,"risk":""}}],"prompt_addendum":"","notes":""}}
"""


class AnthropicToolLoop:
    def __init__(
        self,
        text_provider: Any,
        registry: ToolRegistry,
        max_tool_rounds: int = 2,
        max_tool_uses_total: int = 2,
        gate: EvidenceGate | None = None,
    ):
        self.text = text_provider
        self.registry = registry
        self.max_tool_rounds = max(1, int(max_tool_rounds))
        self.max_tool_uses_total = max(0, int(max_tool_uses_total))
        self.gate = gate or EvidenceGate()

    def run(self, prompt: str, context: Dict[str, Any] | None = None) -> Dict[str, Any]:
        original = _clean(prompt)
        context = dict(context or {})
        context.setdefault("original_prompt", original)
        context.setdefault("prompt", original)
        trace = ToolLoopTrace(
            original_prompt=original,
            context=context,
            messages=[{"role": "user", "content": original}],
        )
        if not original or self.max_tool_uses_total <= 0:
            return trace.to_dict(augmented_prompt=original, augmented=False)

        used_keys: set[tuple[str, str]] = set()
        total = 0
        for _step in range(self.max_tool_rounds):
            if total >= self.max_tool_uses_total:
                break
            obj, raw = self._call_router(trace, original, context)
            if not obj:
                trace.errors.append(
                    {"phase": "router", "error": "invalid JSON", "raw": raw}
                )
                break
            typ = str(obj.get("type") or "").strip()
            if typ == "final":
                break
            if typ != "tool_use":
                trace.errors.append(
                    {"phase": "router", "error": f"unexpected type {typ}", "raw": raw}
                )
                break

            requested = self._parse_tool_uses(
                obj.get("tool_uses", []), total_tool_uses=total
            )
            deduped: List[ToolUse] = []
            for tool_use in requested:
                key = (tool_use.name, _stable_json(tool_use.input))
                if key in used_keys:
                    continue
                used_keys.add(key)
                deduped.append(tool_use)
            if not deduped:
                break

            trace.messages.append(
                {"role": "assistant", "content": [u.to_block() for u in deduped]}
            )
            trace.tool_uses.extend(deduped)
            total += len(deduped)

            results = [
                self.registry.execute(tool_use, context=context) for tool_use in deduped
            ]
            trace.tool_results.extend(results)
            trace.messages.append(
                {"role": "user", "content": [result.to_block() for result in results]}
            )

        fusion_obj, fusion_raw = self._call_fusion(trace, original)
        if fusion_obj:
            trace.final = ToolLoopFinal.from_dict(fusion_obj)
        else:
            trace.errors.append(
                {"phase": "fusion", "error": "invalid JSON", "raw": fusion_raw}
            )
            trace.final = self._fallback_final(trace)

        if not trace.final.reference_plan:
            trace.final.reference_plan = self._merged_reference_plan(trace)
        if trace.final.reference_plan:
            trace.final.prompt_addendum = compose_plan_addendum(
                trace.final.reference_plan
            )
        if trace.final.prompt_addendum and not trace.final.evidence_cards:
            trace.final.evidence_cards = self._cards_from_results(trace)
        if not trace.final.prompt_addendum:
            trace.final.prompt_addendum = compose_fallback_addendum(trace)
            if trace.final.prompt_addendum and not trace.final.evidence_cards:
                trace.final.evidence_cards = self._cards_from_results(trace)

        gated = self.gate.validate(trace)
        trace.final.prompt_addendum = gated.prompt_addendum
        trace.final.evidence_cards = gated.accepted_cards
        if gated.rejected_cards:
            trace.errors.append(
                {"phase": "evidence_gate", "rejected_cards": gated.rejected_cards}
            )
        if gated.notes:
            note = "Gate: " + "; ".join(gated.notes)
            trace.final.notes = f"{trace.final.notes}\n{note}".strip()

        augmented = bool(trace.final.prompt_addendum)
        augmented_prompt = self._augment(
            original, trace.final.prompt_addendum if augmented else ""
        )
        return trace.to_dict(augmented_prompt=augmented_prompt, augmented=augmented)

    def _call_router(
        self, trace: ToolLoopTrace, prompt: str, context: Dict[str, Any]
    ) -> tuple[Dict[str, Any], str]:
        raw = self.text.text_complete(
            ROUTER_PROMPT.format(
                tools_json=json.dumps(
                    self.registry.definitions(), ensure_ascii=False, indent=2
                ),
                prompt=prompt,
                context_json=json.dumps(context, ensure_ascii=False),
                messages_json=json.dumps(trace.messages, ensure_ascii=False),
                budget=self.max_tool_uses_total,
            ),
            temperature=0.0,
        )
        return extract_json_object(raw), raw

    def _call_fusion(
        self, trace: ToolLoopTrace, prompt: str
    ) -> tuple[Dict[str, Any], str]:
        raw = self.text.text_complete(
            FUSION_PROMPT.format(
                prompt=prompt,
                tool_results_json=json.dumps(
                    [r.to_dict() for r in trace.tool_results],
                    ensure_ascii=False,
                    indent=2,
                ),
            ),
            temperature=0.0,
        )
        return extract_json_object(raw), raw

    def _parse_tool_uses(self, rows: Any, total_tool_uses: int) -> List[ToolUse]:
        if not isinstance(rows, list):
            return []
        allowed = {row["name"] for row in self.registry.definitions()}
        out: List[ToolUse] = []
        remaining = max(0, self.max_tool_uses_total - total_tool_uses)
        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            tool_use = ToolUse.from_dict(
                row, fallback_id=f"toolu_{total_tool_uses + idx + 1:03d}"
            )
            if tool_use.name not in allowed:
                continue
            out.append(tool_use)
            if len(out) >= remaining:
                break
        return out

    def _fallback_final(self, trace: ToolLoopTrace) -> ToolLoopFinal:
        reference_plan = self._merged_reference_plan(trace)
        addendum = compose_plan_addendum(reference_plan) or compose_fallback_addendum(
            trace
        )
        return ToolLoopFinal(
            evidence_cards=self._cards_from_results(trace),
            prompt_addendum=addendum,
            reference_plan=reference_plan,
            notes="Fallback final composed from reference plans.",
        )

    def _cards_from_results(self, trace: ToolLoopTrace) -> List[EvidenceCard]:
        cards: List[EvidenceCard] = []
        for result in trace.tool_results:
            content = result.content if isinstance(result.content, dict) else {}
            claims = content.get("source_claims")
            if isinstance(claims, list) and content.get("usable_for_prompt", False):
                source_query = _clean(
                    content.get("entity")
                    or content.get("scene_query")
                    or content.get("query")
                )
                added_claim_card = False
                for row in claims[:6]:
                    if not isinstance(row, dict):
                        continue
                    claim = _clean(row.get("claim"))
                    support = _clean(row.get("support"))
                    if not claim or not support:
                        continue
                    cards.append(
                        EvidenceCard(
                            source_tool=result.name,
                            source_query=source_query,
                            claim=claim,
                            support=support,
                            confidence=float(
                                row.get("confidence")
                                or content.get("confidence")
                                or 0.0
                            ),
                            usable_for_prompt=True,
                            risk=_clean(content.get("risk")),
                        )
                    )
                    added_claim_card = True
                if added_claim_card:
                    continue
            traits = content.get("verified_traits")
            if not isinstance(traits, list) or not content.get(
                "usable_for_prompt", False
            ):
                continue
            source_query = _clean(
                content.get("entity")
                or content.get("scene_query")
                or content.get("query")
            )
            support = ""
            sources = content.get("sources")
            if isinstance(sources, list) and sources:
                support = _clean((sources[0] or {}).get("extract"))
            for row in traits[:5]:
                if not isinstance(row, dict):
                    continue
                trait = _clean(row.get("trait"))
                if not trait:
                    continue
                cards.append(
                    EvidenceCard(
                        source_tool=result.name,
                        source_query=source_query,
                        claim=trait,
                        support=support or trait,
                        confidence=float(
                            row.get("confidence") or content.get("confidence") or 0.0
                        ),
                        usable_for_prompt=True,
                        risk=_clean(content.get("risk")),
                    )
                )
        return cards

    def _merged_reference_plan(self, trace: ToolLoopTrace) -> Dict[str, List[str]]:
        plans: List[Dict[str, Any]] = []
        for result in trace.tool_results:
            content = result.content if isinstance(result.content, dict) else {}
            if content.get("usable_for_prompt", False) and isinstance(
                content.get("reference_plan"), dict
            ):
                plans.append(content["reference_plan"])
        return merge_reference_plans(plans)

    @staticmethod
    def _augment(prompt: str, addendum: str) -> str:
        addendum = _clean(addendum)
        if not addendum:
            return prompt
        return f"{prompt}\n\nReference-grounded phrase hints:\n- {addendum}"


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _stable_json(value: Dict[str, Any]) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except TypeError:
        return _clean(value)
