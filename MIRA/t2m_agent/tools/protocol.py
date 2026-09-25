import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


def extract_json_object(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    if not text:
        return {}
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE)
    if fenced:
        try:
            data = json.loads(fenced.group(1))
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            pass
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


@dataclass
class ToolUse:
    id: str
    name: str
    input: Dict[str, Any] = field(default_factory=dict)

    def to_block(self) -> Dict[str, Any]:
        return {
            "type": "tool_use",
            "id": self.id,
            "name": self.name,
            "input": dict(self.input or {}),
        }

    @classmethod
    def from_dict(cls, row: Dict[str, Any], fallback_id: str) -> "ToolUse":
        raw_input = row.get("input", {})
        return cls(
            id=str(row.get("id") or fallback_id).strip() or fallback_id,
            name=str(row.get("name") or row.get("tool") or "").strip(),
            input=raw_input if isinstance(raw_input, dict) else {},
        )


@dataclass
class ToolResult:
    tool_use_id: str
    name: str
    content: Dict[str, Any] = field(default_factory=dict)
    is_error: bool = False

    def to_block(self) -> Dict[str, Any]:
        block: Dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": self.tool_use_id,
            "content": self.content,
        }
        if self.is_error:
            block["is_error"] = True
        return block

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "tool_result",
            "tool_use_id": self.tool_use_id,
            "name": self.name,
            "content": self.content,
            "is_error": self.is_error,
        }


@dataclass
class EvidenceCard:
    source_tool: str
    source_query: str
    claim: str
    support: str
    confidence: float = 0.0
    usable_for_prompt: bool = True
    risk: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, row: Dict[str, Any]) -> "EvidenceCard":
        return cls(
            source_tool=str(row.get("source_tool") or "").strip(),
            source_query=str(row.get("source_query") or "").strip(),
            claim=str(row.get("claim") or "").strip(),
            support=str(row.get("support") or "").strip(),
            confidence=_coerce_float(row.get("confidence"), 0.0),
            usable_for_prompt=bool(row.get("usable_for_prompt", True)),
            risk=str(row.get("risk") or "").strip(),
        )


@dataclass
class ToolLoopFinal:
    evidence_cards: List[EvidenceCard] = field(default_factory=list)
    prompt_addendum: str = ""
    notes: str = ""
    reference_plan: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "final",
            "evidence_cards": [card.to_dict() for card in self.evidence_cards],
            "prompt_addendum": self.prompt_addendum,
            "reference_plan": self.reference_plan,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, row: Dict[str, Any]) -> "ToolLoopFinal":
        raw_cards = row.get("evidence_cards", [])
        cards = (
            [EvidenceCard.from_dict(x) for x in raw_cards if isinstance(x, dict)]
            if isinstance(raw_cards, list)
            else []
        )
        return cls(
            evidence_cards=cards,
            prompt_addendum=str(row.get("prompt_addendum") or "").strip(),
            reference_plan=(
                row.get("reference_plan")
                if isinstance(row.get("reference_plan"), dict)
                else {}
            ),
            notes=str(row.get("notes") or "").strip(),
        )


@dataclass
class ToolLoopTrace:
    original_prompt: str
    context: Dict[str, Any] = field(default_factory=dict)
    messages: List[Dict[str, Any]] = field(default_factory=list)
    tool_uses: List[ToolUse] = field(default_factory=list)
    tool_results: List[ToolResult] = field(default_factory=list)
    final: ToolLoopFinal = field(default_factory=ToolLoopFinal)
    errors: List[Dict[str, Any]] = field(default_factory=list)
    protocol: str = "anthropic_style_v1"

    def to_dict(self, augmented_prompt: str, augmented: bool) -> Dict[str, Any]:
        return {
            "enabled": True,
            "protocol": self.protocol,
            "original_prompt": self.original_prompt,
            "context": self.context,
            "augmented": augmented,
            "augmented_prompt": augmented_prompt,
            "messages": self.messages,
            "tool_uses": [tool.to_block() for tool in self.tool_uses],
            "tool_results": [result.to_dict() for result in self.tool_results],
            "evidence_cards": [card.to_dict() for card in self.final.evidence_cards],
            "prompt_addendum": self.final.prompt_addendum,
            "reference_plan": self.final.reference_plan,
            "notes": self.final.notes,
            "errors": self.errors,
        }


def _coerce_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
