import json
import re
from typing import Any, List
from t2m_agent.schemas import Requirement

DECOMPOSE_STRUCTURED_PROMPT = 'You are a music prompt analyst for a text-to-music generation loop.\nGiven a music generation prompt, extract concrete requirements as a JSON array of objects.\n\nEach object MUST have exactly these keys:\n- "text": short English requirement string\n- "type": one of ["style","mood","instrumentation","rhythm","structure","production","vocal","negative","reference_safety","other"]\n- "repair_priority": one of ["normal","low","violation_only"]\n\nRules:\n- Use normal for positive requirements useful for prompt repair.\n- Use low for subtle production/mix details or vague requirements.\n- Use violation_only for negative constraints or reference safety.\n- Keep each text concise and checkable by an audio caption model.\n- Output JSON only.\n\nMusic prompt:\n{prompt}\n'


class RequirementAnalyzer:

    def __init__(self, text_provider: Any):
        self.text = text_provider

    def decompose(self, prompt: str) -> List[Requirement]:
        raw = self.text.text_complete(
            DECOMPOSE_STRUCTURED_PROMPT.format(prompt=prompt), temperature=0.1
        )
        rows = _extract_json_array(raw)
        requirements = _normalize_requirements(rows)
        if requirements:
            return requirements
        return _normalize_requirements(
            [
                {"text": x, "type": "other", "repair_priority": "low"}
                for x in _rough_split(prompt)
            ]
        )


def requirement_texts(requirements: List[Requirement]) -> List[str]:
    return [req.text for req in requirements if req.text]


def _extract_json_array(text: str) -> List[Any]:
    text = (text or "").strip()
    try:
        data = json.loads(text)
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        pass
    match = re.search("\\[[\\s\\S]*\\]", text)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def _normalize_requirements(rows: List[Any]) -> List[Requirement]:
    out: List[Requirement] = []
    seen = set()
    for row in rows:
        if isinstance(row, dict):
            text = _clean(row.get("text"))
            typ = _normalize_type(row.get("type"))
            priority = _normalize_priority(row.get("repair_priority"))
        else:
            text = _clean(row)
            typ = "other"
            priority = "low"
        if (
            not text
            or _is_structured_control(text)
            or typ in {"negative", "reference_safety"}
            or _is_reference_requirement(text)
        ):
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(Requirement(text=text, type=typ, repair_priority=priority))
    return out[:24]


def _rough_split(prompt: str) -> List[str]:
    rows = re.split("[,\\n;]| and | with ", str(prompt or ""))
    return [_clean(row) for row in rows if _clean(row)][:12]


def _normalize_type(value: Any) -> str:
    allowed = {
        "style",
        "mood",
        "instrumentation",
        "rhythm",
        "structure",
        "production",
        "vocal",
        "negative",
        "reference_safety",
        "other",
    }
    value = _clean(value).lower()
    return value if value in allowed else "other"


def _normalize_priority(value: Any) -> str:
    allowed = {"normal", "low", "violation_only"}
    value = _clean(value).lower()
    return value if value in allowed else "low"


def _is_structured_control(text: str) -> bool:
    req = _clean(text)
    return bool(
        re.fullmatch(
            "(?:exactly\\s+)?[1-9]\\d{1,2}\\s*BPM(?:\\s+tempo)?",
            req,
            flags=re.IGNORECASE,
        )
        or re.fullmatch(
            "[A-Ga-g](?:#|b)?[\\s-]+(?:major|minor)(?:\\s+key)?",
            req,
            flags=re.IGNORECASE,
        )
        or re.fullmatch(
            "(?:in\\s+)?\\d{1,2}\\s*/\\s*\\d{1,2}(?:\\s+(?:time\\s+signature|meter))?",
            req,
            flags=re.IGNORECASE,
        )
    )


def _is_reference_requirement(text: str) -> bool:
    low = text.casefold()
    markers = (
        "reference",
        "inspired by",
        "informed by",
        "style of",
        "similar to",
        "like ",
    )
    return any((marker in low for marker in markers))


def _clean(value: Any) -> str:
    return re.sub("\\s+", " ", str(value or "")).strip()
