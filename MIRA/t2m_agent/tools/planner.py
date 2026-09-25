import json
import re
from typing import Any, Dict, List

from t2m_agent.tools.protocol import extract_json_object


PLAN_FIELDS = (
    "style_anchor",
    "arrangement_plan",
    "sound_design",
    "rhythm_groove",
    "mix_space",
    "mood_energy",
    "avoid",
)


PLAN_EXTRACTOR_PROMPT = """You translate music reference evidence into an actionable text-to-music generation plan.
Return ONLY JSON.

Original prompt:
{prompt}

Reference:
- query: {source_query}
- type: {reference_type}

Sources:
{sources_json}

Known normalized traits:
{traits_json}

Rules:
- Do not say to copy, clone, imitate, or sound exactly like the reference.
- Do not include artist, album, or song names in the plan text.
- Only expand the vague reference/style/scene part of the original prompt.
- Do not restate, rewrite, intensify, or reinterpret explicit user requirements already present in the prompt.
- Do not add duration, BPM, key, bar counts, exact timestamps, or new structural sections.
- If the prompt already specifies duration, instrumentation, structure, breakdowns, or ending behavior, leave those alone.
- Prefer concrete style, timbre, space, mood, and failure-avoidance instructions over tag lists.
- Use only source-supported or prompt-supported musical ideas.
- Convert vague adjectives into audible strategy where possible.
- Every reference_plan item should be a compact phrase, not a full sentence.
- Aim for 3-8 words per item.
- Do not use colons inside list items.

JSON shape:
{{
  "source_claims": [
    {{"claim":"short evidence claim", "support":"source snippet or normalized trait", "confidence":0.0}}
  ],
  "reference_plan": {{
    "style_anchor": ["short style phrase"],
    "arrangement_plan": ["short arrangement phrase"],
    "sound_design": ["short timbre phrase"],
    "rhythm_groove": ["short groove phrase"],
    "mix_space": ["short space phrase"],
    "mood_energy": ["short mood phrase"],
    "avoid": ["short avoid phrase"]
  }}
}}
"""


def build_generation_plan(
    *,
    text_provider: Any = None,
    prompt: str = "",
    source_query: str = "",
    reference_type: str = "",
    sources: List[Dict[str, Any]] | None = None,
    traits: Dict[str, List[str]] | None = None,
    confidence: float = 0.0,
) -> Dict[str, Any]:
    sources = sources or []
    traits = traits or {}
    if text_provider is not None and sources:
        try:
            obj = _llm_plan(
                text_provider=text_provider,
                prompt=prompt,
                source_query=source_query,
                reference_type=reference_type,
                sources=sources,
                traits=traits,
            )
            plan = _normalize_plan(obj.get("reference_plan"))
            claims = _normalize_claims(obj.get("source_claims"), confidence)
            if _plan_has_content(plan) and claims:
                return {
                    "source_claims": claims,
                    "reference_plan": plan,
                    "plan_mode": "llm_extractor",
                }
        except Exception:
            pass
    return {
        "source_claims": _claims_from_traits(traits, confidence),
        "reference_plan": fallback_plan_from_traits(traits),
        "plan_mode": "trait_fallback",
    }


def compose_plan_addendum(reference_plan: Dict[str, Any]) -> str:
    plan = _normalize_plan(reference_plan)
    primary = _collect_phrases(
        plan, ("sound_design", "mix_space", "style_anchor"), limit=4
    )
    secondary = _collect_phrases(plan, ("mood_energy", "avoid"), limit=3)
    bullets: List[str] = []
    if primary:
        bullets.append("; ".join(primary[:3]))
    if secondary:
        bullets.append("; ".join(secondary[:2]))
    if len(bullets) == 1 and len(primary) > 3:
        bullets.append("; ".join(primary[3:5]))
    return "\n- ".join(bullets[:2])


def merge_reference_plans(plans: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    merged = {field: [] for field in PLAN_FIELDS}
    for plan in plans:
        normalized = _normalize_plan(plan)
        for field in PLAN_FIELDS:
            for value in normalized.get(field, []):
                if value not in merged[field]:
                    merged[field].append(value)
    return {field: values[:4] for field, values in merged.items()}


def fallback_plan_from_traits(traits: Dict[str, List[str]]) -> Dict[str, List[str]]:
    genres = _values(traits, "genres")
    styles = _values(traits, "styles")
    production = _values(traits, "production_traits")
    instrumentation = _values(traits, "instrumentation")
    mood = _values(traits, "mood_energy")
    return {
        "style_anchor": [_sentence("Use", genres[:3] + styles[:2])],
        "arrangement_plan": [],
        "sound_design": [_sentence("Feature", production[:4])],
        "rhythm_groove": [
            _sentence(
                "Build around",
                [
                    x
                    for x in instrumentation
                    if x
                    in {
                        "bass",
                        "drums",
                        "percussion",
                        "machine drums",
                        "sub bass",
                        "synth riff",
                    }
                ][:4],
            )
        ],
        "mix_space": [
            _sentence(
                "Shape the space with",
                [
                    x
                    for x in production
                    if "reverb" in x or "space" in x or "stereo" in x
                ][:3],
            )
        ],
        "mood_energy": [_sentence("Keep the energy", mood[:3])],
        "avoid": [],
    }


def _llm_plan(
    *,
    text_provider: Any,
    prompt: str,
    source_query: str,
    reference_type: str,
    sources: List[Dict[str, Any]],
    traits: Dict[str, List[str]],
) -> Dict[str, Any]:
    source_rows = []
    for row in sources[:8]:
        source_rows.append(
            {
                "source": row.get("source"),
                "title": row.get("title"),
                "url": row.get("url"),
                "extract": _clip(row.get("extract"), 700),
            }
        )
    raw = text_provider.text_complete(
        PLAN_EXTRACTOR_PROMPT.format(
            prompt=_clip(prompt, 1200),
            source_query=_clip(source_query, 120),
            reference_type=_clip(reference_type, 40),
            sources_json=json.dumps(source_rows, ensure_ascii=False, indent=2),
            traits_json=json.dumps(traits, ensure_ascii=False, indent=2),
        ),
        temperature=0.0,
    )
    return extract_json_object(raw)


def _normalize_plan(plan: Any) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {field: [] for field in PLAN_FIELDS}
    if not isinstance(plan, dict):
        return out
    for field in PLAN_FIELDS:
        values = plan.get(field)
        if isinstance(values, str):
            values = [values]
        if not isinstance(values, list):
            continue
        for value in values:
            cleaned = _clean(value)
            cleaned = _strip_explicit_scope(cleaned)
            cleaned = _phrase(cleaned)
            if cleaned and cleaned not in out[field]:
                out[field].append(cleaned)
    return out


def _normalize_claims(claims: Any, default_confidence: float) -> List[Dict[str, Any]]:
    if not isinstance(claims, list):
        return []
    out: List[Dict[str, Any]] = []
    for row in claims:
        if not isinstance(row, dict):
            continue
        claim = _clean(row.get("claim"))
        support = _clean(row.get("support"))
        if not claim or not support:
            continue
        out.append(
            {
                "claim": claim,
                "support": support,
                "confidence": _coerce_float(row.get("confidence"), default_confidence),
            }
        )
    return out[:8]


def _claims_from_traits(
    traits: Dict[str, List[str]], confidence: float
) -> List[Dict[str, Any]]:
    claims: List[Dict[str, Any]] = []
    for values in traits.values():
        for value in values:
            claims.append({"claim": value, "support": value, "confidence": confidence})
    return claims[:8]


def _plan_has_content(plan: Dict[str, List[str]]) -> bool:
    return any(bool(values) for values in plan.values())


def _values(traits: Dict[str, List[str]], key: str) -> List[str]:
    return [str(x).strip() for x in traits.get(key, []) if str(x).strip()]


def _sentence(prefix: str, values: List[str]) -> str:
    values = [x for x in values if x]
    if not values:
        return ""
    return f"{prefix} " + ", ".join(values) + "."


def _clip(value: Any, limit: int) -> str:
    text = _clean(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _strip_explicit_scope(value: str) -> str:
    text = _clean(value)
    if not text:
        return ""
    low = text.casefold()
    blocked = (
        "90-second",
        "90 second",
        "90s",
        "duration",
        "bpm",
        "bar ",
        "bars",
        "timestamp",
        "breakdown",
        "final return",
        "ending behavior",
        "exactly",
    )
    if any(token in low for token in blocked):
        return ""
    return text


def _collect_phrases(
    plan: Dict[str, List[str]], fields: tuple[str, ...], limit: int
) -> List[str]:
    out: List[str] = []
    for field in fields:
        for value in plan.get(field, []):
            phrase = _phrase(_strip_explicit_scope(value))
            if phrase and phrase not in out:
                out.append(phrase)
            if len(out) >= limit:
                return out
    return out


def _phrase(value: str) -> str:
    text = _clean(value)
    if not text:
        return ""
    text = re.sub(
        r"^(use|keep|let|treat|shape|feature|build around|maintain|infuse|incorporate)\s+",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"^(avoid|no)\s+", "avoid ", text, flags=re.IGNORECASE)
    text = text.strip(" .;:-")
    pieces = re.split(r";|\.|\s+-\s+|\s+—\s+", text)
    text = _clean(pieces[0] if pieces else text)
    words = text.split()
    if len(words) > 10:
        text = " ".join(words[:10])
    return text.strip(" ,.;:-")


def _coerce_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default or 0.0)
