import re
from typing import Any, Dict, List

from t2m_agent.tools.music_reference import (
    _confidence,
    _extract_traits,
    _verified_traits,
)
from t2m_agent.tools.planner import build_generation_plan
from t2m_agent.web.search import WebSearch


SCENE_LEXICON: Dict[str, str] = {
    "study": "calm focus music with lo-fi hip hop, soft drums, warm pads, relaxed tempo, low distraction, and gentle repetitive melodic patterns.",
    "focus": "focused ambient or downtempo music with steady pulse, restrained dynamics, soft pads, subtle bass, and non-distracting repetition.",
    "gaming": "energetic game jingle traits with bright synth melody, playful rhythm, punchy percussion, short memorable hook, and upbeat mood.",
    "space": "cosmic ambient electronic traits with synth pads, slow motion, reverb-heavy space, deep bass, twinkling high textures, and dreamy atmosphere.",
    "nebula": "ethereal cosmic ambient traits with soft synth pads, slow downtempo pulse, reverb-heavy space, twinkling accents, and drifting mood.",
    "vlog": "bright relaxed background music with clean guitar or Rhodes, soft lo-fi drums, warm bass, cheerful mood, and unobtrusive structure.",
}


class SceneToMusicLookup:
    def __init__(self, search: WebSearch, text_provider: Any = None):
        self.search = search
        self.text_provider = text_provider
        self.last_errors: List[Dict[str, Any]] = []

    def expand(
        self, scene_query: str, scene_type: str = "mixed", prompt: str = ""
    ) -> Dict[str, Any]:
        scene_query = _clean(scene_query)
        scene_type = _clean(scene_type) or "mixed"
        prompt = _clean(prompt)
        if not scene_query and not prompt:
            return self._empty(scene_query, scene_type, "empty scene_query")

        blob = f"{scene_query} {prompt}"
        sources: List[Dict[str, Any]] = []
        for query in self._queries(scene_query or prompt):
            for row in self.search.music_web_search(query):
                sources.append(row.to_dict())
                blob += " " + " ".join([row.title, row.extract])
        self.last_errors = list(self.search.last_errors)

        fallback_used = False
        traits = _extract_traits(blob)
        if len(_flatten(traits)) < 2:
            lex = self._lexicon_blob(scene_query or prompt)
            if lex:
                blob += " " + lex
                sources.append(
                    {
                        "source": "static.scene_lexicon",
                        "query": scene_query or prompt,
                        "title": "scene lexicon fallback",
                        "url": "static://scene-lexicon",
                        "extract": lex,
                        "metadata": {"fallback": True},
                    }
                )
                fallback_used = True

        traits = _extract_traits(blob)
        confidence = _confidence(traits, len(sources))
        if fallback_used:
            confidence = min(max(confidence, 0.62), 0.68)
        usable = confidence >= 0.55 and len(_flatten(traits)) >= 2
        plan = build_generation_plan(
            text_provider=self.text_provider,
            prompt=prompt,
            source_query=scene_query or _compact_scene(prompt),
            reference_type=f"scene:{scene_type}",
            sources=sources,
            traits=traits,
            confidence=confidence,
        )
        return {
            "scene_query": scene_query or _compact_scene(prompt),
            "scene_type": scene_type,
            "genres": traits["genres"],
            "styles": traits["styles"],
            "production_traits": traits["production_traits"],
            "instrumentation": traits["instrumentation"],
            "mood_energy": traits["mood_energy"],
            "confidence": round(confidence, 3),
            "usable_for_prompt": usable,
            "sources": sources,
            "verified_traits": _verified_traits(traits, confidence),
            "source_claims": plan["source_claims"],
            "reference_plan": plan["reference_plan"],
            "plan_mode": plan["plan_mode"],
            "fallback_used": fallback_used,
            "provider_errors": self.last_errors,
            "risk": (
                "Scene traits inferred from fallback; keep constraints soft."
                if fallback_used
                else ""
            ),
        }

    def _queries(self, scene_query: str) -> List[str]:
        compact = _compact_scene(scene_query)
        return [
            f"{compact} music traits",
            f"{compact} genre mood music",
            f"{compact} soundtrack style",
        ][:3]

    def _lexicon_blob(self, text: str) -> str:
        low = text.casefold()
        chunks = [value for key, value in SCENE_LEXICON.items() if key in low]
        return " ".join(chunks)

    def _empty(self, scene_query: str, scene_type: str, error: str) -> Dict[str, Any]:
        return {
            "scene_query": scene_query,
            "scene_type": scene_type,
            "genres": [],
            "styles": [],
            "production_traits": [],
            "instrumentation": [],
            "mood_energy": [],
            "confidence": 0.0,
            "usable_for_prompt": False,
            "sources": [],
            "verified_traits": [],
            "fallback_used": False,
            "provider_errors": [],
            "risk": "No scene evidence.",
            "error": error,
        }


def _flatten(traits: Dict[str, List[str]]) -> List[str]:
    out: List[str] = []
    for values in traits.values():
        out.extend(values)
    return out


def _compact_scene(text: str) -> str:
    words = re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]+", text)
    return " ".join(words[:10]) or _clean(text)


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()
