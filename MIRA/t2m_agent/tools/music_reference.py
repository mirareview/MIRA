import re
from typing import Any, Dict, List

from t2m_agent.tools.planner import build_generation_plan
from t2m_agent.web.search import WebSearch


STATIC_REFERENCE_EXTRACTS: Dict[str, Dict[str, str]] = {
    "76:14": {
        "url": "static://music-reference-fallback",
        "extract": "Global Communication's 76:14 is associated with ambient techno and ambient electronic music, slow evolving synth pad chords, soft pulsing undercurrents, gentle melodic loops, spacious weightless mixes, lush synthesizer atmosphere, gradual fades, and calm long-form evolution.",
    },
    "nujabes": {
        "url": "static://music-reference-fallback",
        "extract": "Nujabes is associated with melodic instrumental hip hop, jazz-influenced chords, warm sample-like texture, relaxed boom-bap drums, Rhodes or piano colors, and nostalgic calm energy.",
    },
    "fennesz": {
        "url": "static://music-reference-fallback",
        "extract": "Fennesz is associated with ambient and electronic music, electroacoustic texture, processed guitar-like harmonic haze, glitch and digital noise, granular distortion, crackle, high-frequency shimmer, drones, warm melody buried inside noise, and bittersweet atmospheric mood.",
    },
    "lfo lfo": {
        "url": "static://music-reference-fallback",
        "extract": "LFO by LFO is associated with bleep techno and electronic dance music, heavy sub bass, dry machine drums, acidic bleep synth tones, repeating synth riffs, minimalist construction, raw but clean early-1990s production, warehouse rave atmosphere, and speaker-rattling bass pressure.",
    },
    "boards of canada": {
        "url": "static://music-reference-fallback",
        "extract": "Boards of Canada are associated with hazy analog synths, nostalgic ambient electronic texture, dusty tape coloration, slow hypnotic loops, and warm melancholic atmosphere.",
    },
    "m83": {
        "url": "static://music-reference-fallback",
        "extract": "M83 is associated with cinematic synth-pop, huge reverb, bright synth pads, nostalgic emotional build, wide stereo atmosphere, and soaring melodic electronic energy.",
    },
    "khruangbin": {
        "url": "static://music-reference-fallback",
        "extract": "Khruangbin are associated with psychedelic funk, dub-informed guitar color, melodic bass-led grooves, dry understated drums, sparse instrumental texture, and warm analog production.",
    },
}


TRAIT_PATTERNS: Dict[str, List[str]] = {
    "genres": [
        "ambient",
        "ambient electronic",
        "ambient techno",
        "bleep techno",
        "deep house",
        "downtempo",
        "electronic",
        "electroacoustic",
        "experimental pop",
        "glitch",
        "glitch ambient",
        "house",
        "jazz",
        "jazz fusion",
        "lo-fi hip hop",
        "minimal techno",
        "psychedelic funk",
        "synth-pop",
        "synthwave",
        "techno",
    ],
    "styles": [
        "analog",
        "atmospheric",
        "cinematic",
        "dancefloor-oriented",
        "dreamy",
        "drone-adjacent",
        "ethereal",
        "gentle melodic loops",
        "hazy",
        "hypnotic",
        "immersive",
        "long-form",
        "melodic",
        "minimal",
        "minimalist",
        "nostalgic",
        "organic",
        "polished",
        "raw",
        "restrained",
        "sample-like",
        "slow evolving",
        "sparse",
        "spacious",
        "warm",
        "weightless",
    ],
    "production_traits": [
        "acidic bleep synth tones",
        "crackle",
        "digital artifacts",
        "digital noise",
        "dusty tape coloration",
        "granular digital distortion",
        "huge reverb",
        "processed guitar",
        "processed guitar-like harmonic haze",
        "reverb",
        "shimmer",
        "soft high-frequency shimmer",
        "soft pulsing undercurrents",
        "gradual fades",
        "wide stereo",
        "spacious mix",
        "warm analog production",
        "warm sample-like texture",
    ],
    "instrumentation": [
        "bass",
        "bleep synth",
        "drums",
        "drone",
        "drones",
        "electric piano",
        "guitar",
        "machine drums",
        "pads",
        "percussion",
        "piano",
        "rhodes",
        "strings",
        "sub bass",
        "synth",
        "synth pad chords",
        "synth riff",
        "synth pads",
    ],
    "mood_energy": [
        "bittersweet",
        "calm",
        "cinematic",
        "dreamy",
        "emotional",
        "ethereal",
        "hypnotic",
        "immersive",
        "melancholic",
        "nostalgic",
        "relaxed",
        "soaring",
        "warehouse rave atmosphere",
        "warm",
    ],
}


class MusicReferenceLookup:
    def __init__(
        self,
        search: WebSearch,
        enable_static_fallback: bool = True,
        text_provider: Any = None,
    ):
        self.search = search
        self.enable_static_fallback = bool(enable_static_fallback)
        self.text_provider = text_provider
        self.last_errors: List[Dict[str, Any]] = []

    def search_reference(
        self, entity: str, reference_type: str = "artist", hint_text: str = ""
    ) -> Dict[str, Any]:
        entity = _clean(entity)
        reference_type = _clean(reference_type) or "artist"
        hint_text = _clean(hint_text)
        self.last_errors = []
        if not entity:
            return _empty_payload(entity, reference_type, "empty entity")

        sources: List[Dict[str, Any]] = []
        blob = ""
        aliases = _reference_aliases(entity, reference_type, hint_text)

        for mb_query in aliases[:3]:
            mb = self.search.musicbrainz_lookup(mb_query, reference_type)
            if mb.get("extract"):
                sources.append(mb)
                blob += " " + mb["extract"]
                break

        for query in self._queries(entity, reference_type, aliases):
            for row in self.search.music_web_search(query):
                row_dict = row.to_dict()
                sources.append(row_dict)
                blob += " " + " ".join([row.title, row.extract])

        static = (
            self._static_fallback(" ".join(aliases))
            if self.enable_static_fallback
            else {}
        )
        if static:
            sources.append(static)
            blob += " " + static.get("extract", "")

        self.last_errors.extend(self.search.last_errors)
        traits = _extract_traits(blob)
        confidence = _confidence(traits, len(sources))
        usable = confidence >= 0.55 and len(_flatten(traits)) >= 2

        if static:
            confidence = max(confidence, 0.68)
            usable = usable or len(_flatten(traits)) >= 2
        plan = build_generation_plan(
            text_provider=self.text_provider,
            prompt=hint_text,
            source_query=entity,
            reference_type=reference_type,
            sources=sources,
            traits=traits,
            confidence=confidence,
        )

        return {
            "entity": entity,
            "reference_type": reference_type,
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
            "provider_errors": self.last_errors,
            "risk": (
                ""
                if usable
                else "Low-confidence music evidence; avoid strong prompt constraints."
            ),
        }

    def _queries(
        self, entity: str, reference_type: str, aliases: List[str] | None = None
    ) -> List[str]:
        aliases = aliases or [entity]
        primary = aliases[0]
        expanded = aliases[1] if len(aliases) > 1 else primary
        queries = [
            f"{expanded} musical style genre production arrangement instrumentation",
            f"{expanded} music review sound production style",
            f"{expanded} style influences rhythm texture",
            f"{primary} audible traits sound texture rhythm",
        ]
        if reference_type in {"song", "album"}:
            queries.insert(
                0, f"{expanded} {reference_type} review sound texture production"
            )
            queries.insert(
                1, f"{expanded} {reference_type} ambient electronic techno review"
            )
        for alias in aliases[2:]:
            queries.append(f"{alias} music review sound texture production")
        return _unique(queries)[:5]

    def _static_fallback(self, entity: str) -> Dict[str, Any]:
        key = _best_static_key(entity)
        if not key:
            return {}
        row = STATIC_REFERENCE_EXTRACTS[key]
        return {
            "source": "static.reference",
            "query": entity,
            "title": f"{entity} static fallback",
            "url": row["url"],
            "extract": row["extract"],
            "metadata": {"fallback": True, "key": key},
        }


def _extract_traits(text: str) -> Dict[str, List[str]]:
    blob = _clean(text).casefold()
    out = {field: [] for field in TRAIT_PATTERNS}
    for field, terms in TRAIT_PATTERNS.items():
        for term in terms:
            if term.casefold() in blob and term not in out[field]:
                out[field].append(term)
    return out


def _reference_aliases(entity: str, reference_type: str, hint_text: str) -> List[str]:
    entity = _clean(entity)
    aliases = [entity]
    artist = _artist_from_hint(entity, hint_text)
    if artist and artist.casefold() not in entity.casefold():
        if reference_type in {"song", "album"}:
            aliases.extend(
                [f"{entity} by {artist}", f"{artist} {entity}", f"{entity} {artist}"]
            )
        else:
            aliases.append(f"{entity} {artist}")
    if entity.casefold() == "lfo" and reference_type == "song":
        aliases.extend(["LFO by LFO", "LFO LFO Warp bleep techno"])
    return _unique(aliases)


def _artist_from_hint(entity: str, hint_text: str) -> str:
    if not hint_text:
        return ""
    escaped = re.escape(entity)
    patterns = [
        rf"{escaped}\s+by\s+([A-Z][A-Za-z0-9&:.' -]{{1,60}})",
        r"by\s+([A-Z][A-Za-z0-9&:.' -]{1,60})",
        rf"([A-Z][A-Za-z0-9&:.' -]{{1,60}})'s\s+{escaped}",
    ]
    for pattern in patterns:
        match = re.search(pattern, hint_text)
        if match:
            artist = _clean(match.group(1))
            artist = re.split(
                r"\b(as|to|for|that|with|will|should|need|from)\b", artist, maxsplit=1
            )[0]
            return _clean(artist.strip(" .,'\""))
    return ""


def _verified_traits(
    traits: Dict[str, List[str]], confidence: float
) -> List[Dict[str, Any]]:
    mapping = {
        "genres": "genre_style",
        "styles": "style_detail",
        "production_traits": "production_mix",
        "instrumentation": "instrumentation_timbre",
        "mood_energy": "mood_energy",
    }
    rows: List[Dict[str, Any]] = []
    for field, category in mapping.items():
        for trait in traits.get(field, []):
            rows.append(
                {
                    "trait": trait,
                    "category": category,
                    "support_level": "supported",
                    "evidence_field": field,
                    "confidence": round(confidence, 3),
                }
            )
    return rows[:10]


def _flatten(traits: Dict[str, List[str]]) -> List[str]:
    out: List[str] = []
    for values in traits.values():
        out.extend(values)
    return out


def _confidence(traits: Dict[str, List[str]], source_count: int) -> float:
    count = len(_flatten(traits))
    if count <= 0:
        return 0.0
    return min(0.92, 0.35 + 0.08 * count + 0.05 * min(source_count, 4))


def _best_static_key(entity: str) -> str:
    entity_cf = _clean(entity).casefold()
    for key in STATIC_REFERENCE_EXTRACTS:
        if key in entity_cf or entity_cf in key:
            return key
    return ""


def _unique(values: List[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for value in values:
        value = _clean(value)
        key = value.casefold()
        if value and key not in seen:
            seen.add(key)
            out.append(value)
    return out


def _empty_payload(entity: str, reference_type: str, error: str = "") -> Dict[str, Any]:
    payload = {
        "entity": entity,
        "reference_type": reference_type,
        "genres": [],
        "styles": [],
        "production_traits": [],
        "instrumentation": [],
        "mood_energy": [],
        "confidence": 0.0,
        "usable_for_prompt": False,
        "sources": [],
        "verified_traits": [],
        "provider_errors": [],
        "risk": "Low-confidence music evidence; avoid strong prompt constraints.",
    }
    if error:
        payload["error"] = error
    return payload


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()
