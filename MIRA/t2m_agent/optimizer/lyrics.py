import json
import re
from typing import Any


LYRICS_PROMPT = """You write compact singable lyrics for a text-to-music generation backend.

Music prompt:
{music_prompt}

Original user request:
{original_prompt}

Rules:
1. Use only information implied by the prompt. Do not add named artists, copyrighted lyrics, or unrelated story details.
2. Write concise original English lyrics suitable for about {duration_sec} seconds.
3. Include simple section tags from this set when useful: [intro-short], [verse], [chorus], [bridge], [outro-short].
4. Keep lines short, singable, and rhythmically natural.
5. If the prompt asks for wordless vocals, chants, choir, hums, or vocables, use syllables like "ah", "oh", "la", not semantic lyrics.
6. Return ONLY JSON:
{{"lyrics_block":"..."}}
"""


class LyricsGenerator:
    def __init__(self, text_provider: Any):
        self.text = text_provider

    def generate(
        self, *, original_prompt: str, music_prompt: str, duration_sec: int
    ) -> str:
        raw = self.text.text_complete(
            LYRICS_PROMPT.format(
                original_prompt=original_prompt,
                music_prompt=music_prompt,
                duration_sec=max(15, int(duration_sec)),
            ),
            temperature=0.45,
        )
        obj = _extract_object(raw)
        lyrics = _normalize_lyrics(obj.get("lyrics_block") or raw)
        return lyrics[:2400]


def _extract_object(text: str) -> dict[str, Any]:
    try:
        obj = json.loads((text or "").strip())
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", text or "")
    if not match:
        return {}
    try:
        obj = json.loads(match.group(0))
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return {}


def _normalize_lyrics(value: Any) -> str:
    text = str(value or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    return "\n".join(lines)
