import re
from typing import Any, Dict, Optional

from t2m_agent.schemas import GenerationControls, PromptState


def guess_vocal_intent(text: str) -> Optional[bool]:
    low = (text or "").lower()
    instrumental = ("instrumental", "no vocal", "without vocals", "no lyrics", "bgm")
    vocal = ("vocal", "lyrics", "singer", "sung", "male voice", "female voice", "choir")
    if any(key in low for key in instrumental):
        return True
    if any(key in low for key in vocal):
        return False
    return None


def extract_structured_controls(text: str) -> Dict[str, Any]:
    src = str(text or "")
    controls: Dict[str, Any] = {}
    bpm = re.search(r"\b([1-9]\d{1,2})\s*BPM\b", src, flags=re.IGNORECASE)
    if bpm:
        controls["bpm"] = int(bpm.group(1))
    key = re.search(
        r"\b([A-Ga-g](?:#|b)?)[\s-]+(major|minor)\b", src, flags=re.IGNORECASE
    )
    if key:
        note = key.group(1)
        controls["key_scale"] = f"{note[0].upper()}{note[1:]} {key.group(2).lower()}"
    ts = re.search(r"\b(\d{1,2})\s*/\s*(\d{1,2})\b", src)
    if ts:
        controls["time_signature"] = f"{ts.group(1)}/{ts.group(2)}"
    return controls


def normalize_optional_text(value: Any) -> str:
    text = str(value or "").strip()
    if text.lower() in {"none", "null", "n/a", "na"}:
        return ""
    return text


def resolve_generation_controls(
    *,
    item: Dict[str, Any],
    state: PromptState,
    original_prompt: str,
    instrumental_default: bool,
    supports_structured_controls: bool,
) -> GenerationControls:
    explicit_lyrics = normalize_optional_text(item.get("lyrics", ""))
    state_lyrics = normalize_optional_text(state.lyrics_block)
    lyrics = explicit_lyrics or state_lyrics

    if item.get("is_instrumental", None) is not None:
        is_instrumental = bool(item.get("is_instrumental"))
    elif lyrics:
        is_instrumental = False
    elif state.vocal_mode == "instrumental":
        is_instrumental = True
    elif state.vocal_mode == "vocal":
        is_instrumental = False
    else:
        guess = guess_vocal_intent(f"{original_prompt}\n{state.music_prompt}")
        is_instrumental = instrumental_default if guess is None else guess

    if is_instrumental:
        lyrics = ""
        lyrics_optimizer = False
    elif item.get("lyrics_optimizer", None) is not None:
        lyrics_optimizer = bool(item.get("lyrics_optimizer"))
    else:
        lyrics_optimizer = not bool(lyrics)

    controls = GenerationControls(
        is_instrumental=is_instrumental,
        lyrics_optimizer=lyrics_optimizer,
        lyrics=lyrics or None,
    )
    if supports_structured_controls:
        parsed = extract_structured_controls(original_prompt)
        controls.bpm = parsed.get("bpm")
        controls.key_scale = parsed.get("key_scale", "")
        controls.time_signature = parsed.get("time_signature", "")
    return controls
