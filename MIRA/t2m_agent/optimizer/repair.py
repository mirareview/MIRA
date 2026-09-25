import json
import re
from typing import Any, Dict, List
from t2m_agent.schemas import PromptState

REPAIR_PROMPT = 'You are the candidate generator in a text-to-music agent loop.\nThe critic stage has already converted audio-verifier scores into structured feedback.\n\nYour job is NOT to append a small repair note. Create one complete alternate music prompt\nthat interprets the original request through the branch strategy while staying faithful.\n\nOriginal request:\n{original_prompt}\n\nCurrent music prompt:\n{current_prompt}\n\nCurrent lyrics block:\n{current_lyrics}\n\nBranch strategy:\n{branch_strategy}\n\nPassed requirements:\n{passed}\n\nLowest failed/weak checks:\n{failed_checks}\n\nTargeted MusicFlamingo QA:\n{targeted_qa}\n\nLocked passed requirements:\n{locked_passed}\n\nLocked successful repair phrases:\n{locked_repair_phrases}\n\nPersistent failed requirements:\n{persistent_failed}\n\nRecent iterative experience notes:\n{recent_experience_notes}\n\nTree-aligned parent-specific contrast memory:\n{contrastive_memory_view}\n\nRules:\n1. The candidate prompt must be a standalone prompt that can replace the current music prompt.\n2. Preserve the original request, vocal/instrumental intent, and locked passed requirements.\n3. Use failed/weak checks and targeted QA only as priority cues; do not optimize only those cues.\n4. If contrast memory is present, preserve its verified advantages, repair its routed weaknesses, and avoid\n   intensifying edits associated with regressions. Treat numeric deltas as evidence, not text to copy.\n5. Make this candidate audibly different from the current prompt according to the branch strategy.\n6. Do not add new duration, timestamps, BPM, key, Hz/kHz, dB, bar counts, or exact mix numbers.\n7. Do not introduce artist names or references that were not already in the original request.\n8. Keep candidate_music_prompt English-only, concrete, musical, and under 110 words.\n9. If current_lyrics is not "None", preserve it unless the failed requirements clearly need a small lyric change.\n10. If current_lyrics is "None", return lyrics_block as an empty string.\n11. Return ONLY JSON:\n{{"variant_focus":"...","critic_notes":["..."],"candidate_music_prompt":"...","lyrics_block":"","vocal_mode":"instrumental|vocal|auto"}}\n'


class PromptRepairer:

    def __init__(self, text_provider: Any):
        self.text = text_provider

    def refine_candidate(
        self,
        *,
        original_prompt: str,
        current_state: PromptState,
        passed: List[str],
        failed_checks: List[Dict[str, Any]],
        targeted_qa: List[Dict[str, Any]],
        allow_lyrics_block: bool,
        locked_passed: List[str],
        locked_repair_phrases: List[str],
        persistent_failed: List[str],
        recent_experience_notes: List[str],
        branch_strategy: str,
        contrastive_memory_view: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        raw = self.text.text_complete(
            REPAIR_PROMPT.format(
                original_prompt=original_prompt,
                current_prompt=current_state.music_prompt,
                current_lyrics=current_state.lyrics_block or "None",
                branch_strategy=branch_strategy,
                passed=json.dumps(passed, ensure_ascii=False),
                failed_checks=json.dumps(
                    _compact_failed_checks(failed_checks), ensure_ascii=False, indent=2
                ),
                targeted_qa=(
                    json.dumps(targeted_qa, ensure_ascii=False, indent=2)
                    if targeted_qa
                    else "[]"
                ),
                locked_passed=json.dumps(locked_passed, ensure_ascii=False),
                locked_repair_phrases=(
                    "\n".join((f"- {x}" for x in locked_repair_phrases))
                    if locked_repair_phrases
                    else "None"
                ),
                persistent_failed=json.dumps(persistent_failed, ensure_ascii=False),
                recent_experience_notes=(
                    "\n".join(recent_experience_notes)
                    if recent_experience_notes
                    else "None"
                ),
                contrastive_memory_view=(
                    json.dumps(contrastive_memory_view, ensure_ascii=False, indent=2)
                    if contrastive_memory_view
                    else "None"
                ),
            ),
            temperature=0.45,
        )
        obj = _extract_object(raw)
        candidate_prompt = _normalize_text(
            obj.get("candidate_music_prompt")
            or obj.get("music_prompt")
            or obj.get("music_prompt_patch")
            or raw
        )
        (variant_prompt, guard) = variant_prompt_guard(
            candidate_prompt,
            original_prompt=original_prompt,
            failed_checks=failed_checks,
        )
        lyrics_block = _normalize_lyrics(obj.get("lyrics_block", ""))
        vocal_mode = _normalize_text(
            obj.get("vocal_mode", current_state.vocal_mode or "auto")
        ).lower()
        if vocal_mode not in {"instrumental", "vocal", "auto"}:
            vocal_mode = current_state.vocal_mode or "auto"
        if not allow_lyrics_block:
            lyrics_block = ""
        elif not lyrics_block:
            lyrics_block = current_state.lyrics_block
        history = list(current_state.music_prompt_patch_history)
        if variant_prompt:
            history.append(variant_prompt)
        state = PromptState(
            base_music_prompt=current_state.base_music_prompt,
            music_prompt=variant_prompt,
            lyrics_block=lyrics_block,
            vocal_mode=vocal_mode,
            latest_music_prompt_patch=variant_prompt,
            music_prompt_patch_history=history,
            locked_repair_phrases=locked_repair_phrases,
        )
        return {
            "state": state,
            "branch_strategy": branch_strategy,
            "raw": raw,
            "planner": obj,
            "requested_patch": candidate_prompt,
            "patch_guard": guard,
            "music_prompt_patch": variant_prompt,
            "candidate_music_prompt": variant_prompt,
            "tree_contrastive_memory_view": contrastive_memory_view,
        }


def assemble_music_prompt(
    base_prompt: str,
    patch_history: List[str],
    locked_repair_phrases: List[str] | None = None,
) -> str:
    base = _normalize_text(base_prompt)
    locked = [
        _normalize_text(x) for x in locked_repair_phrases or [] if _normalize_text(x)
    ]
    patches = [_normalize_text(x) for x in patch_history if _normalize_text(x)]
    sections = [base]
    if locked:
        sections.append(
            "Locked successful cues to preserve:\n"
            + "\n".join((f"- {x}" for x in locked))
        )
    if patches:
        sections.append("Focused repair for the next generation:\n" + patches[-1])
    return "\n\n".join(sections)


def render_prompt_for_log(state: PromptState) -> str:
    if state.lyrics_block.strip():
        return f"[vocal_mode={state.vocal_mode}]\n[music_prompt]\n{state.music_prompt}\n\n[lyrics_block]\n{state.lyrics_block}"
    return f"[vocal_mode={state.vocal_mode}]\n[music_prompt]\n{state.music_prompt}"


def _extract_object(text: str) -> Dict[str, Any]:
    try:
        obj = json.loads((text or "").strip())
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        pass
    match = re.search("\\{[\\s\\S]*\\}", text or "")
    if not match:
        return {}
    try:
        obj = json.loads(match.group(0))
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return {}


def _normalize_text(value: Any) -> str:
    text = re.sub("\\s+", " ", str(value or "")).strip()
    return "" if text.lower() in {"none", "null", "n/a", "na"} else text


def _normalize_lyrics(value: Any) -> str:
    text = str(value or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if text.lower() in {"none", "null", "n/a", "na"}:
        return ""
    lines = [re.sub("[ \\t]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join((line for line in lines if line))


def variant_prompt_guard(
    prompt: str, *, original_prompt: str, failed_checks: List[Dict[str, Any]]
) -> tuple[str, Dict[str, Any]]:
    original_candidate = _normalize_text(prompt)
    guard: Dict[str, Any] = {
        "changed": False,
        "removed_sentences": [],
        "fallback_used": False,
    }
    sentences = _split_sentences(original_candidate)
    kept: List[str] = []
    for sentence in sentences:
        reason = _variant_sentence_rejection_reason(sentence, original_prompt)
        if reason:
            guard["changed"] = True
            guard["removed_sentences"].append({"sentence": sentence, "reason": reason})
            continue
        kept.append(sentence)
    cleaned = " ".join(kept)
    cleaned = _strip_repeated_labels(cleaned)
    cleaned = _clip_words(cleaned, 110)
    if len(cleaned.split()) < 8:
        fallback = _fallback_patch_from_failures(failed_checks)
        cleaned = _clip_words(f"{_normalize_text(original_prompt)} {fallback}", 110)
        guard["changed"] = True
        guard["fallback_used"] = True
    guard["final_word_count"] = len(cleaned.split()) if cleaned else 0
    guard["original_word_count"] = (
        len(original_candidate.split()) if original_candidate else 0
    )
    return (cleaned, guard)


def _compact_failed_checks(checks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for row in sorted(checks, key=lambda x: float(x.get("p_yes", 0.0)))[:8]:
        rows.append(
            {
                "requirement": row.get("requirement"),
                "p_yes": round(float(row.get("p_yes", 0.0)), 3),
                "status": row.get("status", "fail"),
            }
        )
    return rows


def _split_sentences(text: str) -> List[str]:
    text = _normalize_text(text)
    if not text:
        return []
    parts = re.split("(?<=[.!?])\\s+|;\\s+", text)
    return [
        _normalize_text(part.strip(" -"))
        for part in parts
        if _normalize_text(part.strip(" -"))
    ]


def _variant_sentence_rejection_reason(sentence: str, original_prompt: str) -> str:
    low = sentence.lower()
    original_low = _normalize_text(original_prompt).lower()
    if re.search("\\b(?:exactly|clone|copy|imitate)\\b", low):
        return "copy/clone language"
    technical_patterns = [
        "\\b\\d+(?:\\.\\d+)?\\s*(?:bpm|hz|khz|db|ms)\\b",
        "\\b\\d+(?:\\.\\d+)?\\s*(?:minute|minutes|min|second|seconds|hours?)\\b",
        "\\b\\d+\\s*(?:bar|bars)\\b",
    ]
    for pattern in technical_patterns:
        for match in re.finditer(pattern, low):
            if match.group(0) not in original_low:
                return "new technical control"
    if len(sentence.split()) > 70:
        return "overlong sentence"
    return ""


def _strip_repeated_labels(text: str) -> str:
    text = re.sub("\\[[A-Z][A-Z /_-]{2,}\\]\\s*", "", text or "")
    text = re.sub("\\b([A-Za-z][A-Za-z -]{2,18}:)\\s*", "", text)
    return _normalize_text(text)


def _clip_words(text: str, limit: int) -> str:
    words = _normalize_text(text).split()
    if len(words) <= limit:
        return " ".join(words)
    return " ".join(words[:limit]).rstrip(" ,;") + "."


def _fallback_patch_from_failures(checks: List[Dict[str, Any]]) -> str:
    targets = [
        str(row.get("requirement") or "").strip()
        for row in sorted(checks, key=lambda x: float(x.get("p_yes", 0.0)))[:2]
    ]
    targets = [target for target in targets if target]
    if not targets:
        return "Make the weakest requested musical traits more explicit while preserving the original mood, instrumentation, and structure."
    if len(targets) == 1:
        return f"Make {targets[0]} clearly audible while preserving the original mood, instrumentation, and structure."
    return f"Make {targets[0]} and {targets[1]} clearly audible while preserving the original mood, instrumentation, and structure."
