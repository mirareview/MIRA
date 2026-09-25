import re
from typing import Any, Dict, List

from t2m_agent.tools.audio_reference import ReferenceAudioEvidence
from t2m_agent.tools.music_reference import MusicReferenceLookup
from t2m_agent.tools.protocol import ToolResult, ToolUse
from t2m_agent.tools.scene_to_music import SceneToMusicLookup
from t2m_agent.tools.specs import tool_definitions


class ToolRegistry:
    def __init__(
        self,
        music_reference: MusicReferenceLookup,
        scene_to_music: SceneToMusicLookup,
        audio_reference: ReferenceAudioEvidence | None = None,
    ):
        self.music_reference = music_reference
        self.scene_to_music = scene_to_music
        self.audio_reference = audio_reference

    def definitions(self) -> List[Dict[str, Any]]:
        return tool_definitions()

    def execute(
        self, tool_use: ToolUse, context: Dict[str, Any] | None = None
    ) -> ToolResult:
        context = dict(context or {})
        try:
            if tool_use.name == "music_reference_lookup":
                return self._music_reference(tool_use, context)
            if tool_use.name == "scene_to_music_lookup":
                return self._scene(tool_use, context)
            if tool_use.name == "track_audio_evidence":
                return self._audio(tool_use, context)
            return ToolResult(
                tool_use_id=tool_use.id,
                name=tool_use.name,
                is_error=True,
                content={"error": "unknown tool"},
            )
        except Exception as exc:
            return ToolResult(
                tool_use_id=tool_use.id,
                name=tool_use.name,
                is_error=True,
                content={"error": str(exc)},
            )

    def _music_reference(
        self, tool_use: ToolUse, context: Dict[str, Any]
    ) -> ToolResult:
        entity = _clean(tool_use.input.get("entity") or tool_use.input.get("query"))
        reference_type = _clean(tool_use.input.get("reference_type")) or "artist"
        if not entity:
            return ToolResult(
                tool_use_id=tool_use.id,
                name=tool_use.name,
                is_error=True,
                content={"error": "empty entity"},
            )
        hint_text = " ".join(
            [
                _clean(tool_use.input.get("reason")),
                _clean(context.get("original_prompt") or context.get("prompt")),
            ]
        )
        result = self.music_reference.search_reference(
            entity=entity, reference_type=reference_type, hint_text=hint_text
        )
        return ToolResult(
            tool_use_id=tool_use.id,
            name=tool_use.name,
            is_error=not bool(result.get("usable_for_prompt") or result.get("sources")),
            content=result,
        )

    def _scene(self, tool_use: ToolUse, context: Dict[str, Any]) -> ToolResult:
        scene_query = _clean(
            tool_use.input.get("scene_query") or tool_use.input.get("query")
        )
        scene_type = _clean(tool_use.input.get("scene_type")) or "mixed"
        prompt = _clean(context.get("original_prompt") or context.get("prompt"))
        result = self.scene_to_music.expand(
            scene_query=scene_query, scene_type=scene_type, prompt=prompt
        )
        return ToolResult(
            tool_use_id=tool_use.id,
            name=tool_use.name,
            is_error=not bool(result.get("usable_for_prompt")),
            content=result,
        )

    def _audio(self, tool_use: ToolUse, context: Dict[str, Any]) -> ToolResult:
        if self.audio_reference is None:
            return ToolResult(
                tool_use_id=tool_use.id,
                name=tool_use.name,
                is_error=True,
                content={"error": "audio tool disabled"},
            )
        query = _clean(tool_use.input.get("query"))
        audio_path = _clean(tool_use.input.get("audio_path"))
        rows = self.audio_reference.run(
            query=query, audio_path=audio_path, context=context
        )
        if not rows:
            return ToolResult(
                tool_use_id=tool_use.id,
                name=tool_use.name,
                is_error=True,
                content={
                    "query": query,
                    "results": [],
                    "provider_errors": self.audio_reference.last_errors,
                },
            )
        return ToolResult(
            tool_use_id=tool_use.id,
            name=tool_use.name,
            content={
                "query": query,
                "results": [row.to_dict() for row in rows],
                "usable_for_prompt": True,
                "confidence": max(row.score for row in rows),
            },
        )


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()
