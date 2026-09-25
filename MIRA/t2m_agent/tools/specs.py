from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


def tool_specs() -> List[ToolSpec]:
    return [
        ToolSpec(
            name="music_reference_lookup",
            description="Ground named artist, song, or album references into supported musical traits.",
            input_schema={
                "type": "object",
                "properties": {
                    "entity": {"type": "string"},
                    "reference_type": {
                        "type": "string",
                        "enum": ["artist", "song", "album"],
                    },
                    "reason": {"type": "string"},
                },
                "required": ["entity", "reference_type", "reason"],
            },
        ),
        ToolSpec(
            name="scene_to_music_lookup",
            description="Ground vague scene, function, visual, or use-case intent into music traits.",
            input_schema={
                "type": "object",
                "properties": {
                    "scene_query": {"type": "string"},
                    "scene_type": {
                        "type": "string",
                        "enum": ["use_case", "visual", "function", "mixed"],
                    },
                    "reason": {"type": "string"},
                },
                "required": ["scene_query", "reason"],
            },
        ),
        ToolSpec(
            name="track_audio_evidence",
            description="Caption a local reference audio file or a specific track preview into audible traits.",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "audio_path": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["reason"],
            },
        ),
    ]


def tool_definitions() -> List[Dict[str, Any]]:
    return [spec.to_dict() for spec in tool_specs()]
