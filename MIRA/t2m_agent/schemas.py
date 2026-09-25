from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class SearchResult:
    title: str
    url: str
    extract: str
    source: str
    language: str = "en"
    query: str = ""
    score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Requirement:
    text: str
    type: str = "other"
    repair_priority: str = "low"
    source: str = "user_core"
    editable: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PromptState:
    base_music_prompt: str
    music_prompt: str
    lyrics_block: str = ""
    vocal_mode: str = "auto"
    latest_music_prompt_patch: str = ""
    music_prompt_patch_history: List[str] = field(default_factory=list)
    locked_repair_phrases: List[str] = field(default_factory=list)
    dimension_cues: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GenerationControls:
    is_instrumental: bool = True
    lyrics_optimizer: bool = False
    lyrics: Optional[str] = None
    bpm: Optional[int] = None
    key_scale: str = ""
    time_signature: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RoundDecision:
    passed: List[str]
    failed: List[str]
    summary: str = ""
