from typing import Any
from t2m_agent.tools.audio_reference import ReferenceAudioEvidence
from t2m_agent.tools.gate import EvidenceGate
from t2m_agent.tools.loop import AnthropicToolLoop
from t2m_agent.tools.music_reference import MusicReferenceLookup
from t2m_agent.tools.registry import ToolRegistry
from t2m_agent.tools.scene_to_music import SceneToMusicLookup
from t2m_agent.web.client import WebClient
from t2m_agent.web.search import WebSearch


def build_tool_loop(
    cfg: Any, text_provider: Any, caption_provider: Any
) -> AnthropicToolLoop | None:
    if not cfg.tools.enabled:
        return None
    client = WebClient(
        proxy_mode=cfg.tools.web_proxy_mode,
        timeout_sec=cfg.tools.web_timeout_sec,
        retry=cfg.tools.web_retry,
        cache_dir=cfg.tools.web_cache_dir,
        cache_ttl_days=cfg.tools.web_cache_ttl_days,
    )
    search = WebSearch(client=client, max_results=4)
    registry = ToolRegistry(
        music_reference=MusicReferenceLookup(
            search=search, text_provider=text_provider
        ),
        scene_to_music=SceneToMusicLookup(search=search, text_provider=text_provider),
        audio_reference=ReferenceAudioEvidence(
            search=search, caption_provider=caption_provider
        ),
    )
    return AnthropicToolLoop(
        text_provider=text_provider,
        registry=registry,
        max_tool_rounds=cfg.tools.max_tool_rounds,
        max_tool_uses_total=cfg.tools.max_tool_uses_total,
        gate=EvidenceGate(),
    )
