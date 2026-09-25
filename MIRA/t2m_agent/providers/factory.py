"""Construction of the text planner and the three refinement backends."""

from typing import Any
from t2m_agent.config import MusicConfig, TextConfig


def build_text_provider(cfg: TextConfig, verbose: bool = True) -> Any:
    from t2m_agent.providers.text import OpenAICompatibleTextProvider

    return OpenAICompatibleTextProvider(
        cfg.api_key, cfg.base_url, cfg.model, verbose=verbose
    )


def build_music_provider(cfg: MusicConfig, verbose: bool = True) -> Any:
    if cfg.provider == "yue2":
        from t2m_agent.providers.yue2 import YuE2LocalProvider

        return YuE2LocalProvider(
            base_url=cfg.yue2_api_url,
            model=cfg.model,
            cot=cfg.yue2_cot,
            timeout_sec=cfg.yue2_timeout_sec,
            allow_experimental_instrumental=cfg.yue2_allow_experimental_instrumental,
        )
    if cfg.provider == "acestep":
        from t2m_agent.providers.music import AceStepApiProvider, MusicProviderPool

        urls = [u.strip() for u in cfg.acestep_base_urls.split(",") if u.strip()] or [
            cfg.acestep_base_url
        ]
        providers = [
            AceStepApiProvider(
                base_url=u,
                model=cfg.model,
                audio_duration_sec=cfg.duration_sec,
                audio_format=cfg.output_format,
                api_key=cfg.acestep_api_key,
                verbose=verbose,
            )
            for u in urls
        ]
        return MusicProviderPool(providers) if len(providers) > 1 else providers[0]
    if cfg.provider == "songgeneration2_api":
        from t2m_agent.providers.music import SongGeneration2ApiProvider

        return SongGeneration2ApiProvider(
            base_url=cfg.songgeneration2_api_url,
            model=cfg.model,
            file_format=cfg.output_format,
            audio_duration_sec=cfg.duration_sec,
            timeout_sec=cfg.songgeneration2_timeout_sec,
            verbose=verbose,
        )
    raise ValueError(f"Unsupported music backend: {cfg.provider}")
