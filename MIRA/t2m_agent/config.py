import os
from dataclasses import dataclass
from pathlib import Path


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or str(raw).strip() == "":
        return default
    return int(str(raw).strip())


def env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or str(raw).strip() == "":
        return default
    return float(str(raw).strip())


@dataclass(frozen=True)
class TextConfig:
    api_key: str
    base_url: str
    model: str


@dataclass(frozen=True)
class MusicConfig:
    provider: str
    model: str
    duration_sec: int
    acestep_base_url: str
    acestep_base_urls: str
    acestep_api_key: str
    output_format: str
    songgeneration2_timeout_sec: int
    songgeneration2_api_url: str
    yue2_api_url: str = "http://127.0.0.1:8013"
    yue2_cot: str = "full"
    yue2_timeout_sec: int = 1800
    yue2_allow_experimental_instrumental: bool = False


@dataclass(frozen=True)
class CaptionConfig:
    model: str
    device_map: str
    torch_dtype: str
    max_new_tokens: int


@dataclass(frozen=True)
class ToolConfig:
    enabled: bool
    max_tool_rounds: int
    max_tool_uses_total: int
    web_proxy_mode: str
    web_timeout_sec: float
    web_retry: int
    web_cache_dir: str
    web_cache_ttl_days: int


@dataclass(frozen=True)
class RunConfig:
    max_rounds: int
    duration_sec: int
    instrumental_default: bool
    output_root: str
    verbose: bool
    optimizer_judge: str
    mf_pass_threshold: float
    mf_gate_margin: float
    auto_generate_lyrics: bool
    agent_loop_mode: str
    mf_targeted_qa_max: int
    adaptive_explore_branches: int
    adaptive_beam_width: int
    adaptive_children_per_parent: int
    adaptive_repair_delta: float
    item_memory: bool
    tree_memory_deadband: float
    tree_memory_max_signals: int


@dataclass(frozen=True)
class AppConfig:
    text: TextConfig
    music: MusicConfig
    caption: CaptionConfig
    tools: ToolConfig
    run: RunConfig


def load_text_config() -> TextConfig:
    return TextConfig(
        api_key=os.getenv("MOONSHOT_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("TEXT_API_KEY")
        or "",
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.moonshot.ai/v1"),
        model=os.getenv("OPENAI_MODEL", "kimi-k2.6"),
    )


def load_music_config(duration_sec: int | None = None) -> MusicConfig:
    provider = (
        os.getenv("MUSIC_PROVIDER", os.getenv("MUSIC_BACKEND", "acestep"))
        .strip()
        .lower()
    )
    model = os.getenv("ACESTEP_MODEL", "acestep-v15-turbo")
    if provider == "yue2":
        model = os.getenv("YUE2_MODEL", "m-a-p/YuE2-3B")
    if provider in {"songgeneration2", "songgeneration2_api"}:
        model = os.getenv("SONGGENERATION2_MODEL", "songgeneration_v2_large")
    output_format = os.getenv(
        "OUTPUT_FORMAT",
        "flac" if provider in {"songgeneration2", "songgeneration2_api"} else "wav",
    )
    return MusicConfig(
        provider=provider,
        model=model,
        yue2_api_url=os.getenv("YUE2_API_URL", "http://127.0.0.1:8013"),
        yue2_cot=os.getenv("YUE2_COT", "full"),
        yue2_timeout_sec=env_int("YUE2_TIMEOUT_SEC", 1800),
        yue2_allow_experimental_instrumental=env_bool(
            "YUE2_ALLOW_EXPERIMENTAL_INSTRUMENTAL", False
        ),
        duration_sec=int(
            duration_sec
            if duration_sec is not None
            else env_int("MUSIC_DURATION_SEC", 90)
        ),
        acestep_base_url=os.getenv("ACESTEP_BASE_URL", "http://127.0.0.1:8001"),
        acestep_base_urls=os.getenv("ACESTEP_BASE_URLS", ""),
        acestep_api_key=os.getenv("ACESTEP_API_KEY", ""),
        output_format=output_format,
        songgeneration2_timeout_sec=env_int("SONGGENERATION2_TIMEOUT_SEC", 7200),
        songgeneration2_api_url=os.getenv(
            "SONGGENERATION2_API_URL", "http://127.0.0.1:8011"
        ),
    )


def load_caption_config() -> CaptionConfig:
    default_flamingo = "models/music_flamingo"
    return CaptionConfig(
        model=os.getenv("MUSICFLAMINGO_LOCAL_DIR")
        or os.getenv("MUSICFLAMINGO_MODEL")
        or default_flamingo,
        device_map=os.getenv("MUSICFLAMINGO_DEVICE_MAP", "auto"),
        torch_dtype=os.getenv("MUSICFLAMINGO_TORCH_DTYPE", "auto"),
        max_new_tokens=env_int("MUSICFLAMINGO_MAX_NEW_TOKENS", 512),
    )


def load_tool_config() -> ToolConfig:
    proxy_mode = (
        os.getenv("WEB_PROXY_MODE")
        or os.getenv("PROMPT_TOOLS_USE_SYSTEM_PROXY")
        or "auto"
    )
    return ToolConfig(
        enabled=env_bool("ENABLE_PROMPT_TOOLS", True),
        max_tool_rounds=max(1, env_int("PROMPT_TOOL_MAX_ROUNDS", 2)),
        max_tool_uses_total=max(1, env_int("PROMPT_TOOL_MAX_REQUESTS", 2)),
        web_proxy_mode=proxy_mode.strip().lower(),
        web_timeout_sec=env_float("WEB_TIMEOUT_SEC", 12.0),
        web_retry=max(0, env_int("WEB_RETRY", 2)),
        web_cache_dir=os.getenv("WEB_CACHE_DIR", str(Path(".cache") / "web")),
        web_cache_ttl_days=max(0, env_int("WEB_CACHE_TTL_DAYS", 14)),
    )


def load_run_config(
    *,
    output_root: str = "runs",
    max_rounds: int | None = None,
    duration_sec: int | None = None,
    instrumental_default: bool | None = None,
    optimizer_judge: str | None = None,
    mf_pass_threshold: float | None = None,
    mf_gate_margin: float | None = None,
    auto_generate_lyrics: bool | None = None
) -> RunConfig:
    judge = (
        (optimizer_judge or os.getenv("OPTIMIZER_JUDGE", "musicflamingo_soft"))
        .strip()
        .lower()
    )
    return RunConfig(
        max_rounds=int(
            max_rounds if max_rounds is not None else env_int("MAX_ROUNDS", 9)
        ),
        duration_sec=int(
            duration_sec
            if duration_sec is not None
            else env_int("MUSIC_DURATION_SEC", 90)
        ),
        instrumental_default=(
            bool(instrumental_default)
            if instrumental_default is not None
            else env_bool("INSTRUMENTAL_DEFAULT", True)
        ),
        output_root=output_root,
        verbose=env_bool("VERBOSE_STAGE_LOGS", True),
        optimizer_judge=judge,
        mf_pass_threshold=float(
            mf_pass_threshold
            if mf_pass_threshold is not None
            else env_float("MF_PASS_THRESHOLD", 0.6)
        ),
        mf_gate_margin=float(
            mf_gate_margin
            if mf_gate_margin is not None
            else env_float("MF_GATE_MARGIN", 0.0)
        ),
        auto_generate_lyrics=(
            bool(auto_generate_lyrics)
            if auto_generate_lyrics is not None
            else env_bool("AUTO_GENERATE_LYRICS", True)
        ),
        agent_loop_mode=os.getenv("AGENT_LOOP_MODE", "adaptive_beam_fixedseed")
        .strip()
        .lower(),
        mf_targeted_qa_max=max(0, env_int("MF_TARGETED_QA_MAX", 2)),
        adaptive_explore_branches=max(1, env_int("ADAPTIVE_EXPLORE_BRANCHES", 3)),
        adaptive_beam_width=max(1, env_int("ADAPTIVE_BEAM_WIDTH", 2)),
        adaptive_children_per_parent=max(1, env_int("ADAPTIVE_CHILDREN_PER_PARENT", 2)),
        adaptive_repair_delta=max(0.0, env_float("ADAPTIVE_REPAIR_DELTA", 0.01)),
        item_memory=env_bool("ENABLE_ITEM_MEMORY", True),
        tree_memory_deadband=max(0.0, env_float("TREE_MEMORY_DEADBAND", 0.03)),
        tree_memory_max_signals=max(1, env_int("TREE_MEMORY_MAX_SIGNALS", 4)),
    )


def load_app_config(
    *,
    output_root: str = "runs",
    max_rounds: int | None = None,
    duration_sec: int | None = None,
    instrumental_default: bool | None = None,
    optimizer_judge: str | None = None,
    mf_pass_threshold: float | None = None,
    mf_gate_margin: float | None = None,
    auto_generate_lyrics: bool | None = None
) -> AppConfig:
    run = load_run_config(
        output_root=output_root,
        max_rounds=max_rounds,
        duration_sec=duration_sec,
        instrumental_default=instrumental_default,
        optimizer_judge=optimizer_judge,
        mf_pass_threshold=mf_pass_threshold,
        mf_gate_margin=mf_gate_margin,
        auto_generate_lyrics=auto_generate_lyrics,
    )
    return AppConfig(
        text=load_text_config(),
        music=load_music_config(duration_sec=run.duration_sec),
        caption=load_caption_config(),
        tools=load_tool_config(),
        run=run,
    )


def has_system_proxy() -> bool:
    keys = (
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
        "ALL_PROXY",
        "all_proxy",
    )
    return any((bool(os.getenv(key)) for key in keys))
