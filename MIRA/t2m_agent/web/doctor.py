import json
from typing import Any, Dict, List

from t2m_agent.config import load_tool_config
from t2m_agent.web.client import WebClient


ENDPOINTS = [
    ("wikipedia", "https://www.wikipedia.org/", {}),
    (
        "musicbrainz",
        "https://musicbrainz.org/ws/2/artist",
        {"query": 'artist:"Radiohead"', "fmt": "json", "limit": 1},
    ),
    (
        "bing_rss",
        "https://www.bing.com/search",
        {"q": "lofi music traits", "format": "rss", "setlang": "en-us", "mkt": "en-US"},
    ),
    (
        "duckduckgo_lite",
        "https://lite.duckduckgo.com/lite/",
        {"q": "lofi music traits"},
    ),
    (
        "itunes",
        "https://itunes.apple.com/search",
        {"term": "Radiohead Creep", "media": "music", "entity": "song", "limit": 1},
    ),
]


def run_network_doctor() -> Dict[str, Any]:
    cfg = load_tool_config()
    results: List[Dict[str, Any]] = []
    direct_ok = False
    proxy_ok = False

    for name, url, params in ENDPOINTS:
        for mode in ("direct", "system"):
            client = WebClient(
                proxy_mode=mode,
                timeout_sec=min(cfg.web_timeout_sec, 8.0),
                retry=0,
                cache_dir=cfg.web_cache_dir,
                cache_ttl_days=0,
            )
            try:
                response = client.get(url, params=params, use_cache=False)
                ok = response.status_code < 400
                direct_ok = direct_ok or (mode == "direct" and ok)
                proxy_ok = proxy_ok or (mode == "system" and ok)
                results.append(
                    {
                        "name": name,
                        "mode": mode,
                        "ok": ok,
                        "status": response.status_code,
                    }
                )
            except Exception as exc:
                results.append(
                    {"name": name, "mode": mode, "ok": False, "error": str(exc)[:300]}
                )

    if proxy_ok and not direct_ok:
        recommended = "system"
    elif direct_ok:
        recommended = "direct"
    else:
        recommended = "auto"
    return {
        "direct_ok": direct_ok,
        "system_proxy_ok": proxy_ok,
        "recommended_proxy_mode": recommended,
        "endpoints": results,
    }


def main() -> None:
    print(json.dumps(run_network_doctor(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
