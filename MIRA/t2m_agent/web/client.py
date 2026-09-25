import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import requests

from t2m_agent.config import has_system_proxy


@dataclass
class WebResponse:
    url: str
    status_code: int
    text: str
    headers: Dict[str, str]
    from_cache: bool = False


class WebClient:
    """Small requests wrapper with proxy auto-detection, retry, and file cache."""

    def __init__(
        self,
        proxy_mode: str = "auto",
        timeout_sec: float = 12.0,
        retry: int = 2,
        cache_dir: str = ".cache/web",
        cache_ttl_days: int = 14,
        user_agent: str = "T2M-Agent-Core/0.1",
    ):
        self.proxy_mode = str(proxy_mode or "auto").strip().lower()
        self.timeout_sec = float(timeout_sec)
        self.retry = max(0, int(retry))
        self.cache_dir = Path(cache_dir)
        self.cache_ttl_sec = max(0, int(cache_ttl_days)) * 86400
        self.user_agent = user_agent
        self.last_errors: list[dict[str, Any]] = []
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def session(self, trust_env: bool) -> requests.Session:
        sess = requests.Session()
        sess.trust_env = bool(trust_env)
        sess.headers.update({"User-Agent": self.user_agent})
        return sess

    def should_use_proxy_first(self) -> bool:
        if self.proxy_mode in {"system", "proxy", "true", "1", "yes", "on"}:
            return True
        if self.proxy_mode in {"direct", "false", "0", "no", "off"}:
            return False
        return has_system_proxy()

    def get_json(
        self,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Any:
        response = self.get(url, params=params, headers=headers)
        return json.loads(response.text)

    def get(
        self,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        use_cache: bool = True,
    ) -> WebResponse:
        params = params or {}
        headers = headers or {}
        cache_key = self._cache_key("GET", url, params)
        if use_cache:
            cached = self._read_cache(cache_key)
            if cached is not None:
                return cached

        use_proxy_first = self.should_use_proxy_first()
        attempts = [use_proxy_first]
        if self.proxy_mode == "auto":
            attempts.append(not use_proxy_first)

        last_exc: Exception | None = None
        self.last_errors = []
        for trust_env in attempts:
            sess = self.session(trust_env=trust_env)
            for idx in range(self.retry + 1):
                try:
                    resp = sess.get(
                        url, params=params, headers=headers, timeout=self.timeout_sec
                    )
                    resp.raise_for_status()
                    result = WebResponse(
                        url=resp.url,
                        status_code=resp.status_code,
                        text=resp.text,
                        headers={k: v for k, v in resp.headers.items()},
                    )
                    if use_cache:
                        self._write_cache(cache_key, result)
                    return result
                except Exception as exc:
                    last_exc = exc
                    self.last_errors.append(
                        {
                            "url": url,
                            "params": params,
                            "trust_env": trust_env,
                            "attempt": idx + 1,
                            "error": str(exc),
                        }
                    )
                    if idx < self.retry:
                        time.sleep(min(2.0, 0.25 * (2**idx)))
        raise RuntimeError(f"web request failed: {url}: {last_exc}")

    def _cache_key(self, method: str, url: str, params: Dict[str, Any]) -> str:
        payload = json.dumps(
            {"method": method, "url": url, "params": params},
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def _read_cache(self, key: str) -> WebResponse | None:
        path = self._cache_path(key)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            created_at = float(payload.get("created_at", 0))
            if self.cache_ttl_sec > 0 and time.time() - created_at > self.cache_ttl_sec:
                return None
            body = payload.get("response", {})
            return WebResponse(
                url=str(body.get("url") or ""),
                status_code=int(body.get("status_code") or 0),
                text=str(body.get("text") or ""),
                headers=(
                    body.get("headers") if isinstance(body.get("headers"), dict) else {}
                ),
                from_cache=True,
            )
        except Exception:
            return None

    def _write_cache(self, key: str, response: WebResponse) -> None:
        path = self._cache_path(key)
        payload = {
            "created_at": time.time(),
            "response": {
                "url": response.url,
                "status_code": response.status_code,
                "text": response.text,
                "headers": response.headers,
            },
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
