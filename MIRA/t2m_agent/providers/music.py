import json
import os
import shutil
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional
import requests


class AceStepApiProvider:
    supports_structured_controls = True
    supports_seed_control = True

    def __init__(
        self,
        base_url: str,
        model: str,
        audio_duration_sec: int,
        audio_format: str = "wav",
        api_key: str = "",
        poll_interval_sec: float = 2.0,
        timeout_sec: int = 1800,
        verbose: bool = True,
    ):
        self.base_url = base_url.strip().rstrip("/")
        self.model = model
        self.audio_duration_sec = int(audio_duration_sec)
        self.file_format = audio_format
        self.api_key = api_key.strip()
        self.poll_interval_sec = float(poll_interval_sec)
        self.timeout_sec = int(timeout_sec)
        self.verbose = bool(verbose)
        self.session = requests.Session()
        self.session.trust_env = False

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _post_json(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        response = self.session.post(
            f"{self.base_url}{path}", headers=self._headers(), json=payload
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"ACE-Step HTTP {response.status_code}: {response.text[:800]}"
            )
        body = response.json()
        if body.get("code", 200) != 200:
            raise RuntimeError(f"ACE-Step API error: {body}")
        return body

    def _wait_task_result(self, task_id: str) -> Dict[str, Any]:
        start = time.time()
        while True:
            body = self._post_json("/query_result", {"task_id_list": [task_id]})
            rows = body.get("data") or []
            if not rows:
                if time.time() - start > self.timeout_sec:
                    raise RuntimeError(f"ACE-Step task timeout: {task_id}")
                time.sleep(self.poll_interval_sec)
                continue
            record = rows[0]
            status = int(record.get("status", 0))
            if status == 0:
                if self.verbose and record.get("progress_text"):
                    print(
                        f"    [ACE-Step] waiting: {record.get('progress_text')}",
                        flush=True,
                    )
                if time.time() - start > self.timeout_sec:
                    raise RuntimeError(f"ACE-Step task timeout: {task_id}")
                time.sleep(self.poll_interval_sec)
                continue
            if status == 2:
                raise RuntimeError(
                    f"ACE-Step task failed: {record.get('progress_text', '')}"
                )
            try:
                result_list = json.loads(record.get("result", "[]"))
            except Exception as exc:
                raise RuntimeError(
                    f"ACE-Step result parse failed: {record.get('result')}"
                ) from exc
            if not result_list:
                raise RuntimeError(f"ACE-Step empty result for task_id={task_id}")
            return result_list[0]

    def _download_or_copy_audio(self, source: str, output_path: str) -> str:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        if os.path.exists(source):
            shutil.copy2(source, output_path)
            encoded = requests.utils.quote(source, safe="")
            return f"{self.base_url}/v1/audio?path={encoded}"
        if source.startswith("/v1/audio?"):
            url = f"{self.base_url}{source}"
        elif source.startswith("http://") or source.startswith("https://"):
            url = source
        else:
            encoded = requests.utils.quote(source, safe="")
            url = f"{self.base_url}/v1/audio?path={encoded}"
        response = self.session.get(url)
        if response.status_code != 200:
            raise RuntimeError(
                f"ACE-Step audio download failed {response.status_code}: {response.text[:300]}"
            )
        with open(output_path, "wb") as handle:
            handle.write(response.content)
        return url

    def generate(
        self,
        prompt: str,
        output_path: str,
        is_instrumental: bool = True,
        lyrics_optimizer: bool = False,
        lyrics: Optional[str] = None,
        model: Optional[str] = None,
        bpm: Optional[int] = None,
        key_scale: Optional[str] = None,
        time_signature: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        model_name = model or self.model
        prompt_text = prompt.strip()
        lyrics_text = str(lyrics or "").strip()
        auto_sample_mode = not is_instrumental and (not lyrics_text)
        payload: Dict[str, Any] = {
            "prompt": "" if auto_sample_mode else prompt_text,
            "lyrics": "[inst]" if is_instrumental else lyrics_text,
            "thinking": bool(lyrics_optimizer) or auto_sample_mode,
            "model": model_name,
            "task_type": "text2music",
            "audio_format": self.file_format,
            "audio_duration": self.audio_duration_sec,
            "batch_size": 1,
            "use_random_seed": seed is None,
        }
        if seed is not None:
            payload["seed"] = int(seed)
        if auto_sample_mode:
            payload["sample_mode"] = True
            payload["sample_query"] = prompt_text
        if bpm is not None:
            payload["bpm"] = int(bpm)
        if key_scale:
            payload["key_scale"] = key_scale
        if time_signature:
            payload["time_signature"] = time_signature
        if self.verbose:
            print(f"    [ACE-Step] release_task model={model_name}", flush=True)
        body = self._post_json("/release_task", payload)
        task_id = str((body.get("data") or {}).get("task_id") or "").strip()
        if not task_id:
            raise RuntimeError(f"ACE-Step missing task_id: {body}")
        result = self._wait_task_result(task_id)
        source = str(result.get("file") or "").strip()
        if not source:
            raise RuntimeError(f"ACE-Step result missing file: {result}")
        audio_url = self._download_or_copy_audio(source, output_path)
        return {
            "output_path": output_path,
            "audio_url": audio_url,
            "task_id": task_id,
            "raw_response": result,
            "status": "succeeded",
            "seed": seed,
        }


class MusicProviderPool:
    """Dispatch independent generation requests across resident provider endpoints."""

    def __init__(self, providers: List[Any]):
        if not providers:
            raise ValueError("MusicProviderPool requires at least one provider")
        self.providers = list(providers)
        self.file_format = self.providers[0].file_format
        self.supports_structured_controls = all(
            (
                bool(getattr(provider, "supports_structured_controls", False))
                for provider in self.providers
            )
        )
        self.supports_seed_control = all(
            (
                bool(getattr(provider, "supports_seed_control", False))
                for provider in self.providers
            )
        )
        self.parallel_capacity = len(self.providers)
        self._next_provider = 0
        self._lock = threading.Lock()

    def generate(self, **kwargs: Any) -> Dict[str, Any]:
        with self._lock:
            provider_index = self._next_provider
            self._next_provider = (self._next_provider + 1) % len(self.providers)
        return self.providers[provider_index].generate(**kwargs)

    def generate_many(self, requests: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not requests:
            return []
        results: List[Optional[Dict[str, Any]]] = [None] * len(requests)
        provider_queues: List[List[Any]] = [[] for _ in self.providers]
        for index, request in enumerate(requests):
            provider_queues[index % len(self.providers)].append((index, request))

        def run_provider_queue(provider: Any, queue: List[Any]) -> List[Any]:
            return [(index, provider.generate(**request)) for (index, request) in queue]

        active_queues = [
            (provider, queue)
            for (provider, queue) in zip(self.providers, provider_queues)
            if queue
        ]
        with ThreadPoolExecutor(
            max_workers=len(active_queues), thread_name_prefix="music-provider"
        ) as executor:
            futures = {
                executor.submit(run_provider_queue, provider, queue): queue
                for (provider, queue) in active_queues
            }
            for future in as_completed(futures):
                for index, result in future.result():
                    results[index] = result
        return [result for result in results if result is not None]


class SongGeneration2ApiProvider:
    """Resident SongGeneration2 HTTP API provider."""

    supports_structured_controls = False

    def __init__(
        self,
        base_url: str,
        model: str = "songgeneration_v2_large",
        file_format: str = "flac",
        audio_duration_sec: int = 90,
        timeout_sec: int = 7200,
        verbose: bool = True,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.file_format = file_format
        self.audio_duration_sec = int(audio_duration_sec)
        self.timeout_sec = int(timeout_sec)
        self.verbose = bool(verbose)

    def generate(
        self,
        prompt: str,
        output_path: str,
        is_instrumental: bool = True,
        lyrics_optimizer: bool = False,
        lyrics: Optional[str] = None,
        model: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del lyrics_optimizer, model, kwargs
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        if self.verbose:
            mode = "bgm" if is_instrumental else "mixed"
            print(
                f"    [SongGeneration2 API] request model={self.model} mode={mode}",
                flush=True,
            )
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        payload = {
            "prompt": prompt.strip(),
            "output_path": output_path,
            "is_instrumental": bool(is_instrumental),
            "lyrics": lyrics or "",
            "duration_sec": self.audio_duration_sec,
        }
        resp = requests.post(
            f"{self.base_url}/generate", json=payload, timeout=self.timeout_sec
        )
        if resp.status_code >= 400:
            raise RuntimeError(
                f"SongGeneration2 API failed {resp.status_code}: {resp.text[-2000:]}"
            )
        result = resp.json()
        source = str(result.get("output_path") or output_path)
        if not os.path.isfile(source):
            raise RuntimeError(f"SongGeneration2 API output file not found: {source}")
        if not os.path.samefile(source, output_path):
            shutil.copy2(source, output_path)
        return {
            "output_path": output_path,
            "audio_url": "",
            "raw_response": {
                "provider": "songgeneration2_api",
                "model": self.model,
                "api_url": self.base_url,
                **result,
            },
            "task_id": "",
            "status": "succeeded",
        }
