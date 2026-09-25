"""Client for the isolated local YuE2 worker; no torch dependency here."""

import hashlib
import json
import os
import secrets
import shutil
import time
from pathlib import Path

import requests


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


class YuE2LocalProvider:
    supports_structured_controls = False
    supports_seed_control = True
    file_format = "wav"

    def __init__(
        self,
        base_url="http://127.0.0.1:8013",
        model="m-a-p/YuE2-3B",
        cot="full",
        timeout_sec=1800,
        allow_experimental_instrumental=False,
        poll_interval_sec=2,
    ):
        if cot not in {"full", "melody", "off"}:
            raise ValueError("YUE2_COT must be full, melody or off")
        self.base_url, self.model = base_url.rstrip("/"), model
        self.cot, self.timeout_sec = cot, timeout_sec
        self.allow_experimental_instrumental = allow_experimental_instrumental
        self.poll_interval_sec = poll_interval_sec
        self.session = requests.Session()
        self.session.trust_env = False

    def generate(
        self,
        prompt,
        output_path,
        is_instrumental=True,
        lyrics=None,
        seed=None,
        model=None,
        lyrics_optimizer=False,
        **kwargs
    ):
        if not prompt.strip():
            raise ValueError("YuE2 requires a nonempty music prompt")
        if model and model != self.model:
            raise ValueError("Model override differs from the loaded YuE2 model")
        if any(value is not None for value in kwargs.values()):
            raise ValueError("YuE2 does not implement additional structured controls")
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**63):
            raise ValueError("YuE2 seed must be an integer in [0, 2**63)")
        if is_instrumental and not self.allow_experimental_instrumental:
            raise ValueError(
                "YuE2 instrumental mode is experimental; explicitly enable "
                "YUE2_ALLOW_EXPERIMENTAL_INSTRUMENTAL after validation"
            )
        if is_instrumental and lyrics and lyrics.strip():
            raise ValueError("Instrumental requests cannot contain lyrics")
        if not is_instrumental and not str(lyrics or "").strip():
            raise ValueError(
                "YuE2 vocal generation requires lyrics; enable agent lyric generation"
            )
        output = Path(output_path).resolve()
        if output.suffix.lower() != ".wav":
            raise ValueError("YuE2 provider writes WAV; use a .wav output path")
        ledger_path = output.with_name(output.stem + ".yue2.json")
        request = {
            "model": self.model,
            "style": prompt.strip(),
            "lyrics": lyrics or "",
            "is_instrumental": bool(is_instrumental),
            "cot": "off" if is_instrumental else self.cot,
            "requested_seed": seed,
            "instrumental_policy": (
                "empty_lyrics_style_instruction_experimental"
                if is_instrumental
                else None
            ),
        }
        fingerprint = hashlib.sha256(
            json.dumps(
                {"endpoint": self.base_url, "request": request}, sort_keys=True
            ).encode()
        ).hexdigest()
        if ledger_path.exists():
            ledger = json.loads(ledger_path.read_text())
            if ledger["fingerprint"] != fingerprint:
                raise ValueError("Existing YuE2 output belongs to a different request")
            if ledger.get("state") == "complete" and output.exists():
                if (
                    hashlib.sha256(output.read_bytes()).hexdigest()
                    == ledger["audio_sha256"]
                ):
                    return ledger["result"]
        else:
            ledger = {
                "fingerprint": fingerprint,
                "request": request,
                "seed": seed if seed is not None else secrets.randbelow(2**63),
                "state": "prepared",
            }
            write_json(ledger_path, ledger)
        payload = {**request, "seed": ledger["seed"]}
        # Identity includes the output slot: different candidates may use identical prompts/seeds.
        task_id = hashlib.sha256(
            json.dumps([str(output), payload], sort_keys=True).encode()
        ).hexdigest()
        payload["task_id"] = task_id
        ledger["task_id"] = task_id
        write_json(ledger_path, ledger)
        try:
            response = self.session.post(
                self.base_url + "/generate", json=payload, timeout=30
            )
            response.raise_for_status()
        except requests.Timeout:
            # A timed-out POST may already be queued. Poll the durable task ID.
            pass
        deadline = time.monotonic() + self.timeout_sec
        while time.monotonic() < deadline:
            response = self.session.get(self.base_url + "/tasks/" + task_id, timeout=30)
            if response.status_code == 404:
                raise RuntimeError(
                    "YuE2 submission was not confirmed; resume the same output to retry safely"
                )
            response.raise_for_status()
            task = response.json()
            if task["state"] == "failed":
                raise RuntimeError(
                    "YuE2 generation failed: " + task.get("error", "unknown error")
                )
            if task["state"] == "complete":
                source = Path(task["audio_path"])
                if (
                    hashlib.sha256(source.read_bytes()).hexdigest()
                    != task["audio_sha256"]
                ):
                    raise RuntimeError("YuE2 worker audio checksum mismatch")
                output.parent.mkdir(parents=True, exist_ok=True)
                temp = output.with_suffix(".tmp.wav")
                temp.unlink(missing_ok=True)
                try:
                    os.link(source, temp)
                except OSError:
                    shutil.copy2(source, temp)
                temp.replace(output)
                result = {
                    "output_path": str(output),
                    "audio_url": "",
                    "status": "succeeded",
                    "task_id": task_id,
                    "seed": ledger["seed"],
                    "raw_response": task,
                }
                ledger.update(
                    state="complete", result=result, audio_sha256=task["audio_sha256"]
                )
                write_json(ledger_path, ledger)
                return result
            time.sleep(self.poll_interval_sec)
        raise TimeoutError(
            "YuE2 task continues in worker; resume this output to retrieve it"
        )
