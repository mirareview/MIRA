import hashlib, json
from pathlib import Path
from t2m_agent.providers.yue2 import write_json


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jsonl(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]


class CachedText:
    def __init__(self, provider, directory, endpoint):
        self.provider = provider
        self.model = provider.model
        self.directory = Path(directory)
        self.endpoint = endpoint
        self.directory.mkdir(parents=True, exist_ok=True)

    def text_complete(self, prompt, temperature=0.2):
        key = hashlib.sha256(
            json.dumps([self.model, self.endpoint, prompt, temperature]).encode()
        ).hexdigest()
        p = self.directory / (key + ".json")
        if p.exists():
            return read(p)["response"]
        value = self.provider.text_complete(prompt, temperature=temperature)
        write_json(
            p,
            {
                "response": value,
                "model": self.model,
                "prompt": prompt,
                "temperature": temperature,
            },
        )
        return value


class CheckpointMusic:
    """Cache completed requests; refuse to silently re-submit ambiguous remote requests.

    YuE's native durable task-ID protocol is used directly, without this wrapper.
    A crash between remote completion and local commit needs manual reconciliation.
    """

    def __init__(self, provider):
        self.provider = provider

    def __getattr__(self, name):
        return getattr(self.provider, name)

    def generate(self, prompt, output_path, **kwargs):
        p = Path(output_path)
        ledger = p.with_suffix(p.suffix + ".checkpoint.json")
        request = {"prompt": prompt, "kwargs": kwargs}
        fingerprint = hashlib.sha256(
            json.dumps(request, sort_keys=True).encode()
        ).hexdigest()
        if ledger.exists():
            m = read(ledger)
            if m["fingerprint"] != fingerprint:
                raise ValueError("Resume request differs")
            if m["state"] != "complete":
                raise RuntimeError(
                    "Unconfirmed generation; reconcile before retry: " + str(ledger)
                )
            if not p.exists() or sha(p) != m["audio_sha256"]:
                raise ValueError("Completed audio changed or missing")
            return m["result"]
        write_json(
            ledger,
            {"state": "submitted", "fingerprint": fingerprint, "request": request},
        )
        result = self.provider.generate(prompt, output_path, **kwargs)
        write_json(
            ledger,
            {
                "state": "complete",
                "fingerprint": fingerprint,
                "result": result,
                "audio_sha256": sha(p),
            },
        )
        return result
