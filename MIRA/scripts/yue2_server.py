"""Loopback-only, single-GPU YuE2 worker. Run in its own pinned Python environment."""

import argparse
import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


class Worker:
    def __init__(self, directory, model_path, vae_path, device="cuda"):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.model_path, self.vae_path, self.device = model_path, vae_path, device
        self.pipe = None
        self.lock = threading.Lock()
        self.active = set()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.model_identity = json.loads(
            (Path(model_path) / "download_provenance.json").read_text()
        )
        self.vae_identity = json.loads(
            (Path(vae_path) / "download_provenance.json").read_text()
        )

    def read(self, task_id):
        if not re.fullmatch(r"[0-9a-f]{64}", task_id):
            raise ValueError("Invalid task ID")
        path = self.directory / task_id / "task.json"
        return json.loads(path.read_text()) if path.exists() else None

    def submit(self, request):
        task_id = request["task_id"]
        if request.get("model") != "m-a-p/YuE2-3B":
            raise ValueError("This worker serves m-a-p/YuE2-3B")
        if not isinstance(request.get("style"), str) or not request["style"].strip():
            raise ValueError("A nonempty style is required")
        if not isinstance(request.get("lyrics"), str):
            raise ValueError("Lyrics must be a string")
        if request.get("cot") not in {"full", "melody", "off"}:
            raise ValueError("Invalid cot mode")
        if type(request.get("seed")) is not int or not 0 <= request["seed"] < 2**63:
            raise ValueError("Invalid seed")
        with self.lock:
            old = self.read(task_id)
            if old and old["request"] != request:
                raise ValueError("Task ID collision with different request")
            if old and (old["state"] == "complete" or task_id in self.active):
                return old
            # Persisted queued/running tasks can resume after worker restart with the same seed.
            path = self.directory / task_id
            path.mkdir(exist_ok=True)
            task = {
                "task_id": task_id,
                "request": request,
                "state": "queued",
                "queued_at": time.time(),
            }
            write_json(path / "task.json", task)
            self.active.add(task_id)
            self.pool.submit(self.generate, task)
            return task

    def generate(self, task):
        path = self.directory / task["task_id"]
        try:
            task.update(state="running", started_at=time.time())
            write_json(path / "task.json", task)
            if self.pipe is None:
                from yue2 import YuE2Pipeline

                self.pipe = YuE2Pipeline.from_pretrained(
                    self.model_path,
                    vae=self.vae_path,
                    device=self.device,
                    local_files_only=True,
                )
            req = task["request"]
            style = req["style"]
            if req.get("is_instrumental"):
                style = (
                    "Instrumental music, no vocals, no singing, no spoken words. "
                    + style
                )
            song = self.pipe(
                style=style, lyrics=req["lyrics"], cot=req["cot"], seed=req["seed"]
            )
            song.save_artifacts(path / "artifacts")
            audio = path / "audio.wav"
            song.save(path / "audio.tmp.wav")
            (path / "audio.tmp.wav").replace(audio)
            import soundfile as sf

            info = sf.info(str(audio))
            if info.frames == 0 or info.samplerate != 48000 or info.channels != 2:
                raise RuntimeError("Unexpected YuE2 audio format")
            task.update(
                state="complete",
                audio_path=str(audio),
                audio_sha256=hashlib.sha256(audio.read_bytes()).hexdigest(),
                duration_sec=info.duration,
                sample_rate=info.samplerate,
                channels=info.channels,
                artifacts_path=str(path / "artifacts"),
                model_revision=self.model_identity["revision"],
                vae_revision=self.vae_identity["revision"],
                inference_package="yue2-infer==0.1.5",
                finished_at=time.time(),
            )
        except Exception as exc:
            task.update(
                state="failed",
                error=f"{type(exc).__name__}: {exc}",
                finished_at=time.time(),
            )
            import traceback

            traceback.print_exc()
        finally:
            write_json(path / "task.json", task)
            with self.lock:
                self.active.discard(task["task_id"])


def serve(worker, port):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, value):
            data = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self.reply(
                    200,
                    {
                        "status": "ok",
                        "loaded": worker.pipe is not None,
                        "model_revision": worker.model_identity["revision"],
                        "vae_revision": worker.vae_identity["revision"],
                    },
                )
                return
            if not self.path.startswith("/tasks/"):
                self.reply(404, {"error": "Not found"})
                return
            try:
                task = worker.read(self.path.removeprefix("/tasks/"))
                self.reply(200 if task else 404, task or {"error": "Unknown task"})
            except ValueError as exc:
                self.reply(400, {"error": str(exc)})

        def do_POST(self):
            if self.path != "/generate":
                self.reply(404, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1_000_000:
                    raise ValueError("Invalid request size")
                task = worker.submit(json.loads(self.rfile.read(length)))
                self.reply(202, task)
            except (ValueError, KeyError, TypeError) as exc:
                self.reply(400, {"error": str(exc)})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"YuE2 worker listening on 127.0.0.1:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--vae-path", required=True)
    parser.add_argument("--jobs-dir", required=True)
    parser.add_argument("--port", type=int, default=8013)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    serve(Worker(args.jobs_dir, args.model_path, args.vae_path, args.device), args.port)
