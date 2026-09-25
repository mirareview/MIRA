import argparse
import os
import threading
import time
from pathlib import Path
from typing import Optional

import torch
import torchaudio
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


APP_DIR = Path(os.environ["SONGGENERATION2_PROJECT_DIR"]).expanduser().resolve()
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("TRANSFORMERS_CACHE", str(APP_DIR / "third_party" / "hub"))
os.environ.setdefault("NCCL_HOME", "/usr/local/tccl")
os.environ["PYTHONPATH"] = (
    f"{APP_DIR / 'codeclm' / 'tokenizer'}:"
    f"{APP_DIR}:"
    f"{APP_DIR / 'codeclm' / 'tokenizer' / 'Flow1dVAE'}:"
    f"{os.environ.get('PYTHONPATH', '')}"
)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "0")

import sys

sys.path.insert(0, str(APP_DIR / "codeclm" / "tokenizer" / "Flow1dVAE"))
sys.path.insert(0, str(APP_DIR / "tools" / "gradio"))
sys.path.insert(0, str(APP_DIR))

from levo_inference import LeVoInference  # noqa: E402


MODEL: Optional[LeVoInference] = None
MODEL_LOCK = threading.Lock()
MODEL_CKPT_PATH = ""


class GenerateRequest(BaseModel):
    prompt: str
    output_path: str
    is_instrumental: bool = True
    lyrics: Optional[str] = None
    duration_sec: int = 90
    cfg_coef: float = 1.5
    temperature: float = 0.9
    top_k: int = 50


def _instrumental_lyrics() -> str:
    return "[intro-short] ; [inst-short] ; [outro-short]"


def _normalize_lyrics(text: str) -> str:
    clean = str(text or "").strip()
    if not clean:
        return ""
    if ";" in clean:
        return clean
    paragraphs = []
    current_tag = None
    current_lines = []
    for line in clean.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            if current_tag:
                paragraphs.append(_format_segment(current_tag, current_lines))
            current_tag = line.lower()
            current_lines = []
        else:
            current_lines.append(line)
    if current_tag:
        paragraphs.append(_format_segment(current_tag, current_lines))
    return " ; ".join(part for part in paragraphs if part) or clean


def _format_segment(tag: str, lines: list[str]) -> str:
    instrumental_tags = {
        "[intro]",
        "[intro-short]",
        "[intro-medium]",
        "[intro-long]",
        "[inst]",
        "[inst-short]",
        "[inst-medium]",
        "[inst-long]",
        "[outro]",
        "[outro-short]",
        "[outro-medium]",
        "[outro-long]",
    }
    tag = (
        tag.replace("[intro]", "[intro-short]")
        .replace("[inst]", "[inst-short]")
        .replace("[outro]", "[outro-short]")
    )
    if tag in instrumental_tags:
        return tag
    content = ".".join(
        _strip_punctuation(line) for line in lines if _strip_punctuation(line)
    )
    return f"{tag} {content}" if content else ""


def _strip_punctuation(text: str) -> str:
    import re

    return re.sub(
        r"[^\w\s\[\]\-\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff\uac00-\ud7af\u00c0-\u017f]",
        "",
        text,
    ).strip()


def create_app(ckpt_path: str) -> FastAPI:
    global MODEL_CKPT_PATH
    MODEL_CKPT_PATH = str(Path(ckpt_path).resolve())
    app = FastAPI(title="SongGeneration2 Resident API")

    @app.on_event("startup")
    def load_model() -> None:
        global MODEL
        torch.set_num_threads(1)
        start = time.time()
        print(f"[SongGen2 API] loading model from {MODEL_CKPT_PATH}", flush=True)
        MODEL = LeVoInference(MODEL_CKPT_PATH)
        MODEL.eval()
        print(f"[SongGen2 API] model loaded in {time.time() - start:.1f}s", flush=True)

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "model_loaded": MODEL is not None,
            "ckpt_path": MODEL_CKPT_PATH,
        }

    @app.post("/generate")
    def generate(req: GenerateRequest) -> dict:
        if MODEL is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        prompt = req.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="prompt must not be empty")
        output_path = Path(req.output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        gen_type = "bgm" if req.is_instrumental else "mixed"
        lyric = (
            _instrumental_lyrics()
            if req.is_instrumental
            else _normalize_lyrics(req.lyrics or "")
        )
        if not req.is_instrumental and not lyric:
            raise HTTPException(
                status_code=400,
                detail="lyrics are required for non-instrumental generation",
            )
        params = {
            "duration": max(5, int(req.duration_sec)),
            "extend_stride": 5,
            "cfg_coef": float(req.cfg_coef),
            "temperature": float(req.temperature),
            "top_k": int(req.top_k),
        }
        start = time.time()
        with MODEL_LOCK:
            try:
                wav = MODEL(
                    lyric=lyric,
                    description=prompt,
                    prompt_audio_path=None,
                    genre=None,
                    auto_prompt_path=None,
                    gen_type=gen_type,
                    params=params,
                )
            except Exception as exc:
                raise HTTPException(
                    status_code=500, detail=f"SongGeneration2 inference failed: {exc}"
                ) from exc
        if wav.dim() == 2 and wav.shape[0] != 2 and wav.shape[1] == 2:
            wav = wav.permute(1, 0)
        torchaudio.save(str(output_path), wav.cpu().float(), int(MODEL.cfg.sample_rate))
        return {
            "status": "succeeded",
            "output_path": str(output_path),
            "duration_sec": int(req.duration_sec),
            "gen_type": gen_type,
            "elapsed_sec": time.time() - start,
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-path", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8011)
    args = parser.parse_args()
    app = create_app(args.ckpt_path)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
