import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict


class RunWriter:
    def __init__(self, output_root: str, resume_run_dir: str | None = None):
        if resume_run_dir:
            self.run_dir = Path(resume_run_dir).absolute()
            if not self.run_dir.is_dir():
                raise FileNotFoundError(
                    f"resume run directory does not exist: {self.run_dir}"
                )
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.run_dir = Path(output_root).absolute() / timestamp
        self.items_dir = self.run_dir / "items"
        self.items_dir.mkdir(parents=True, exist_ok=True)

    def item_dir(self, item_id: str) -> Path:
        path = self.items_dir / sanitize_id(item_id, "item")
        path.mkdir(parents=True, exist_ok=True)
        return path

    def round_dir(self, item_id: str, round_idx: int) -> Path:
        path = self.item_dir(item_id) / f"round_{round_idx}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def write_json(
        self, relative_path: str | Path, payload: Dict[str, Any] | list[Any]
    ) -> None:
        path = self.run_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def write_text(self, relative_path: str | Path, text: str) -> None:
        path = self.run_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(text or ""), encoding="utf-8")


def sanitize_id(raw: str, fallback: str) -> str:
    text = str(raw or "").strip() or fallback
    text = re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_")
    return text or fallback
