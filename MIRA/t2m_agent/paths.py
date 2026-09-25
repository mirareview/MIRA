"""Paths for source, credentials and separately installed model services."""

import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = Path(os.getenv("T2M_ENV_FILE", str(ROOT / ".env"))).expanduser().resolve()
load_dotenv(ENV_FILE, override=False)
YUE2_RUNTIME = (
    Path(os.getenv("YUE2_RUNTIME", str(ROOT / "runtime/yue2"))).expanduser().resolve()
)
MUSICFLAMINGO_MODEL = os.getenv(
    "MUSICFLAMINGO_LOCAL_DIR", str(ROOT / "models/music_flamingo")
)
