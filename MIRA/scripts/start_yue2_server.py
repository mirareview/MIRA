"""Start the isolated YuE2 worker detached from the terminal, or check the existing one."""

import argparse
import fcntl
import json
import subprocess
import time
import urllib.request
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t2m_agent.paths import YUE2_RUNTIME


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=YUE2_RUNTIME)
    parser.add_argument("--port", type=int, default=8013)
    args = parser.parse_args()
    runtime = args.runtime.resolve()
    runtime.mkdir(parents=True, exist_ok=True)
    with (runtime / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        url = f"http://127.0.0.1:{args.port}/health"
        try:
            with opener.open(url, timeout=2) as response:
                print(json.loads(response.read()))
                return
        except OSError:
            pass
        for model in ("YuE2-3B", "YuE2-Vae"):
            if not (runtime / "models" / model / "download_provenance.json").exists():
                raise RuntimeError(f"Download and verify {model} first")
        cmd = [
            str(runtime / ".venv/bin/python"),
            "-u",
            str(Path(__file__).with_name("yue2_server.py").resolve()),
            "--model-path",
            str(runtime / "models/YuE2-3B"),
            "--vae-path",
            str(runtime / "models/YuE2-Vae"),
            "--jobs-dir",
            str(runtime / "jobs"),
            "--port",
            str(args.port),
        ]
        with (runtime / "server.log").open("a") as log:
            process = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
                close_fds=True,
            )
        (runtime / "server_pid.txt").write_text(str(process.pid))
        for _ in range(30):
            if process.poll() is not None:
                raise RuntimeError("YuE2 worker exited; inspect server.log")
            try:
                with opener.open(url, timeout=1) as response:
                    print(json.loads(response.read()))
                    return
            except OSError:
                time.sleep(1)
        raise TimeoutError(
            "Worker startup not confirmed; inspect server.log before restarting"
        )


if __name__ == "__main__":
    main()
