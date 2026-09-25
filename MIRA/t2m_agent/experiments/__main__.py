"""CLI for the consolidated local-backend benchmark protocol."""

import argparse, fcntl, json, os, subprocess, sys, time
from pathlib import Path
from . import benchmark
from .io import read, write_json
from .profiles import PROFILES, BACKENDS


def supervise(d, after=()):
    benchmark.verify(d)
    with (d / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            if (d / "STOP").exists():
                return
            waiting = [
                str(p)
                for p in after
                if not p.exists() or read(p).get("stage") != "complete"
            ]
            if not waiting:
                break
            write_json(
                d / "supervisor_state.json",
                {
                    "stage": "waiting",
                    "dependencies": waiting,
                    "pid": os.getpid(),
                    "heartbeat": time.time(),
                },
            )
            time.sleep(10)
        for action, marker in [
            ("run", "generation_complete.json"),
            ("evaluate", "evaluation_complete.json"),
        ]:
            if (d / marker).exists():
                continue
            for attempt in range(1, 6):
                if (d / "STOP").exists():
                    return
                with (d / "execution.log").open("a") as log:
                    child = subprocess.Popen(
                        [
                            sys.executable,
                            "-u",
                            "-m",
                            "t2m_agent.experiments",
                            action,
                            "--directory",
                            str(d),
                        ],
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=log,
                        start_new_session=True,
                    )
                while child.poll() is None:
                    write_json(
                        d / "supervisor_state.json",
                        {
                            "stage": action,
                            "attempt": attempt,
                            "pid": os.getpid(),
                            "worker_pid": child.pid,
                            "heartbeat": time.time(),
                        },
                    )
                    if (d / "STOP").exists():
                        child.terminate()
                        try:
                            child.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait()
                        write_json(d / "supervisor_state.json", {"stage": "stopped"})
                        return
                    time.sleep(5)
                if child.returncode == 0:
                    break
                if attempt == 5:
                    write_json(
                        d / "supervisor_state.json",
                        {
                            "stage": "needs_attention",
                            "action": action,
                            "returncode": child.returncode,
                        },
                    )
                    return
                time.sleep(30)
        write_json(
            d / "supervisor_state.json", {"stage": "complete", "time": time.time()}
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ["prepare", "run", "evaluate", "verify", "supervise", "status"]:
        p = sub.add_parser(action)
        p.add_argument("--directory", required=True, type=Path)
        if action == "prepare":
            p.add_argument("--benchmark", type=Path, required=True)
            p.add_argument(
                "--generation",
                required=True,
                type=Path,
                help="GT-free prompts and frozen lyrics JSONL",
            )
            p.add_argument("--profile", default="mira", choices=PROFILES)
            p.add_argument(
                "--budget",
                type=int,
                choices=[3, 9],
                help="MIRA candidate budget; default 9",
            )
            p.add_argument("--backend", required=True, choices=BACKENDS)
            p.add_argument("--subset", type=Path, help="JSON with items: [ID, ...]")
            p.add_argument(
                "--frozen-tools",
                type=Path,
                help="Directory with per-ID prompt_tool_trace and requirements_structured JSON",
            )
        if action == "supervise":
            p.add_argument(
                "--after",
                type=Path,
                action="append",
                default=[],
                help="Wait for status JSON stage=complete; repeatable",
            )
    a = parser.parse_args()
    d = a.directory.resolve()
    if a.action == "prepare":
        benchmark.prepare(
            d,
            a.benchmark,
            a.generation,
            a.profile,
            a.backend,
            a.subset,
            a.frozen_tools,
            a.budget,
        )
    elif a.action == "status":
        for name in ["status.json", "supervisor_state.json"]:
            if (d / name).exists():
                print(name, json.dumps(read(d / name), ensure_ascii=False))
    elif a.action == "supervise":
        supervise(d, a.after)
    elif a.action == "verify":
        benchmark.verify(d, evaluation=True)
        print("Frozen sources and inputs verified")
    else:
        with (d / "worker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            getattr(benchmark, a.action)(d)


if __name__ == "__main__":
    main()
