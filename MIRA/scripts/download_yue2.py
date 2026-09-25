"""Download pinned official YuE2 releases with resumable ranges and SHA-256 checks."""

import argparse
import concurrent.futures
import hashlib
import json
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t2m_agent.paths import YUE2_RUNTIME

import requests

RELEASES = {
    "m-a-p/YuE2-3B": "29b3558dd46954a0cd9021dc76d5c91864a0f1c7",
    "m-a-p/YuE2-Vae": "9a94e1d0ea9f8087e98f77fa88df4a4068104d2a",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def large_file(url, destination, size, expected):
    if (
        destination.exists()
        and destination.stat().st_size == size
        and digest(destination) == expected
    ):
        return
    parts = destination.with_suffix(".ranges")
    parts.mkdir(exist_ok=True)
    chunk_size = 1024 * 1024
    count = (size + chunk_size - 1) // chunk_size

    def part(index):
        start = index * chunk_size
        end = min(start + chunk_size, size) - 1
        path = parts / str(index)
        if path.exists() and path.stat().st_size == end - start + 1:
            return
        for attempt in range(5):
            try:
                with requests.get(
                    url,
                    headers={"Range": f"bytes={start}-{end}"},
                    timeout=(30, 90),
                    stream=True,
                ) as response:
                    response.raise_for_status()
                    if (
                        response.headers.get("Content-Range")
                        != f"bytes {start}-{end}/{size}"
                    ):
                        raise ValueError(
                            "Server did not honor the requested byte range"
                        )
                    temp = path.with_suffix(".tmp")
                    with temp.open("wb") as out:
                        for block in response.iter_content(256 * 1024):
                            out.write(block)
                if temp.stat().st_size != end - start + 1:
                    raise ValueError("Incomplete range")
                temp.replace(path)
                return
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(attempt + 2)

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        futures = [pool.submit(part, index) for index in range(count)]
        for n, future in enumerate(concurrent.futures.as_completed(futures), 1):
            future.result()
            if n % 128 == 0 or n == count:
                print(f"{destination.parent.name}: {n}/{count} ranges", flush=True)
    temporary = destination.with_suffix(".assembling")
    with temporary.open("wb") as out:
        for index in range(count):
            out.write((parts / str(index)).read_bytes())
    if digest(temporary) != expected:
        raise ValueError("Downloaded weights failed SHA-256 verification")
    temporary.replace(destination)
    for path in parts.iterdir():
        path.unlink()
    parts.rmdir()


def download(runtime):
    records = {}
    for repo, revision in RELEASES.items():
        response = requests.get(
            f"https://huggingface.co/api/models/{repo}/revision/{revision}",
            params={"blobs": "true"},
            timeout=30,
        )
        response.raise_for_status()
        metadata = response.json()
        if metadata["sha"] != revision:
            raise ValueError("Resolved revision differs from the pinned release")
        target = runtime / "models" / repo.split("/")[-1]
        target.mkdir(parents=True, exist_ok=True)
        record = {"revision": revision, "files": {}}
        for item in metadata["siblings"]:
            name = item["rfilename"]
            if name.startswith((".", "assets/")) or name.endswith(".whl"):
                continue
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
            expected = item.get("lfs", {}).get("sha256")
            if expected and item["size"] > 16 * 1024 * 1024:
                large_file(url, path, item["size"], expected)
            else:
                response = requests.get(url, timeout=60)
                response.raise_for_status()
                path.write_bytes(response.content)
            sha = digest(path)
            if expected and sha != expected:
                raise ValueError(f"Checksum mismatch: {repo}/{name}")
            record["files"][name] = {"sha256": sha, "bytes": path.stat().st_size}
        (target / "download_provenance.json").write_text(json.dumps(record, indent=2))
        records[repo] = record
    (runtime / "models/manifest.json").write_text(json.dumps(records, indent=2))
    print("Both pinned models downloaded and verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=YUE2_RUNTIME)
    download(parser.parse_args().runtime.resolve())
