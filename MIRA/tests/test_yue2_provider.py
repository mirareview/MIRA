import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

from t2m_agent.config import load_music_config
from t2m_agent.providers.factory import build_music_provider
from t2m_agent.providers.yue2 import YuE2LocalProvider


class YuE2Tests(unittest.TestCase):
    def test_factory_and_input_boundaries(self):
        with patch.dict("os.environ", {"MUSIC_PROVIDER": "yue2", "YUE2_COT": "melody"}):
            provider = build_music_provider(load_music_config())
        self.assertEqual(provider.model, "m-a-p/YuE2-3B")
        self.assertTrue(provider.supports_seed_control)
        with self.assertRaisesRegex(ValueError, "experimental"):
            provider.generate("jazz", "out.wav")
        with self.assertRaisesRegex(ValueError, "requires lyrics"):
            provider.generate("jazz", "out.wav", is_instrumental=False)
        with self.assertRaisesRegex(ValueError, "structured controls"):
            provider.generate("jazz", "out.wav", bpm=100)

    def test_timeout_recovery_reuses_seed_and_candidate_identity(self):
        provider = YuE2LocalProvider(poll_interval_sec=0)
        provider.session = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "worker.wav"
            audio.write_bytes(b"worker-generated-audio")
            out = Path(tmp) / "round.wav"
            provider.session.post.side_effect = requests.Timeout()
            missing = Mock(status_code=404)
            provider.session.get.return_value = missing
            with self.assertRaisesRegex(RuntimeError, "not confirmed"):
                provider.generate(
                    "jazz", str(out), is_instrumental=False, lyrics="[Verse]\nHello"
                )
            first = provider.session.post.call_args.kwargs["json"]
            task = {
                "state": "complete",
                "audio_path": str(audio),
                "audio_sha256": hashlib.sha256(audio.read_bytes()).hexdigest(),
            }
            provider.session.get.return_value = Mock(status_code=200, json=lambda: task)
            result = provider.generate(
                "jazz", str(out), is_instrumental=False, lyrics="[Verse]\nHello"
            )
            self.assertEqual(provider.session.post.call_args.kwargs["json"], first)
            self.assertEqual(out.read_bytes(), audio.read_bytes())
            self.assertEqual(result["seed"], first["seed"])
            calls = provider.session.post.call_count
            self.assertEqual(
                provider.generate(
                    "jazz", str(out), is_instrumental=False, lyrics="[Verse]\nHello"
                ),
                result,
            )
            self.assertEqual(provider.session.post.call_count, calls)
            with self.assertRaisesRegex(ValueError, "different request"):
                provider.generate(
                    "rock", str(out), is_instrumental=False, lyrics="[Verse]\nHello"
                )

    def test_worker_deduplicates_and_recovers_queued_tasks(self):
        from scripts.yue2_server import Worker

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "download_provenance.json").write_text(
                json.dumps({"revision": "fixed"})
            )
            worker = Worker(p / "jobs", p, p)
            worker.pool.shutdown()
            worker.pool = Mock()
            req = {
                "task_id": "a" * 64,
                "model": "m-a-p/YuE2-3B",
                "style": "jazz",
                "lyrics": "hello",
                "cot": "full",
                "seed": 42,
                "is_instrumental": False,
            }
            worker.submit(req)
            worker.submit(req)
            self.assertEqual(worker.pool.submit.call_count, 1)
            worker.active.clear()  # simulate worker restart with an existing ledger
            worker.submit(req)
            self.assertEqual(worker.pool.submit.call_count, 2)
            with self.assertRaisesRegex(ValueError, "collision"):
                worker.submit({**req, "seed": 43})


if __name__ == "__main__":
    unittest.main()
