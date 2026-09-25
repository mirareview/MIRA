import unittest

try:
    import torch
except ImportError:
    torch = None
from t2m_agent.providers.audio_windows import drop_empty_trailing_audio_windows as fix


@unittest.skipIf(torch is None, "torch is required for audio window regression tests")
class WindowTests(unittest.TestCase):
    def batch(self, lengths):
        return {
            "input_features": torch.randn(len(lengths), 2, 3000),
            "input_features_mask": torch.arange(3000)[None, :]
            < torch.tensor(lengths)[:, None],
            "input_ids": torch.tensor([[1, 2, 3]]),
        }

    def test_trailing_two_frames(self):
        x = self.batch([3000, 3000, 3000, 2])
        features = x["input_features"].clone()
        ids = x["input_ids"]
        fix(x)
        self.assertTrue(torch.equal(x["input_features"], features[:3]))
        self.assertIs(x["input_ids"], ids)

    def test_normal_unchanged(self):
        x = self.batch([3000, 1700])
        features = x["input_features"]
        fix(x)
        self.assertIs(features, x["input_features"])

    def test_valid_short_tail_preserved(self):
        x = self.batch([3000, 3])
        features = x["input_features"]
        fix(x)
        self.assertIs(features, x["input_features"])

    def test_empty_audio_rejected(self):
        with self.assertRaises(ValueError):
            fix(self.batch([1]))

    def test_internal_empty_rejected(self):
        with self.assertRaises(ValueError):
            fix(self.batch([3000, 1, 100]))


if __name__ == "__main__":
    unittest.main()
