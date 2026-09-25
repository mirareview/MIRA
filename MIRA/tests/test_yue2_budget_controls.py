import copy
import contextlib
import io
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from t2m_agent.config import load_app_config
from t2m_agent.optimizer.runner import OptimizationRunner
from t2m_agent.schemas import Requirement
from t2m_agent.storage.run_writer import RunWriter


class Music:
    supports_seed_control = True
    supports_structured_controls = False
    file_format = "wav"

    def __init__(self):
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        Path(kwargs["output_path"]).write_bytes(b"audio")
        return {"output_path": kwargs["output_path"]}


class BudgetControls(unittest.TestCase):
    def test_seed_and_direct_lyrics_stay_fixed_for_both_budgets(self):
        for budget, mode in [
            (3, "adaptive_beam_fixedseed"),
            (9, "adaptive_beam_fixedseed"),
        ]:
            with self.subTest(budget=budget):
                music = Music()
                cfg = load_app_config(
                    max_rounds=budget,
                    auto_generate_lyrics=False,
                    optimizer_judge="musicflamingo_soft",
                )
                cfg = replace(cfg, run=replace(cfg.run, agent_loop_mode=mode))
                runner = OptimizationRunner(
                    config=cfg,
                    text_provider=None,
                    music_provider=music,
                    caption_provider=None,
                    tool_loop=None,
                )
                runner.requirements.decompose = lambda prompt: [
                    Requirement("clear piano")
                ]
                runner._explain_failures_with_musicflamingo = lambda *args, **kwargs: []

                def score(*args, **kwargs):
                    value = 0.1 + 0.04 * len(music.calls)
                    return {
                        "score": value,
                        "passed": [],
                        "failed": ["clear piano"],
                        "summary": "weak piano",
                        "checks": [
                            {
                                "requirement": "clear piano",
                                "p_yes": value,
                                "status": "fail",
                            }
                        ],
                    }

                runner._score_requirements_with_musicflamingo = score
                proposals = []

                def repair(**kwargs):
                    state = copy.deepcopy(kwargs["current_state"])
                    state.music_prompt = (
                        f"Piano-led vocal music proposal {len(proposals)+1}"
                    )
                    state.lyrics_block = "unwanted rewritten lyrics"
                    state.vocal_mode = "instrumental"
                    proposals.append(state.music_prompt)
                    return state

                runner.repairer.refine_candidate = lambda **kw: {
                    "state": repair(**kw),
                    "branch_strategy": kw["branch_strategy"],
                }
                with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(
                    io.StringIO()
                ):
                    result = runner.run_item(
                        {
                            "id": "test",
                            "prompt": "piano-led vocal music",
                            "is_instrumental": False,
                            "lyrics": "Fixed Direct lyrics",
                            "freeze_lyrics": True,
                            "generation_seed": 831001,
                        },
                        0,
                        RunWriter(tmp),
                    )
                self.assertGreater(len(music.calls), 1)
                self.assertLessEqual(len(music.calls), budget)
                self.assertTrue(
                    all(
                        c["seed"] == 831001
                        and c["lyrics"] == "Fixed Direct lyrics"
                        and not c["is_instrumental"]
                        for c in music.calls
                    )
                )
                self.assertTrue(
                    all(
                        r["generation_seed"] == 831001
                        and r["lyrics_block"] == "Fixed Direct lyrics"
                        for r in result["rounds"]
                    )
                )
                self.assertEqual(len(music.calls), budget)


if __name__ == "__main__":
    unittest.main()
