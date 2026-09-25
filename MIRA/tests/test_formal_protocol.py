import json
from dataclasses import replace
from pathlib import Path
import pytest
from t2m_agent.config import load_app_config
from t2m_agent.experiments.profiles import configure
from t2m_agent.experiments.benchmark import prepare, verify, public_config
from t2m_agent.experiments.metrics import aggregate, DIMS
from t2m_agent.experiments.io import CheckpointMusic

ROOT = Path(__file__).resolve().parents[1]


def test_mira_profiles_and_budgets():
    cfg = load_app_config()
    for budget in (3, 9):
        prepared = configure(cfg, "mira", "yue2", budget=budget)
        assert prepared.run.max_rounds == budget and prepared.run.item_memory
        assert prepared.run.tree_memory_deadband == 0.03
    assert not configure(cfg, "no_memory", "yue2").run.item_memory
    assert configure(cfg, "mira", "songgen2").run.agent_loop_mode == "adaptive_beam"
    with pytest.raises(ValueError):
        configure(cfg, "mira", "yue2", budget=4)


@pytest.fixture
def source_data(tmp_path):
    items = [
        {
            "id": f"item_{i:02d}",
            "prompt": "Instrumental piano with a warm mood",
            "is_instrumental": True,
            "groundtruth": ["piano", "warm"],
            "base_groundtruth": ["piano"],
            "reference_groundtruth": ["warm"],
            "dimensions": {"instrumentation_vocal": ["piano"], "mood": ["warm"]},
        }
        for i in range(20)
    ]
    benchmark = tmp_path / "benchmark.jsonl"
    benchmark.write_text("".join(json.dumps(x) + "\n" for x in items))
    generation = tmp_path / "generation.jsonl"
    generation.write_text(benchmark.read_text())
    subset = tmp_path / "subset.json"
    subset.write_text(json.dumps({"items": [x["id"] for x in items]}))
    return benchmark, generation, subset


def test_prepare_isolates_GT_and_preserves_first20(tmp_path, monkeypatch, source_data):
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-not-a-real-key")
    d = tmp_path / "run"
    prepare(d, source_data[0], source_data[1], "mira", "yue2", source_data[2])
    rows = [
        json.loads(s) for s in (d / "generation_input.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 20 and all(
        "groundtruth" not in x and "dimensions" not in x for x in rows
    )
    assert "test-only-not-a-real-key" not in (d / "manifest.json").read_text()
    verify(d, evaluation=True)
    (d / "evaluation_only/benchmark.json").write_text("CHANGED")
    verify(d)  # generation doesn't open GT at all, including its hash
    with pytest.raises(ValueError):
        verify(d, evaluation=True)


def test_aggregation_weights_items_not_rubrics_and_missing_dimensions():
    items = [
        {
            "id": "a",
            "groundtruth": ["x", "y"],
            "base_groundtruth": ["x"],
            "reference_groundtruth": ["y"],
            "dimensions": {"style": ["x"], "mood": ["y"]},
        },
        {
            "id": "b",
            "groundtruth": ["z"],
            "base_groundtruth": ["z"],
            "reference_groundtruth": [],
            "dimensions": {"style": ["z"]},
        },
    ]
    rows = [
        {"id": "a", "rubric_index": 0, "rubric": "x", "p_yes": 1},
        {"id": "a", "rubric_index": 1, "rubric": "y", "p_yes": 0},
        {"id": "b", "rubric_index": 0, "rubric": "z", "p_yes": 1},
    ]
    r = aggregate(items, rows)
    assert r["metrics"]["Overall"] == 0.75
    assert r["metrics"]["Style"] == 1 and r["metrics"]["Mood"] == 0
    assert r["metrics"]["Comp."] == 0 and r["metrics"]["D-Macro"] is None
    with pytest.raises(ValueError):
        aggregate(items, rows + rows[:1])


def test_checkpoint_refuses_ambiguous_resubmit(tmp_path):
    class Failing:
        def generate(self, *a, **k):
            raise TimeoutError("unknown provider state")

    music = CheckpointMusic(Failing())
    p = tmp_path / "audio.wav"
    with pytest.raises(TimeoutError):
        music.generate("prompt", str(p))
    with pytest.raises(RuntimeError, match="Unconfirmed"):
        music.generate("prompt", str(p))


def test_mock_bestof_and_heldout_evaluation(tmp_path, monkeypatch, source_data):
    from t2m_agent.experiments import benchmark as module
    from t2m_agent.providers import factory, caption
    from t2m_agent.optimizer import musicflamingo_scorer
    from t2m_agent.intent import requirements
    from t2m_agent.schemas import Requirement

    d = tmp_path / "best"
    item = json.loads(source_data[0].read_text().splitlines()[0])
    subset = tmp_path / "subset.json"
    subset.write_text(json.dumps({"items": [item["id"]]}))
    prepare(d, source_data[0], source_data[1], "bestof9", "acestep", subset)
    calls = []

    class Music:
        def generate(self, prompt, output_path, **kwargs):
            calls.append(kwargs["seed"])
            Path(output_path).write_bytes(b"fake-audio")
            return {"output_path": output_path}

    class Text:
        model = "fake"

    class Scorer:
        def __init__(self, *a):
            pass

        def score(self, audio, req):
            return {"requirement": req, "p_yes": int(Path(audio).parent.name) / 10}

    monkeypatch.setattr(factory, "build_music_provider", lambda *a, **k: Music())
    monkeypatch.setattr(factory, "build_text_provider", lambda *a, **k: Text())
    monkeypatch.setattr(caption, "MusicFlamingoCaptionProvider", lambda **k: object())
    monkeypatch.setattr(musicflamingo_scorer, "MusicFlamingoRubricScorer", Scorer)
    monkeypatch.setattr(
        requirements.RequirementAnalyzer,
        "decompose",
        lambda *a: [Requirement("only prompt-derived requirement")],
    )
    # Hide the GT file entirely; generation must still succeed.
    gt = d / "evaluation_only/benchmark.json"
    held = gt.with_suffix(".hidden")
    gt.rename(held)
    module.run(d)
    assert calls == list(range(831001, 831010))
    result = json.loads((d / "items" / item["id"] / "result.json").read_text())
    assert result["candidate"] == 9
    module.run(d)
    assert len(calls) == 9  # completed item isn't regenerated
    held.rename(gt)
    module.evaluate(d)
    report = json.loads((d / "report.json").read_text())
    assert report["count"] == 1 and report["metrics"]["Overall"] == 0.9
