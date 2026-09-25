"""Generate two real integration samples, re-fetch one, and save verification results."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from t2m_agent.paths import YUE2_RUNTIME, MUSICFLAMINGO_MODEL


def verify(runtime):
    from t2m_agent.providers.yue2 import YuE2LocalProvider, write_json

    demo = json.loads(
        (runtime / "models/YuE2-3B/examples/tonight-awake.json").read_text()
    )
    output = runtime / "verification"
    output.mkdir(exist_ok=True)
    provider = YuE2LocalProvider(allow_experimental_instrumental=True)
    results = {}
    for name, prompt, lyrics, instrumental in [
        ("vocal", demo["style"], demo["lyrics"], False),
        (
            "instrumental",
            "Smooth instrumental jazz with acoustic guitar, electric piano and saxophone. "
            "Relaxed live-band groove, gentle fade-out with soft ambient pads.",
            "",
            True,
        ),
    ]:
        results[name] = provider.generate(
            prompt,
            str(output / f"{name}.wav"),
            is_instrumental=instrumental,
            lyrics=lyrics,
            seed=831001,
        )
        write_json(output / "generation_results.json", results)
        replay = provider.generate(
            prompt,
            str(output / f"{name}.wav"),
            is_instrumental=instrumental,
            lyrics=lyrics,
            seed=831001,
        )
        if replay != results[name]:
            raise RuntimeError("Completed-task replay changed the result")
    # These are capability checks, not benchmark/optimization scores.
    from t2m_agent.providers.caption import MusicFlamingoCaptionProvider
    from t2m_agent.optimizer.musicflamingo_scorer import MusicFlamingoRubricScorer

    scorer = MusicFlamingoRubricScorer(
        MusicFlamingoCaptionProvider(model_id=MUSICFLAMINGO_MODEL)
    )
    checks = {}
    for name, rubric in [
        ("vocal", "There is audible singing in the music."),
        (
            "instrumental",
            "The music is instrumental, without singing or spoken vocals.",
        ),
    ]:
        checks[name] = scorer.score(str(output / f"{name}.wav"), rubric)
        write_json(output / "capability_checks.json", checks)
    write_json(
        output / "verification.json",
        {
            "integration": "passed",
            "completed_task_replay": "passed",
            "checks": checks,
            "note": "Two smoke samples only; instrumental support remains experimental. "
            "Fixed-seed regeneration reproducibility and optimization gains have not been measured.",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=YUE2_RUNTIME)
    verify(parser.parse_args().runtime.resolve())
