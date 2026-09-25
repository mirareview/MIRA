"""Portable prepare/run/evaluate stages. Generation never opens benchmark GT."""

from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean
import csv, json, os, shutil
from .io import read, sha, jsonl, write_json, CachedText, CheckpointMusic
from .profiles import configure, PROFILES
from .metrics import aggregate
from t2m_agent.config import load_app_config
from t2m_agent.paths import ROOT

SAFE_KEYS = (
    "id",
    "prompt",
    "is_instrumental",
    "lyrics",
    "freeze_lyrics",
    "generation_seed",
)


def public_config(cfg):
    return {
        section: {k: v for k, v in values.items() if not k.endswith("api_key")}
        for section, values in asdict(cfg).items()
    }


def runtime_config(m, d):
    cfg = load_app_config(output_root=str(d))
    for section, values in m["config"].items():
        cfg = replace(cfg, **{section: replace(getattr(cfg, section), **values)})
    cfg = replace(cfg, run=replace(cfg.run, output_root=str(d)))
    return cfg


def prepare(
    d,
    benchmark,
    generation,
    profile,
    backend,
    subset=None,
    frozen_tools=None,
    budget=None,
):
    d = Path(d).resolve()
    if (d / "manifest.json").exists():
        raise ValueError("Already prepared; resume existing run")
    items = jsonl(benchmark)
    inputs = jsonl(generation)
    if len({x["id"] for x in items}) != len(items) or len(
        {x["id"] for x in inputs}
    ) != len(inputs):
        raise ValueError("Duplicate item IDs")
    by_id = {x["id"]: x for x in items}
    gen = {x["id"]: x for x in inputs}
    ids = read(subset)["items"] if subset else list(gen)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Empty or duplicate subset")
    selected = []
    gold = []
    for ident in ids:
        if (
            Path(ident).name != ident
            or not ident.replace("_", "").replace("-", "").isalnum()
        ):
            raise ValueError("Unsafe item ID")
        src = gen[ident]
        gt = by_id[ident]
        if any(src[k] != gt[k] for k in ["id", "prompt", "is_instrumental"]):
            raise ValueError("Input and benchmark differ")
        row = {k: src[k] for k in SAFE_KEYS if k in src}
        row["lyrics"] = row.get("lyrics") or ""
        row["freeze_lyrics"] = True
        if not row["is_instrumental"] and not row["lyrics"]:
            raise ValueError("Supply frozen vocal lyrics before preparation")
        if backend == "songgen2":
            row.pop("generation_seed", None)
        else:
            row.setdefault("generation_seed", 831001)
        selected.append(row)
        gold.append(gt)
    cfg = configure(
        load_app_config(output_root=str(d)), profile, backend, budget=budget
    )
    cfg = replace(cfg, tools=replace(cfg.tools, web_cache_dir=str(d / "web_cache")))
    d.mkdir(parents=True, exist_ok=True)
    (d / "generation_input.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in selected)
    )
    write_json(d / "evaluation_only/benchmark.json", gold)
    if frozen_tools:
        for row in selected:
            source = Path(frozen_tools) / row["id"]
            target = d / "frozen_tools" / row["id"]
            target.mkdir(parents=True)
            trace = read(source / "prompt_tool_trace.json")
            if trace["original_prompt"] != row["prompt"].strip():
                raise ValueError("Frozen tool prompt mismatch")
            for name in ["prompt_tool_trace.json", "requirements_structured.json"]:
                shutil.copy2(source / name, target / name)
    sources = {
        str(p.relative_to(ROOT)): sha(p) for p in (ROOT / "t2m_agent").rglob("*.py")
    }
    inputs_hash = {
        str(p.relative_to(d)): sha(p)
        for p in [d / "generation_input.jsonl", d / "evaluation_only/benchmark.json"]
        + list((d / "frozen_tools").rglob("*.json"))
    }
    m = {
        "schema": 1,
        "profile": profile,
        "backend": backend,
        "count": len(ids),
        "items": ids,
        "config": public_config(cfg),
        "source_sha256": sources,
        "input_sha256": inputs_hash,
        "frozen_tools": bool(frozen_tools),
        "generation_seed_policy": (
            "native stochastic API"
            if backend == "songgen2"
            else "831001 default; bestof uses consecutive seeds"
        ),
        "GT_policy": "used exclusively by evaluate, never candidate selection",
        "model_revisions": (
            {
                "model_revision": "29b3558dd46954a0cd9021dc76d5c91864a0f1c7",
                "vae_revision": "9a94e1d0ea9f8087e98f77fa88df4a4068104d2a",
            }
            if backend == "yue2"
            else {}
        ),
    }
    write_json(d / "manifest.json", m)
    write_json(d / "status.json", {"stage": "prepared", "count": len(ids)})


def verify(d, *, evaluation=False):
    m = read(d / "manifest.json")
    for name, h in m["source_sha256"].items():
        if sha(ROOT / name) != h:
            raise ValueError("Source changed: " + name)
    for name, h in m["input_sha256"].items():
        if name.startswith("evaluation_only/") and not evaluation:
            continue
        if sha(d / name) != h:
            raise ValueError("Frozen input changed: " + name)
    return m


class FrozenTools:
    def __init__(self, trace):
        self.trace = trace

    def run(self, prompt, context=None):
        if prompt != self.trace["original_prompt"]:
            raise ValueError("Wrong frozen prompt")
        return self.trace


class FrozenRequirements:
    def __init__(self, rows):
        self.rows = rows

    def decompose(self, prompt):
        from t2m_agent.schemas import Requirement

        return [Requirement(**x) for x in self.rows]


def run(d):
    from t2m_agent.providers.factory import build_music_provider, build_text_provider
    from t2m_agent.providers.caption import MusicFlamingoCaptionProvider
    from t2m_agent.optimizer.musicflamingo_scorer import MusicFlamingoRubricScorer
    from t2m_agent.optimizer.runner import OptimizationRunner
    from t2m_agent.intent.requirements import RequirementAnalyzer, requirement_texts
    from t2m_agent.storage.run_writer import RunWriter
    from t2m_agent.tools.factory import build_tool_loop

    m = verify(d)
    p = dict(PROFILES[m["profile"]])
    cfg = runtime_config(m, d)
    p["budget"] = cfg.run.max_rounds
    music = build_music_provider(cfg.music)
    if m["backend"] == "yue2":
        response = music.session.get(music.base_url + "/health", timeout=5)
        response.raise_for_status()
        if any(response.json().get(k) != v for k, v in m["model_revisions"].items()):
            raise ValueError("YuE model revision differs")
    else:
        music = CheckpointMusic(music)
    text = None
    caption = None
    scorer = None
    loop = None
    analyzer = None
    runner = None
    if m["profile"] != "direct":
        text = CachedText(
            build_text_provider(cfg.text), d / "text_cache", cfg.text.base_url
        )
        caption = MusicFlamingoCaptionProvider(
            model_id=cfg.caption.model,
            device_map=cfg.caption.device_map,
            torch_dtype=cfg.caption.torch_dtype,
        )
        scorer = MusicFlamingoRubricScorer(caption)
        analyzer = RequirementAnalyzer(text)
        loop = (
            build_tool_loop(cfg, text, caption)
            if p["tools"] and not m["frozen_tools"]
            else None
        )
    if p["search"] != "sampling":
        runner = OptimizationRunner(
            config=cfg,
            text_provider=text,
            music_provider=music,
            caption_provider=caption,
            tool_loop=loop,
        )
        runner._mf_rubric_scorer = scorer
        (d / "optimized").mkdir(exist_ok=True)
        writer = RunWriter(str(d), resume_run_dir=str(d / "optimized"))
        write_json(writer.run_dir / "config.json", runner._config_payload())
    items = jsonl(d / "generation_input.jsonl")
    for i, item in enumerate(items, 1):
        if (d / "STOP").exists():
            raise InterruptedError("STOP requested")
        if shutil.disk_usage(d).free < 5 * 1024**3:
            raise RuntimeError("Less than 5 GiB disk free")
        target = d / "items" / item["id"]
        result_path = target / "result.json"
        if result_path.exists():
            if not Path(read(result_path)["output_path"]).is_file():
                raise ValueError("Missing selected audio")
            continue
        write_json(
            d / "status.json",
            {
                "stage": "generating",
                "index": i,
                "total": len(items),
                "item": item["id"],
            },
        )
        target.mkdir(parents=True, exist_ok=True)
        if p["search"] != "sampling":
            summary = writer.items_dir / item["id"] / "item_summary.json"
            if m["frozen_tools"]:
                frozen = d / "frozen_tools" / item["id"]
                runner.tool_loop = FrozenTools(read(frozen / "prompt_tool_trace.json"))
                runner.requirements = FrozenRequirements(
                    read(frozen / "requirements_structured.json")
                )
            result = (
                read(summary)
                if summary.exists()
                else runner.run_item(item, i - 1, writer)
            )
            if p["search"] == "adaptive" and len(result["rounds"]) != p["budget"]:
                raise ValueError("Unexpected candidate count")
            write_json(
                result_path,
                {
                    "output_path": result["best_audio_path"],
                    "best_round": result["best_round"],
                    "actual_candidates": len(result["rounds"]),
                },
            )
        else:
            contract_path = target / "contract.json"
            if contract_path.exists():
                contract = read(contract_path)
            else:
                prompt = item["prompt"]
                trace = {}
                reqs = []
                if p["tools"]:
                    trace = (
                        read(d / "frozen_tools" / item["id"] / "prompt_tool_trace.json")
                        if m["frozen_tools"]
                        else loop.run(prompt)
                    )
                    prompt = " ".join((trace.get("augmented_prompt") or prompt).split())
                if p["budget"] > 1:
                    reqs = (
                        [
                            x["text"]
                            for x in read(
                                d
                                / "frozen_tools"
                                / item["id"]
                                / "requirements_structured.json"
                            )
                        ]
                        if p["tools"] and m["frozen_tools"]
                        else requirement_texts(analyzer.decompose(prompt))
                    )
                    if not reqs:
                        raise ValueError("Empty selection requirements")
                contract = {"prompt": prompt, "requirements": reqs, "tool_trace": trace}
                write_json(contract_path, contract)
            candidates = []
            for slot in range(1, p["budget"] + 1):
                if (d / "STOP").exists():
                    raise InterruptedError("STOP requested")
                cp = target / "candidates" / f"{slot:02d}"
                cp.mkdir(parents=True, exist_ok=True)
                output = cp / ("audio." + cfg.music.output_format)
                kwargs = {
                    "is_instrumental": item["is_instrumental"],
                    "lyrics": item["lyrics"],
                }
                if m["backend"] != "songgen2":
                    kwargs["seed"] = item["generation_seed"] + slot - 1
                generated = music.generate(contract["prompt"], str(output), **kwargs)
                write_json(cp / "generation.json", generated)
                sp = cp / "selection_scores.json"
                checks = read(sp) if sp.exists() else []
                if [x["requirement"] for x in checks] != contract["requirements"][
                    : len(checks)
                ]:
                    raise ValueError("Selection checklist changed")
                for req in contract["requirements"][len(checks) :]:
                    checks.append(scorer.score(str(output), req))
                    write_json(sp, checks)
                candidate = {
                    "candidate": slot,
                    "output_path": str(output),
                    "score": mean(x["p_yes"] for x in checks) if checks else None,
                }
                write_json(cp / "candidate.json", candidate)
                candidates.append(candidate)
            best = max(
                candidates,
                key=lambda x: (
                    x["score"] if x["score"] is not None else 0,
                    -x["candidate"],
                ),
            )
            write_json(
                target / "selection.json",
                {"candidates": candidates, "selected": best, "uses_GT": False},
            )
            write_json(result_path, {**best, "actual_candidates": len(candidates)})
    write_json(d / "generation_complete.json", {"count": len(items)})
    write_json(d / "status.json", {"stage": "generation_complete", "count": len(items)})


def evaluate(d):
    from t2m_agent.providers.caption import MusicFlamingoCaptionProvider
    from t2m_agent.optimizer.musicflamingo_scorer import MusicFlamingoRubricScorer

    m = verify(d, evaluation=True)
    cfg = runtime_config(m, d)
    items = read(d / "evaluation_only/benchmark.json")
    sp = d / "evaluation_only/scores.json"
    rows = read(sp) if sp.exists() else []
    done = {(x["id"], x["rubric_index"]) for x in rows}
    scorer = MusicFlamingoRubricScorer(
        MusicFlamingoCaptionProvider(
            model_id=cfg.caption.model,
            device_map=cfg.caption.device_map,
            torch_dtype=cfg.caption.torch_dtype,
        )
    )
    for i, item in enumerate(items, 1):
        output = read(d / "items" / item["id"] / "result.json")["output_path"]
        write_json(
            d / "status.json", {"stage": "evaluating", "index": i, "total": len(items)}
        )
        for j, rubric in enumerate(item["groundtruth"]):
            if (d / "STOP").exists():
                raise InterruptedError("STOP requested")
            if (item["id"], j) in done:
                continue
            score = scorer.score(output, rubric)
            rows.append(
                {
                    "id": item["id"],
                    "rubric_index": j,
                    "rubric": rubric,
                    "p_yes": score["p_yes"],
                    "source": (
                        "base" if rubric in item["base_groundtruth"] else "completion"
                    ),
                }
            )
            write_json(sp, rows)
            done.add((item["id"], j))
    report = aggregate(items, rows)
    report.update(profile=m["profile"], backend=m["backend"])
    write_json(d / "report.json", report)
    with (d / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(report["metrics"]))
        w.writeheader()
        w.writerow(report["metrics"])
    write_json(d / "evaluation_complete.json", {"count": len(items)})
    write_json(
        d / "status.json",
        {
            "stage": "complete",
            "count": len(items),
            "Overall": report["metrics"]["Overall"],
        },
    )
