# MIRA

Code for **MIRA: A Musical Intent Refinement Agent for Aligning Text-to-Music Generation with User Intent** (ICLR 2027).

Zekai Liu, Zhilin Wang, Xuzheng He, Yu Cheng, Yang Yang

[Project page](https://mirareview.github.io/) · [Paper](https://mirareview.github.io/resources/paper.pdf) · [arXiv](https://arxiv.org/abs/2610.10355) · [MuRA-Bench (JSONL)](https://mirareview.github.io/data/benchmark.jsonl)

MIRA constructs an online rubric from a request and admitted tool evidence, evaluates generated audio with MusicFlamingo, and searches complete prompt revisions within a candidate budget. Branch-specific memory records parent–child changes and contrasts between candidates at the same tree depth. Final selection uses the highest mean rubric satisfaction, with pass rate, lower-tail satisfaction, minimum score, and generation order as tie-breakers.

## Structure

```text
t2m_agent/
  experiments/   Unified preparation, execution, evaluation and supervision
  optimizer/     Budgeted search, tree memory, candidate refinement and selection
  intent/        Online rubric decomposition and generation controls
  tools/         Reference retrieval, audio evidence, scene mapping and evidence gate
  providers/     Kimi, MusicFlamingo, ACE-Step, SongGeneration2 and YuE2 interfaces
  storage/       Candidate and run records
scripts/         YuE2 model download, service startup and health checks
integrations/    SongGeneration2 resident service
tests/           Component and offline workflow tests
requirements/    Separate application, evaluation and YuE2 dependencies
```

This repository contains source code and dependency/configuration files. Supply benchmark inputs, model weights and API credentials separately.

## Installation

Use Python 3.12 for the controller and evaluator:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
pip install -r requirements/evaluation.txt
touch .env
```

In your local `.env`, set `MOONSHOT_API_KEY` from the [Moonshot API platform](https://platform.moonshot.ai), the `MUSICFLAMINGO_LOCAL_DIR` model path and the selected generator endpoint. The default endpoint is `https://api.moonshot.ai/v1` and the model ID is `kimi-k2.6`. Kimi 2.6 is invoked with temperature 0.6 and thinking disabled. Use separate Python environments for generation services whose Torch/Transformers requirements differ from MusicFlamingo.

- ACE-Step: start its API and set `ACESTEP_BASE_URL`.
- SongGeneration2: follow [the service instructions](integrations/songgen2/README.md).
- YuE2: install `requirements/yue2-worker.txt` in `runtime/yue2/.venv`, then run `python scripts/download_yue2.py` and `python scripts/start_yue2_server.py`. Use `--runtime` to select the runtime directory and `--port` to select the service port; `scripts/verify_yue2.py` checks service/model availability.

## Run

The single experiment entry point is `t2m-benchmark`, also available as `python -m t2m_agent.experiments`.

```bash
t2m-benchmark prepare \
  --directory runs/mira_b9 \
  --backend yue2 \
  --budget 9 \
  --benchmark /path/to/benchmark.jsonl \
  --generation /path/to/generation.jsonl

t2m-benchmark verify --directory runs/mira_b9
t2m-benchmark supervise --directory runs/mira_b9
t2m-benchmark status --directory runs/mira_b9
```

Supported refinement backends: `acestep`, `songgen2`, `yue2`. MIRA is the default profile. `--budget 3` and `--budget 9` use the same search controller. Budget includes the initial generation. The repair threshold is 0.60; memory changes of magnitude at most 0.03 are stable.

Generation input is JSONL with `id`, `prompt`, `is_instrumental`, and optional `lyrics` and `generation_seed`. Supply fixed lyrics for vocal requests. The same lyrics are preserved across candidate revisions. SongGeneration2 uses its native stochastic API; YuE2 and ACE-Step use controlled seeds where supported.

The [MuRA-Bench JSONL file](https://mirareview.github.io/data/benchmark.jsonl) contains the matching `id`, `prompt`, `is_instrumental`, `groundtruth`, `base_groundtruth`, `reference_groundtruth`, and `dimensions`. The seven dimension keys are `style`, `instrumentation_vocal`, `mood`, `rhythm`, `harmony_melody`, `structure_energy`, and `production_texture`; values are lists of rubric strings. Gold rubrics are saved under `evaluation_only/` and are not used to generate or select candidates.

Optional `--subset /path/to/ids.json` accepts `{"items": ["id1", "id2"]}`. Optional `--frozen-tools /path/to/tools` accepts per-ID directories containing `prompt_tool_trace.json` and `requirements_structured.json`, enabling fixed tool evidence and online requirements.

Paper comparison profiles use the same entry point:

| `--profile` | Setting |
|---|---|
| `mira` | Tool grounding, adaptive search and tree memory |
| `no_memory` | Tool grounding and adaptive search, without memory |
| `tools_bestof9` | Nine independent candidates from a tool-grounded prompt |
| `bestof9` | Nine independent candidates from the original prompt |
| `direct` | One candidate from the original prompt |

Direct and sampling baselines have fixed candidate budgets; omit `--budget` for these profiles.

## Evaluation and resuming

`run` and `evaluate` can be invoked separately. Evaluation writes `report.json`, `metrics.csv`, and per-rubric probabilities to `evaluation_only/scores.json`. Overall averages rubric probabilities within each request, then averages requests equally. D-Macro averages the seven resulting dimension scores.

`supervise` performs generation and then evaluation, retries failed stages up to five times, and records a heartbeat. For detached execution:

```bash
nohup t2m-benchmark supervise --directory runs/mira_b9 > runs/mira_b9/supervisor.log 2>&1 &
```

Create `runs/mira_b9/STOP` to stop; remove it and restart the same command to resume. Completed outputs and text responses are cached. Ambiguous requests are held for reconciliation rather than automatically submitted again. Restart the supervisor after a host/container restart.

## Tests

```bash
pytest -q
```

Tests use synthetic inputs and fake providers; they do not submit paid generation requests.
