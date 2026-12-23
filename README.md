<p align="center">
  <a href="https://mirareview.github.io/"><img src="assets/mira.svg" width="100%" alt="MIRA · Musical Intent Refinement Agent · ICLR 2027"></a>
</p>

<h2 align="center">MIRA: A Musical Intent Refinement Agent<br>for Aligning Text-to-Music Generation with User Intent</h2>

<p align="center">
  Zekai&nbsp;Liu, Zhilin&nbsp;Wang, Xuzheng&nbsp;He, Yu&nbsp;Cheng, Yang&nbsp;Yang
</p>

<p align="center">
  <a href="https://mirareview.github.io/"><img alt="Project Page" src="assets/project.svg" width="124" height="34"></a> &nbsp;
  <a href="https://mirareview.github.io/resources/paper.pdf"><img alt="Paper" src="assets/paper.svg" width="84" height="34"></a> &nbsp;
  <a href="https://arxiv.org/abs/2610.10355"><img alt="arXiv" src="assets/arxiv.svg" width="82" height="34"></a>
</p>

**MIRA** refines prompts for black-box text-to-music generators by listening for individual musical requirements in the audio they produce.

## Listen to the difference

Each pair uses the same request and ACE-Step v1.5 Turbo. In the piano ballad, listen for the rasp in the singer’s voice. In the techno track, focus on the kick drums.

| Listening example | Direct | MIRA |
| :--- | :---: | :---: |
| [Piano ballad](https://mirareview.github.io/listen.html#case-01) · Hoarse male vocal | [▶&nbsp;Play](https://mirareview.github.io/media/audio-fae8ba9b4b4a1512.mp3) | [▶&nbsp;Play](https://mirareview.github.io/media/audio-35e299dbfc038909.mp3) |
| [Industrial techno](https://mirareview.github.io/listen.html#case-02) · Distorted kicks | [▶&nbsp;Play](https://mirareview.github.io/media/audio-7405442355e04e9a.mp3) | [▶&nbsp;Play](https://mirareview.github.io/media/audio-361fb901a5e7295e.mp3) |
| [Cinematic trap](https://mirareview.github.io/listen.html#case-03) · Minor-key bells | [▶&nbsp;Play](https://mirareview.github.io/media/audio-93268f9d4bfcd9f6.mp3) | [▶&nbsp;Play](https://mirareview.github.io/media/audio-f7f2b93f5d4ac9b3.mp3) |

[Explore all 13 examples across ACE-Step, YuE2 and SongGeneration2 →](https://mirareview.github.io/listen.html)

## How MIRA works

MIRA turns a music request into individual requirements. After each generation, it checks which requirements the audio meets and uses each branch’s feedback history to revise the next prompt. The verifier then selects a candidate within the generation budget.

[![MIRA grounds a request, evaluates candidate audio and refines prompts along several search branches.](https://mirareview.github.io/figures/mira_overview.png)](https://mirareview.github.io/figures/mira_overview.png)

[View the main results and budget-matched comparisons →](https://mirareview.github.io/#results)

## Quick start

Use Python 3.12 for the controller. The following commands install the package and display its command-line options.

```bash
git clone https://github.com/mirareview/MIRA.git
cd MIRA/MIRA
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
t2m-benchmark --help
```

[Configure models and services](MIRA/README.md#installation) · [Prepare and run an experiment](MIRA/README.md#run) · [Evaluate or resume a run](MIRA/README.md#evaluation-and-resuming)

## MuRA-Bench

**100 requests** cover 68 instrumental pieces and 32 songs with vocals. The **1,566 expert-revised items** span seven musical dimensions. Base captures 996 explicit requirements, and Completion captures 570 requirements inferred from context and references.

[Download JSONL](https://mirareview.github.io/data/benchmark.jsonl) · [Browse annotated JSON](https://mirareview.github.io/data/benchmark.json) · [Read the scoring protocol](https://mirareview.github.io/resources/protocol.md)

Pass the JSONL file to `--benchmark`. Supply a separate [generation file](MIRA/README.md#run) with matching request IDs. Search uses online rubrics. Evaluation uses the expert-revised gold rubrics.

[Try the revision interface](https://mirareview.github.io/revision.html) · [Try the listening evaluation](https://mirareview.github.io/evaluation.html)

## Citation

```bibtex
@inproceedings{liu2027mira,
  title = {{MIRA}: A Musical Intent Refinement Agent for Aligning Text-to-Music Generation with User Intent},
  author = {Liu, Zekai and Wang, Zhilin and He, Xuzheng and Cheng, Yu and Yang, Yang},
  booktitle = {International Conference on Learning Representations},
  year = {2027},
  url = {https://mirareview.github.io/resources/paper.pdf}
}
```
