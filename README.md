# MIRA: A Musical Intent Refinement Agent for Aligning Text-to-Music Generation with User Intent

**ICLR 2027**

Zekai Liu<sup>1</sup> · Zhilin Wang<sup>2</sup> · Xuzheng He<sup>3</sup> · Yu Cheng<sup>4</sup> · Yang Yang<sup>5</sup>

<sup>1</sup> Shandong University<br>
<sup>2</sup> University of Science and Technology of China<br>
<sup>3</sup> Central Conservatory of Music<br>
<sup>4</sup> Kunlun Tech Co. Ltd.<br>
<sup>5</sup> Shanghai Jiao Tong University

[Project page](https://mirareview.github.io/) · [Paper](https://mirareview.github.io/resources/paper.pdf) · [arXiv](https://arxiv.org/abs/2610.10355) · [MuRA-Bench (JSONL)](https://mirareview.github.io/data/benchmark.jsonl) · [Listening gallery](https://mirareview.github.io/listen.html)

MIRA refines prompts for black-box text-to-music generators. It turns each request into a rubric, checks generated audio against individual requirements, and uses feedback from each search branch to revise the next prompt.

## Run MIRA

The [implementation](MIRA/) supports ACE-Step, SongGeneration2 and YuE2. Start in the package directory with Python 3.12.

```bash
git clone https://github.com/mirareview/MIRA.git
cd MIRA/MIRA
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
t2m-benchmark --help
```

See the [setup and experiment guide](MIRA/README.md) for model services, preparation, generation and evaluation.

## MuRA-Bench

[Download the benchmark](https://mirareview.github.io/data/benchmark.jsonl) or [view the requests and annotated rubrics in JSON](https://mirareview.github.io/data/benchmark.json). The 100 requests include 68 instrumental and 32 vocal requests. The 1,566 expert-revised rubric items comprise 996 Base and 570 Completion items across seven musical dimensions.

Use the JSONL file for the `--benchmark` argument. The [generation input](MIRA/README.md#run) is a separate file with matching request IDs. MIRA uses online rubrics during search and reserves the gold rubrics for evaluation.

[Human assessment protocol](https://mirareview.github.io/resources/protocol.md) · [Evaluation demo](https://mirareview.github.io/evaluation.html) · [Revision demo](https://mirareview.github.io/revision.html)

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
