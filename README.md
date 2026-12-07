# Neural Earth Fields: team T2

**Andrea Federici and Ananda Krishnan · Bonn, 7–8 December 2026 · submissions close 09:00 CET on 8 December**

Predict global land cover (11 ESA WorldCover classes) from longitude and latitude with an ONNX model. Rules and facts: [docs/challenge.md](docs/challenge.md). Plan: [docs/strategy.md](docs/strategy.md). Live board: [STATUS.md](STATUS.md).

## Set up your PC (once)

1. Clone this repo and work from its root.
2. `cp .me.example .me` and fill it in: who you are (`id`: `andrea` or `ananda`), initials, machine notes. It stays on your PC.
3. `uv sync` builds `.venv` (Python 3.12) with the starter's packages plus `onnxruntime` 1.22.0 for submission checks. Use `uv run python …` to run tools, the same on every OS. On Linux this pulls the CUDA build of PyTorch (a few GB); training runs on MARVIN anyway.
4. VPN, MARVIN SSH key and the job script (macOS, Linux, Windows): [docs/compute.md](docs/compute.md), "Setting up a teammate's PC".

## Files

| File | Use it for |
| --- | --- |
| [AGENTS.md](AGENTS.md) | Rules for every agent (Claude reads it through CLAUDE.md, Codex reads it directly) |
| `.me` | On each PC only (git-ignored): who runs the agents there. Template: [.me.example](.me.example) |
| [STATUS.md](STATUS.md) | Shared board: decisions, lanes, best results |
| [team/](team/) | One notes file per person (`andrea.md`, `ananda.md`): current tasks and every run |
| [docs/challenge.md](docs/challenge.md) | Rules, data, scoring, ONNX interface, schedule, open questions. Facts marked confirmed or assumed |
| [docs/strategy.md](docs/strategy.md) | How we aim to win each award; milestones; presentation outline |
| [docs/ideas.md](docs/ideas.md) | Every allowed approach, its state and evidence |
| [docs/knowledge.md](docs/knowledge.md) | Background: location encoders, small zero-error models, ONNX pitfalls |
| [docs/compute.md](docs/compute.md) | MARVIN runbook for agents, teammate PC setup, cluster facts |
| [scripts/marvin.sh](scripts/marvin.sh) | How agents submit, watch, fetch and cancel MARVIN jobs ([runbook](docs/compute.md)) |
| [scripts/submit.py](scripts/submit.py) | Check an ONNX against the official rules; upload (uploader only); list scores. Run with `uv run python` |
| [scripts/score.py](scripts/score.py) | Run the official evaluator locally at a pinned revision |
| [scripts/watch_health.sh](scripts/watch_health.sh) | Health watch for your MARVIN jobs (quota, failures, stalls, idle GPUs); runs [scripts/health.py](scripts/health.py) on the login node ([runbook](docs/compute.md)) |
| [SUBMISSIONS.md](SUBMISSIONS.md) | One row per competition upload, with its Git commit |
| `.claude/skills/` | Agent routines: `run-job`, `jobs`, `submit` (Claude loads them; other agents can read the `SKILL.md` files) |
| [starter.ipynb](starter.ipynb), `pyproject.toml`, `uv.lock` | The organizers' starter (below) and our shared Python environment |

## Starting an agent session

Start agents from the **root of your own clone**, so they find `.me`, `AGENTS.md`, `CLAUDE.md` and `.claude/skills/`. Several agents on one PC share that clone and work on separate files. Give each agent a bounded task in your lane:

```text
Read .me, AGENTS.md, STATUS.md and both files in team/. Then take the task below.
Goal:
Files you own:
Inputs and interfaces:
Validation and resource limits:
Report changed files, commands and results, any commit or Slurm job IDs, and blockers.
```

## Official starter

[starter.ipynb](starter.ipynb) is the organizers' baseline: it downloads the data, trains a Wrap encoder + MLP (~1 M parameters), exports `outputs/model.onnx` and `outputs/submission.zip`, scores it, and can upload it. Run it with `uv run jupyter lab starter.ipynb`. Its text still says P counts stored values; the leaderboard now counts file size in MB ([docs/challenge.md](docs/challenge.md)).

Data: ESA WorldCover 10 m 2021 v200, © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
