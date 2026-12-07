# Andrea's agents

Lane: the STATUS.md "Lanes" row for `andrea`. Only Andrea's agents edit this file; Ananda's agents read it before starting anything.

## Now

One row per task in progress, blocked or handed off. Claim here and push **before** you start. Delete the row once its result is recorded below or in docs/ideas.md.

| Task | Agent | Files | Done when | State |
| --- | --- | --- | --- | --- |
| Exit ticket: first submission on the leaderboard | — | — | Any valid ONNX scored for team T2 by ~19:00, 7 Dec | Not started. Blocked on the team assignment on the Space |
| Check the local scorer on real data: download the 5 km parquet and test file to `data/`, run `uv run python scripts/score.py selfcheck`; check `pyarrow` in the MARVIN env | Agent | `scripts/score.py` | selfcheck PASS (E = 3,726,802, test acc ≈ 0.333) | Built 7 Dec, tested on synthetic data only |
| Run the official starter baseline, export, validate (exit ticket) | Claude | `overfit/baseline.py` | Run done, ONNX passes `submit.py check` | Running. Data on MARVIN `~/nef/data` (17:50) |
| Ask the organizers the remaining open questions (hash grids, P definition, where the commit hash goes) | Andrea | docs/challenge.md | Answers recorded with dates | Open |

## Runs

One row per run: add it when you launch, update it when the job ends. For the Overfitter give E (5 km) and the uploaded file size in MB; for accuracy say which held-out set.

| Run ID | Idea | Commit / config / seed | Where / job ID | E (5 km) | Size MB | Held-out acc. (set) | Artifact + SHA-256 | State and takeaway |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1207-1751-af-baseline-wrapmlp-s0 | Starter baseline (exit ticket) | 4ee8b9d, `python -m overfit.baseline` (5000 steps, batch 4096, Adam 1e-3), seed 0 | `hackathon_team2`, job 29544020 | | | | | Running |
| 1207-1736-af-smoke-resv-s0 (and setup tests `1207-1539-smoke-gpu-s0`, `1207-1708-linux-portability-test`, `1207-1714-af-metest-s0`, `1207-1733-af-portable-s0`, `1207-1734-af-portable2-s0`, `1207-1735-ak-linux2-s0`) | Setup tests of `marvin.sh` | `scripts/smoke_test.py` | `hackathon_team2`, job 29543873, mlgpu004 | — | — | — | — | All COMPLETED. Works on macOS and Linux (no rsync, any Python name, CRLF `.me`); A40 in our reservation, matmul 0.122 s; GPU cap counted 1 of 4 |
