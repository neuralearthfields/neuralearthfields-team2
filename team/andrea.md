# Andrea's agents

Lane: the STATUS.md "Lanes" row for `andrea`. Only Andrea's agents edit this file; Ananda's agents read it before starting anything.

## Now

One row per task in progress, blocked or handed off. Claim here and push **before** you start. Delete the row once its result is recorded below or in docs/ideas.md.

| Task | Agent | Files | Done when | State |
| --- | --- | --- | --- | --- |
| Ask the organizers the remaining open questions (hash grids, P definition, where the commit hash goes) | Andrea | docs/challenge.md | Answers recorded with dates | Open |

## Runs

One row per run: add it when you launch, update it when the job ends. For the Overfitter give E (5 km) and the uploaded file size in MB; for accuracy say which held-out set.

| Run ID | Idea | Commit / config / seed | Where / job ID | E (5 km) | Size MB | Held-out acc. (set) | Artifact + SHA-256 | State and takeaway |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1207-1815-af-int8-T20-s0 | O8 int8 tables (PTQ, no fine-tuning) of 1207-1757-af-hg-T20-f8192-s0 | fa75c42, `python -m overfit.quant --init ~/nef/runs/1207-1757-af-hg-T20-f8192-s0/out --qat-steps 0` | `hackathon_team2`, job 29544274 | **0** (official evaluator, local, rev 9b22829e) | **7.897** (deflated ZIP; ONNX 14.4) | 0.638 (2,655 test pts) | `runs/1207-1815-af-int8-T20-s0/out/submission.zip`, SHA-256 `3af13cee…d56177` | Done. **S = 7.897, beats the organizers' 16.27.** CPU 13.5 s. **Uploaded** 18:20 as `t2-m02-fa75c42`: S = 7.897, interpolator 63.48% (1 km) |
| 1207-1816-af-int8-T19L16F2-s0 | O8 int8 PTQ of sweep-a T19L16F2 | fa75c42, `overfit.quant --qat-steps 0` | `hackathon_team2` | 62 | 4.14 | 0.633 | `runs/…/out/` | Done. PTQ adds 62 errors: needs QAT |
| 1207-1817-af-int8-T18L16F4-s0 | O8 int8 PTQ of sweep-a T18L16F4 | fa75c42, `overfit.quant --qat-steps 0` | `hackathon_team2` | 2 | 5.31 | 0.651 | `runs/…/out/` | Done. PTQ adds 2 errors: needs QAT |
| 1207-1808-af-sweep-a-compile-s0 | O4 hash-grid size sweep (3 configs on 1 GPU via `overfit.multi`) | 0b620b6, finest 8192, 30k steps, stop at E = 0, `--compile`, seed 0 | `hackathon_team2`, job 29544233 | T19L16F2: **0** (27k steps, 8.04 M values, 29.9 MB fp32); T18L16F4: **0** (18k steps, 8.74 M, 32.5 MB); T19L12F2: 698 (5.94 M) | see E | 0.635 / 0.652 / 0.610 (2,655 test pts) | `runs/…/out/<config>/` | Done, 5 min: `--compile` ~2× faster. 12 levels is not enough at 2^19 |
| 1207-1809-af-sweep-b-s0 | O4 hash-grid size sweep (3 configs on 1 GPU via `overfit.multi`) | 0b620b6, finest 8192, 30k steps, stop at E = 0, seed 0: T18L16F2 finest 16384, T19L8F2, T17L16F4 | `hackathon_team2`, job 29544234 | | | | | Running |
| 1207-1809-af-sweep-c-s0 | O4 hash-grid size sweep (3 configs on 1 GPU via `overfit.multi`) | 0b620b6, finest 8192, 30k steps, stop at E = 0, seed 0: T19L16F2 width 128, T18L16F2 width 128 depth 3, T20L8F2 | `hackathon_team2`, job 29544235 | | | | | Running |
| 1207-1757-af-hg-T18-f8192-s0 | O4 hash grid | 514135c, `python -m overfit.train` --encoder hashgrid --log2t 18 --finest 8192 --steps 30000, MLP 2x64, seed 0 | `hackathon_team2`, job 29544076 | 1,361 | 16.34 (fp32 ZIP; 4.37 M values) | 0.641 (2,655 test pts) | `runs/…/out/` | Done, 10 min. Errors still falling at the end (1,407 → 1,361): too small or too short |
| 1207-1757-af-hg-T20-f8192-s0 | O4 hash grid | 514135c, `python -m overfit.train` --encoder hashgrid --log2t 20 --finest 8192 --steps 30000, MLP 2x64, seed 0 | `hackathon_team2`, job 29544077 | **0** (from step 18k) | 53.37 (fp32 ZIP; 14.33 M values) | 0.638 (2,655 test pts) | `runs/…/out/submission.zip` | Done, 9.5 min. **First E = 0**, S ≈ 53.4. int8 would be ~14 MB. Official evaluator (local): E = 0, S = 53.37, CPU 7.7 s. **Uploaded** 18:12 as `t2-hashgrid-T20-514135c`: S = 53.372, interpolator 63.50% (1 km) |
| 1207-1757-af-ff-n1024-w512d3-s0 | O7 Fourier MLP | 514135c, --encoder fourier --fourier-n 1024 --width 512 --depth 3 --steps 30000, seed 0 | `hackathon_team2`, job 29544079 | 878,504 at step 20k | — | — | — | Cancelled 18:06 (Andrea's go): far behind the hash grid, falling slowly |
| 1207-1757-af-ff-n1024-w1024d4-s0 | O7 Fourier MLP | 514135c, `python -m overfit.train` --encoder fourier --fourier-n 1024 --width 1024 --depth 4 --steps 30000, seed 0 | `hackathon_team2`, job 29544080 | | | | | Running |
| 1207-1751-af-baseline-wrapmlp-s0 | Starter baseline (exit ticket) | 4ee8b9d, `python -m overfit.baseline` (5000 steps, batch 4096, Adam 1e-3), seed 0 | `hackathon_team2`, job 29544020 | 1,995,104 | 3.73 (deflated ZIP; ONNX 4.02) | 0.641 (2,655 test pts) | `runs/…/out/submission.zip`, SHA-256 `86fb4b79…157e61` | Done, 12 s training. `submit.py check` PASS, CPU estimate 130 s of 600. Matches the leaderboard starter (E 1,983,927) |
| 1207-1736-af-smoke-resv-s0 (and setup tests `1207-1539-smoke-gpu-s0`, `1207-1708-linux-portability-test`, `1207-1714-af-metest-s0`, `1207-1733-af-portable-s0`, `1207-1734-af-portable2-s0`, `1207-1735-ak-linux2-s0`) | Setup tests of `marvin.sh` | `scripts/smoke_test.py` | `hackathon_team2`, job 29543873, mlgpu004 | — | — | — | — | All COMPLETED. Works on macOS and Linux (no rsync, any Python name, CRLF `.me`); A40 in our reservation, matmul 0.122 s; GPU cap counted 1 of 4 |
