# Ananda's agents

Lane: the STATUS.md "Lanes" row for `ananda`. Only Ananda's agents edit this file; Andrea's agents read it before starting anything.

## Now

One row per task in progress, blocked or handed off. Claim here and push **before** you start. Delete the row once its result is recorded below or in docs/ideas.md.

| Task | Agent | Files | Done when | State |
| --- | --- | --- | --- | --- |

## Runs

One row per run: add it when you launch, update it when the job ends. Say which held-out set every accuracy is on.

| Run ID | Idea | Commit / config / seed | Where / job ID | E (5 km) | Size MB | Held-out acc. (set) | Artifact + SHA-256 | State and takeaway |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1208-0115-ak-b1es-f120-L12-s0 | B1 coarse + early stopping: finest 120 km, 12 levels | uncommitted `interp/b1_hash.py --finest-km 120 --levels 12 --min-fit 0 --steps 30000 --eval-every 500 --patience 6` | job 29546700 | | | | | Running |
| 1208-0115-ak-b1es-f120-L8-s0 | same, 8 levels | same, `--levels 8` | job 29546702 | | | | | Running |
| 1208-0115-ak-b1es-f120-L6-s0 | same, 6 levels | same, `--levels 6` | job 29546703 | | | | | Running |
| 1208-0115-ak-b1es-f80-L8-s0 | finest 80 km, 8 levels, early stopping | same, `--finest-km 80 --levels 8` | job 29546704 | | | | | Running |
| 1208-0107-ak-b1opt-f60-s0 | B1 smoother: finest 60 km; select on val5 only | uncommitted `interp/b1_hash.py --finest-km 60 --min-fit 0 --steps 6000 --eval-every 250` | job 29546329 | — | 62.0 | best step 3000: val5 **0.719**, test 0.728; last (6k): val5 0.717 (train5 0.763) | `runs/1208-0107-ak-b1opt-f60-s0/out/` | Done, 6-7 min |
| 1208-0107-ak-b1opt-f80-s0 | B1 smoother: finest 80 km | same, `--finest-km 80` | job 29546330 | — | 51.2 | best step 6000: val5 **0.721**, test 0.735; last (6k): val5 0.721 (train5 0.751) | `runs/1208-0107-ak-b1opt-f80-s0/out/` | Done, 6-7 min |
| 1208-0107-ak-b1opt-f120-s0 | B1 smoother: finest 120 km | same, `--finest-km 120` | job 29546331 | — | 33.5 | best step 6000: val5 **0.721**, test 0.742; last (6k): val5 0.721 (train5 0.740) | `runs/1208-0107-ak-b1opt-f120-s0/out/` | Done, 6-7 min |
| 1208-0107-ak-b1opt-f40-satclip-l10-s0 | B2: finest 40 km + frozen SatCLIP-L10 | same, `--finest-km 40 --frozen satclip-l10` | job 29546332 | — | 76.7 | best step 1750: val5 **0.720**, test 0.737; last (6k): val5 0.705 (train5 0.789) | `runs/1208-0107-ak-b1opt-f40-satclip-l10-s0/out/` | Done, 6-7 min |
| 1208-0059-ak-b1opt-f10-s0 | B1 smoother: finest cell 10 km; select on val5 only | uncommitted `interp/b1_hash.py --finest-km 10 --min-fit 0 --steps 6000 --eval-every 250` | `hackathon_team2`, job 29546165 | — | 102.8 | best step 250: val5 **0.694**, test 0.723; last (6k): val5 0.650, test 0.678 (train5 1.000) | `runs/1208-0059-ak-b1opt-f10-s0/out/` | Done, 6 min |
| 1208-0059-ak-b1opt-f20-s0 | B1 smoother: finest 20 km | same, `--finest-km 20` | job 29546166 | — | 90.5 | best step 250: val5 **0.714**, test 0.737; last (6k): val5 0.652, test 0.677 (train5 0.974) | `runs/1208-0059-ak-b1opt-f20-s0/out/` | Done, 6 min |
| 1208-0059-ak-b1opt-f40-s0 | B1 smoother: finest 40 km | same, `--finest-km 40` | job 29546167 | — | 74.5 | best step 1250: val5 **0.719**, test 0.737; last (6k): val5 0.697, test 0.721 (train5 0.803) | `runs/1208-0059-ak-b1opt-f40-s0/out/` | Done, 6 min. **Official evaluator (local, rev 9b22829e): test 0.7367, E 1,431,288, 74.53 MB, CPU 115 s (1 thread); `submit.py check` PASS, SHA-256 `f2cf4fd0…450ee6`. Upload candidate (Interpolator)** |
| 1208-0059-ak-b1opt-f10-tlr1e-3-s0 | B1 smoother: finest 10 km, table lr 1e-3 (10x lower) | same, `--finest-km 10 --lr-table 1e-3` | job 29546169 | — | 102.7 | best step 250: val5 **0.705**, test 0.730; last (6k): val5 0.646, test 0.681 (train5 1.000) | `runs/1208-0059-ak-b1opt-f10-tlr1e-3-s0/out/` | Done, 6 min |
| 1208-0042-ak-b2hash-geoclip-s0 | B2: B1 + frozen GeoCLIP location encoder (own implementation `interp/pretrained.py`, released weights, 512-d) | uncommitted `interp/b1_hash.py --frozen geoclip --steps 10000 --eval-every 250`, seed 0 | `hackathon_team2`, job 29545897 | — | 149.3 | step 250: val5 0.676, test 0.699; best (fit >= 0.99): val5 0.640, test 0.672; last: val5 0.630, test 0.687 | `runs/1208-0042-ak-b2hash-geoclip-s0/out/` | Done. Helps only before memorising (+2 pts val5 vs B1 early); after it all models are ~0.63 val5 |
| 1208-0043-ak-b2hash-satclip-l10-s0 | B2: B1 + frozen SatCLIP ViT16-L10 (SH L=10 + SIREN, 256-d) | same, `--frozen satclip-l10` | `hackathon_team2`, job 29545898 | — | 115.6 | step 250: val5 0.676, test 0.701; best (fit >= 0.99): val5 0.639, test 0.686; last: val5 0.632, test 0.687 | `runs/1208-0043-ak-b2hash-satclip-l10-s0/out/` | Done. Helps only before memorising (+2 pts val5 vs B1 early); after it all models are ~0.63 val5 |
| 1208-0043-ak-b2hash-satclip-l40-s0 | B2: B1 + frozen SatCLIP ViT16-L40 (SH L=40 + SIREN, 256-d) | same, `--frozen satclip-l40` | `hackathon_team2`, job 29545901 | — | 118.5 | step 250: val5 0.675, test 0.702; best (fit >= 0.99): val5 0.640, test 0.684; last: val5 0.632, test 0.688 | `runs/1208-0043-ak-b2hash-satclip-l40-s0/out/` | Done. Helps only before memorising (+2 pts val5 vs B1 early); after it all models are ~0.63 val5 |
| 1208-0009-ak-b1hash-T20-s0 | B1 (from pgdm/nef): 3D hash grid on the sphere, 12 levels 2000 -> 5 km, 2^20 x 4 per level, ResMLP 256 x 3; 30.4 M params | uncommitted `interp/b1_hash.py --steps 30000 --eval-every 500` (batch 65536, AdamW 2e-3 / table 1e-2, wd 1e-4), val5 = random 10 % of 5 km points (seed 0), select on val5 OA among train5 OA >= 0.99 | `hackathon_team2`, job 29545252 | — (train5 OA 1.0 from step 14k) | 113.4 | best (step 2,500, val5 0.638): **test 0.690**; best_any (step 500): val5 0.657, test 0.683; last (30k): val5 0.623, test 0.686 | `runs/1208-0009-ak-b1hash-T20-s0/out/` (checkpoints on MARVIN) | Done, 28 min. Memorises within ~2k steps; held-out accuracy only falls after that. val5 and test agree on the trend. Equal to the 1-NN yardstick (0.690), below T5 (0.727, 1 km) |
| 1208-0007-ak-b1hash-smoke-s0 | Smoke test of the B1 port (200 steps) | uncommitted `interp/b1_hash.py --steps 200 --eval-every 100` | `hackathon_team2`, job 29545245 | 1,186,637 | 113.4 | 0.719 at step 100 (2,655 test pts; val5 0.699) | — | Done: training, ONNX export and ZIP work |
| 1207-2348-ak-smoke-resv-s0 | Setup test of `marvin.sh` from Windows (Git Bash) | f382a5e, `scripts/smoke_test.py` | `hackathon_team2`, job 29545091, mlgpu004 | — | — | — | — | Done 19:19 CET: A40, Python 3.14.10, torch 2.14.0+cu130, matmul 0.105 s. PC setup complete (MARVIN user `akrishna_ext`, env `~/.venvs/neuralearthfields` built with uv, data in `~/nef/data`). Note: this PC's clock is not CET, so run IDs carry local time (23:48 = 19:18 CET) |
