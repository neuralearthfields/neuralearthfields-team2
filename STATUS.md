# Team status

**Phase:** event. Team **T2** (Andrea + Ananda Krishnan). **Exit ticket done** (18:12, S = 53.37). Submissions close **09:00 CET, 8 December** (slides 7 Dec). Rules and schedule: [challenge](docs/challenge.md).

Keep this page to one screen. Detail lives in the linked documents.

## Decisions

| Topic | Current state |
| --- | --- |
| Teammate and coordinator | Team T2: Andrea Federici + Ananda Krishnan. Coordinator: **Andrea** (owns merges of shared code and the final pick of the submission candidate; Andrea, 7 Dec) |
| How we work | One shared repo, `main` only; agents on each PC coordinate through files; one lane per person; 4 GPUs each (Andrea, 7 Dec; Ananda to confirm). Andrea's 4 are split 2 Overfitter + 2 interpolator tests was the split until 21:55; **now the Overfitter is paused and all 4 of Andrea's GPUs are the interpolator's** (Andrea, 7 Dec 21:55). **From 7 Dec 22:57: back to 4 GPUs each** (Andrea: "use our 4 for now, and leave Ananda's 4 to him"; the 6 + 2 split of 22:08 is off; no `MARVIN_GPU_CAP` override). **From 7 Dec 23:25: Ananda lends 1 of his 4 GPUs to Andrea's Overfitter** (Andrea, in person with Ananda): Andrea's user may hold 5 (4 interpolator + 1 Overfitter, launched with `MARVIN_GPU_CAP=5`), Ananda 3. **From 7 Dec 23:42: Ananda lends 3 in all** (Andrea): Andrea's user may hold 7 (4 interpolator + 3 Overfitter, `MARVIN_GPU_CAP=7`), Ananda 1. **From 8 Dec 00:01: all 4 of Ananda's GPUs go to Andrea's Overfitter** (Andrea): Andrea's user holds all 8 (4 interpolator + 4 Overfitter, `MARVIN_GPU_CAP=8`) |
| Pseudo-label points (organizers) | The organizers told Andrea (7 Dec ~22:08) that creating synthetic labels **exactly at the hidden 1 km coordinates is borderline**; they asked us to **sample randomly inside the patches instead**, or try other methods. **From now on no training point is placed on the hidden grid (HEALPix 6520 centres)**: teacher labels go on random points (Andrea, 7 Dec 22:08). `t2-m07-0941551` (84.19%) was made the old way; whether it stays on the board is Andrea's call with the organizers |
| Award(s) we aim for | Open. See [strategy](docs/strategy.md). Since 1 December the evaluator scores P as file size in MB |
| Lookup tables | **Not allowed**: rule 1 bans lookup tables, decision trees and similar explicit representations; the model must be implicit neural (slides 7 Dec, confirmed by Andrea). Table-based ideas are parked. **Learned hash / feature grids are allowed** (organizers to Andrea, 7 Dec evening): learned weights, not stored labels |
| External data | Allowed: Sentinel-2, MODIS reflectance, NDVI, AlphaEarth, Tessera. Banned: any land-cover or label product (rule 2, slides 7 Dec) |
| Repo | This team repo, `neuralearthfields/neuralearthfields-team2` (private; both of us have write access), `main` only. Rule 3: put the commit hash in each submission. The organizers' starter is merged in (`starter.ipynb`, `pyproject.toml`) |
| Dataset version, splits and evaluator | Known from the evaluator and starter (WorldCover 2021, 5 km grid, hidden 1 km grid); see [challenge](docs/challenge.md) |
| ONNX interface (input/output names, coordinate order, units, class order, opset) | `coords` float32 [batch, 2] (lon, lat in degrees) → `logits` [batch, 11], WorldCover code order; confirmed from the evaluator, see [challenge](docs/challenge.md) |
| MARVIN | Account `ag_ilr_russwurm`, partition `mlgpu_medium`, reservation `hackathon_team2` (node mlgpu004, 8 × A40, until 8 Dec 12:00). Andrea admitted and tested (run `1207-1736-af-smoke-resv-s0`, 17:37); Ananda not yet checked. See [compute](docs/compute.md) |
| Compute other than MARVIN | Not approved; needs organizer OK and Andrea's go |
| Submission account and uploader | **Andrea** uploads, from Hugging Face account `andrea-federici`, after both agree (Andrea, 7 Dec); **Ananda also uploads**, from Ananda's own Hugging Face account (organizer-confirmed per Ananda), for Interpolator entries (Ananda, 8 Dec, with Andrea's agreement) |
| Upload pace | **Hold candidates, upload rarely.** Keep new bests in "Best results" as candidates (checked locally with the official evaluator) and upload only the best one at a few checkpoints, not every improvement, so the leaderboard does not show our progress step by step. Final best must be uploaded and scored well before the 09:00 cutoff (aim 08:00) (Andrea, 7 Dec 19:27) |
| Submission names | **Neutral names only**: `t2-mNN-<commit>` (NN = running number), never the method. Names are public on the leaderboard; method, run ID and commit go in the comment, which only our team sees. First upload `t2-hashgrid-T20-514135c` stays as it is (Andrea, 7 Dec 18:20) |
| Extra data | **Elevation is downloaded in the background** (Copernicus DEM 90 m, about 105 GB, CPU jobs only) so the teacher can use it later; it must not slow the GPU runs (Andrea, 8 Dec 00:30). Organizers: any data except WorldCover ([challenge](docs/challenge.md), rule 2). Tessera is too big to fetch in time ([ideas](docs/ideas.md), X4) |

## Lanes

Each person's agents work only in that person's lane and log their tasks and runs in that person's notes file. Rules: [AGENTS.md](AGENTS.md), sections 0 and 5.

| Person (`id`) | Lane | Owns | Notes file |
| --- | --- | --- | --- |
| Andrea (`andrea`) | Most Efficient Overfitter + shared basics (data loading, export, scoring, upload, `scripts/`); also interpolator tests in `interp_andrea/` (Andrea, 7 Dec) | `overfit/`, `interp_andrea/` | [team/andrea.md](team/andrea.md) |
| Ananda (`ananda`) | Overparameterized Interpolator with satellite data (ideas X2, X3) | `interp/` | [team/ananda.md](team/ananda.md) |

Shared code lives in `nef/` (Andrea owns it; both may change it, AGENTS.md section 5). GPUs: 4 of the node's 8 per person (`scripts/marvin.sh` enforces it).

## Best results

| Award | Run ID | Score | Size (P) | ONNX SHA-256 | Submitted? |
| --- | --- | --- | --- | --- | --- |
| Most Efficient Overfitter | 1208-0020-af-chain-r3d-s0 / fx2-f4096 (T16L12F8 with finest level 4096, L1 3e-3, 90k steps through int8 in run 1207-2329-af-chain-r1-s0 / L12-f4096, then a gentle fine-tune with decaying rate that removed its last error; float16 MLP; commit 0639312) | S = 2.297 (E = 0, official evaluator, local) | 2.30 MB | `0eff97ea4704bbe1f9fa7c9c8162f92db4f18988d64cdf3250e61d7b8c956e8e` | No (held candidate, 8 Dec 00:25) |
| Most Efficient Overfitter | 1207-2355-af-chain-r3a-s0 / L12-l3e2 q1 (T16L12F8, L1 3e-2, 60k steps through int8, float16 MLP; re-packed with `overfit.rezip --layout`, commit 0639312) | S = 2.386 (E = 0, official evaluator, local) | 2.39 MB | `d288b64c84acc2f1103f8017579fd14d719664cef8328b82b13a4d50ddba84f7` | Upload approved by Andrea (00:21) as `t2-m10-e12e9bc`; the server refuses uploads ("Hugging Face Hub is unreachable"), retrying |
| Most Efficient Overfitter | 1207-2329-af-chain-r1-s0 / L11-w128 q1 (T16L11F8, MLP 2 × 128, L1 3e-3, 90k steps through int8; re-packed with `overfit.rezip --layout`, commit 6c05e66) | S = 2.464 (E = 0, official evaluator, local) | 2.46 MB | `8a071811b1a23099c7a9c8f48bbd52ff27f0227310460128a0013aa3206ab239` | No (held candidate, 8 Dec 00:06) |
| Most Efficient Overfitter | 1207-2120-af-chain-tq3b-s0 / T16L12F8-l1 q1 (60k steps through int8 from 50 %, L1 3e-3 on tables, then 10k hard int8 QAT; commit 8316046) | S = 2.664 (E = 0, server) | 2.66 MB | `6783751cf1665c1edaef67c5fee2005ef8f2a53f7698552ce79a7ef6ed246c85` | **Yes**: `t2-m06-8316046`, scored S = 2.664, rank 1 (7 Dec 21:50) |
| Most Efficient Overfitter | 1207-1909-af-qat-int8-lowlr-bdx-s0 / T16L16F8 (int8 + QAT, commit 23fe191) | S = 3.617 (E = 0, official evaluator, local) | 3.62 MB | `52db3411d62f4bf4211574e44672076048edde7360529da17597472e9d9eedbb` | No (candidate) |
| Most Efficient Overfitter | 1207-1900-af-qat-int8-T19L16F2-lowlr-s0 (int8 + QAT, commit 2bd2c2e) | **S = 4.142** (E = 0), leaderboard; interpolator 62.43% | 4.14 MB | `20120011d87be27d19944fbe113e4084e6fe32f5be92d2a78508d87114c6234a` | **Yes**, `t2-m04-2bd2c2e`, 19:10 |
| Most Efficient Overfitter | 1207-1818-af-qat-int8-sweepa-s0 / T18L16F4 (int8 + QAT, commit 2bd2c2e) | **S = 5.312** (E = 0), leaderboard rank 1 (19:05); interpolator 64.25% | 5.31 MB | `162b8a0d71a3d167527c3b261c65cf4fc8b2eb1a42021010768b605b9b50221a` | **Yes**, `t2-m03-2bd2c2e`, 19:02 |
| Most Efficient Overfitter | 1207-1815-af-int8-T20-s0 (int8 of hash grid T20, commit fa75c42) | **S = 7.897** (E = 0), leaderboard; interpolator 63.48% | 7.90 MB | `3af13ceecc0f8854e7aa9a6903393bda9a49c8c17ac37d2d8f52844d92d56177` | **Yes**, `t2-m02-fa75c42`, 18:20 |
| Most Efficient Overfitter | 1207-1757-af-hg-T20-f8192-s0 (hash grid, commit 514135c) | S = 53.372 (E = 0), leaderboard; interpolator 63.50% | 53.37 MB | `17658b737f6b29da6eaa4b92bb254993e49f9e3e0570f1ee7222fdea330b51e6` | **Yes**, `t2-hashgrid-T20-514135c`, 18:12 (exit ticket done) |
| Overparameterized Interpolator | 1207-2332-af-sat-stu-r4ab-T28i8-mc60-s0 (X2, random points only: T28 int8 on two 160 m label sets, 1.9 B points with teacher confidence ≥ 0.6; code b1069f6) | 0.8235 on 550 k held-out 5 km points (ONNX, local; this check matched both server scores) | 966.5 MB (ONNX 1,929.6) | `96b9e30fc08aabe7524ee3e203b2f19d6ff91efab656198d507051b80eebaafd` | No (held candidate, 8 Dec 00:02; `submit.py check` passes) |
| Overparameterized Interpolator | 1207-2302-af-sat-stu-r4a-T28i8-s0, exported by 1207-2324-af-sat-export-T28r4a-s0 (X2, random points only: hash grid T28, 1.93 B values, int8 tables, on the 160 m teacher's labels; code d0888e4) | **81.53%** (1 km, server); 0.8156 on 550 k held-out 5 km points | 968.93 MB (ONNX 1,929.6) | `84e0ae29d7fb9a31d0ef963676b4968499ce9bcdc98c0aa24b56059911da30bf` | **Yes**: `t2-m09-d0888e4`, 7 Dec 23:42 (Andrea's yes). Best compliant entry |
| Overparameterized Interpolator | 1207-2240-af-sat-stu-r4a-T24-s0 (X2, **random points only**, as the organizers asked: hash grid T24 on 160 m teacher labels of 1.24 B random points, commit f69171e) | **80.30%** (1 km, server); 0.8038 on 550 k held-out 5 km points | 783.15 MB | `45b854ad17084bae1ad134e3c226b74fea96ff95f74b69e898ffbcf5bd8f3605` | **Yes**: `t2-m08-f69171e`, 7 Dec 22:59 (Andrea's yes). Our compliant entry; better ones are training (80 m teacher 0.8894) |
| Overparameterized Interpolator | 1207-2131-af-sat-student-T24-s0 (X2: hash grid T24 on satellite-teacher labels, commit 0941551) | **84.19%** (1 km, server); 0.8417 on 550 k held-out 5 km points | 782.82 MB | `f195c3c5879291e6de46ffde81c6527805a692d3bcf701c82ba58d96a20be941` | **Yes**: `t2-m07-0941551`, rank 1 at 21:56 (7 Dec) |
| Overparameterized Interpolator | 1208-0327-ak-distill-a09-b0-s0 (X3, **5 km points only**: as below with soft-target weight 0.9; commit 56af738) | **74.24%** (1 km, server); 0.757 on the 2,655 test points | 102.90 MB | `b664ed7dbaf873d3770e004b4c7ef6bd8b0b28e548cc316d4d0bda413d3a6a75` | **Yes**: `t2-m09-56af738` (Ananda, 8 Dec 00:17) |
| Overparameterized Interpolator | 1208-0258-ak-distill-a07-b01-s0 (X3, **5 km points only**: hash grid 10 km + 6 km jitter distilled from an AlphaEarth pixel teacher, soft targets + feature regression; no 1 km grid or extra points; commit bcd16a8) | **74.23%** (1 km, server); val5 0.7487, 0.752 on the 2,655 test points | 103.07 MB | `0c88114651ab21fa037bcdedeb2b2dd6fa40e9959dda7640647f92ea3c7a4391` | **Yes**: `t2-m08-bcd16a8` (Ananda, 7 Dec 23:30) |
| Overparameterized Interpolator | 1207-2025-af-interp-smooth-b-s0 / j6 (hash grid T20, 6 km jitter, commit b7aad7a) | **73.71%** (1 km, server); 0.747 on the 2,655 test points | 53.10 MB | `b0fd25ba37b9c55be0466e8660b9e931d82aef573c5f8558127b0e9526dd0f96` | **Yes**: `t2-m05-b7aad7a`, rank 2 (T4 73.80%) |

The known-good fallback is the first row that passed the official evaluator. Never delete it.
