# Challenge facts

Current: official rules from the event slides (7 December 2026) added; evaluator facts read from the Space source on 2 and 7 December. Recheck the evaluator's commit history before the final upload.

**Confirmed** means read in the evaluator code, starter repo or an organizer message (source given). **Assumed** means our inference.

## Sources

- Evaluator (Space source): <https://huggingface.co/spaces/taylor-geospatial/neural-earth-fields-competition/tree/main>, files `evaluator.py`, `submission.py`, `worker.py`, `leaderboards.py`. Latest revision on 7 Dec 10:20: `9b22829e` (6 Dec 23:44 UTC), pinned in `scripts/score.py`. Its CLI is `python evaluator.py MODEL GRID_5KM GRID_1KM`; with the 2,655-point test file as GRID_1KM it scores every test point (**confirmed**, code read).
- Live endpoints: `https://taylor-geospatial-neural-earth-fields-competition.hf.space/` + `rules`, `submission_info`, `dataset_info`, `nef/leaderboards.json`.
- Starter: <https://github.com/neuralearthfields/neuralearthfields-starter> (one commit, 17 November 2026; uv, torch 2.14, Lightning).
- Event slides, 7 Dec 12:00 (60 pages, `20261207_Hackathon.pdf`, shared by the organizers; not in this repo). The official rules (slide 27). Cited below as "slides 7 Dec".
- Online kickoff slides, 26 Nov (shared by the organizers; not in this repo). Partly out of date (see "P" below).
- **Leaderboard** (all teams, both awards) and submission site: <https://huggingface.co/spaces/taylor-geospatial/neural-earth-fields-competition> (slides 7 Dec, slide 25). Agents read it as JSON, no login needed: `curl -s https://taylor-geospatial-neural-earth-fields-competition.hf.space/nef/leaderboards.json` gives `points` (every scored entry: team, name, size_mb, errors, efficiency, interpolator, `submitted` in **UTC**) and the ranked lists `efficiency` and `interpolator`. Check it before choosing what to try next; latest snapshot under "Reference numbers".

## Official rules (slides 7 Dec, slide 27, **confirmed**)

1. **Implicit neural model only.** The ONNX must map coordinates to class probabilities. **No decision trees, lookup tables or similar explicit representations.** Andrea confirmed (7 Dec): we cannot use lookup tables. No storing labels or corrections in a table and reading them by index, no nearest-neighbour lookups.
2. **Extra remote-sensing data is allowed:** Sentinel-2 and MODIS reflectance, NDVI, AlphaEarth Foundations embeddings, Tessera embeddings. **External land-cover maps and similar label products are prohibited** (so WorldCover itself, at any resolution, is out). **Organizers to Andrea, in person (reported by Andrea, 8 Dec ~00:22):** any data may be used as long as it is not WorldCover data. So data outside the list (for example elevation) is allowed. Not asked: whether other land-cover maps (Dynamic World, MODIS land cover, …) count as allowed; until Andrea confirms that, treat them as banned, as the slide says.
3. **Use the team's GitHub repository** (ours: `github.com/neuralearthfields/neuralearthfields-team2`, slide 24). Commit regularly and **include the commit hash in each submission**.
4. **Play fair.** Do not bend the rules or game the leaderboard.
   - **Organizers to Andrea, in person, 7 Dec ~22:08 (confirmed by Andrea):** making synthetic training labels exactly at the hidden 1 km test coordinates is "a bit borderline". They asked us to sample the synthetic points **randomly inside the patches** instead, or to try other methods. So: pseudo-labels from a satellite teacher are fine, but not placed on the test grid.

Input is coordinates only, so extra data can shape training (inputs to a teacher, extra targets, pretraining) but the submitted ONNX still takes only `coords` (**assumed** from the interface below).

## Event logistics (slides 7 Dec, **confirmed**)

| Item | Fact |
| --- | --- |
| Team | **T2**: Andrea Federici and Ananda Krishnan (Univ. Salzburg / GEOHUM; self-supervised and generative deep learning for EO, diffusion-based thermal downscaling). Source: Andrea, 7 Dec |
| Exit ticket, today | **Every team has at least one submission on the leaderboard** by the end of the Palazzo session (~19:00, 7 Dec; slide 14) |
| Submission cutoff | **09:00, Tue 8 Dec** (slide 8). Earlier docs said 10:00; 09:00 is the official one |
| Tue 8 Dec | Breakfast 06:30–09:00 (Hotel Kanzler); 09:30 keynote (Konstantin Klemmer); 10:00–11:00 group presentations; 11:30–12:00 awards. Place: Hörsaalzentrum Poppelsdorf, Hörsaal 4, Friedrich-Hirzebruch-Allee 5 (~33 min walk, 7 min taxi from IMPULSE) |
| Tonight | Talks 15:30–17:15 (Klemmer, Francis, Gao, Rao), open exchange and technical setup 17:15–18:00, dinner 18:00, walk back ~19:00, coding night at IMPULSE Haus 20:00–08:00 (pizza 23:30) |
| Compute | One A40 node per team; every job uses `--account=ag_ilr_russwurm --partition=mlgpu_medium --reservation=hackathon_team2` (slides 33–34). See [compute.md](compute.md) |
| Mentors | Konstantin Klemmer (spatial representation learning, neural fields), Alistair Francis (compact representations, compression), Kyle Gao (implicit neural representations), Arjun Rao (Fourier features). Infrastructure: Isaac Corley (Taylor Geospatial) |
| NEF-MARVIN tool | Experimental, may have bugs; fall back to SSH and Slurm (slide 35) |

## Task

Input longitude and latitude; output a score for each of 11 land-cover classes. Submit one ONNX model; the same file is scored for both awards. **Confirmed** (evaluator).

## Data

| Item | Fact | Source |
| --- | --- | --- |
| Product | ESA WorldCover 10 m, 2021, v200, sampled at HEALPix points (point samples, not majority votes) | Starter README, `/dataset_info` |
| Classes (logit order) | 0:10 Tree, 1:20 Shrub, 2:30 Grass, 3:40 Crop, 4:50 Built-up, 5:60 Bare, 6:70 Snow/ice, 7:80 Water, 8:90 Wetland, 9:95 Mangrove, 10:100 Moss/lichen | `CLASS_CODES`, evaluator.py |
| 5 km grid | 5,504,940 land points, `healpix_5km_worldcover.parquet` (34 MB), public via Google Drive ID `1cJYy7f52VWs19yz3fgNGJWWvh5hzZgb_`. Columns `worldcover`, `geometry` (x = lon, y = lat, float64) | starter.ipynb |
| 1 km grid | 137.6 M land points, **not public**. Interpolator score uses a fixed sample of 1,000,000 points (`default_rng(0)`), excluding points that coincide with the 5 km grid | evaluator.py |
| Grid geometry | The 5 km points are exactly the pixel centres of **HEALPix nside 1304** (offset 0.0 m for all 5,504,940; latitudes 59.5° S to 82.7° N). **Confirmed**. The 1 km grid is nside 6520 (5 × 1304: 25 × as many points, and each 5 km centre is also a 1 km centre, which is why the evaluator drops coinciding points). **Confirmed by score** (7 Dec 21:56): a model trained only on nside-6520 centres scored 84.19% on the server, equal to its 0.8417 on held-out grid points, against ~0.78 on off-grid points. The 2,655 test points are *not* on that grid (median 497 m from a centre) | Local check with healpy, 7 Dec 20:45 (Andrea's agent) |
| Small test file | `worldcover_test.parquet`, 2,655 held-out points, Drive ID `1IwcpjBHjRiXJq0ennAErxP5hMbNk8wT-` | starter.ipynb |
| Ocean | No ocean points in either grid. Inland water is class 80 | evaluator, starter plot |

## ONNX interface (enforced by `load_model` and `predict`)

- One input named `coords`, `float32`, shape `[batch, 2]` with a static 2, order **(lon, lat) in degrees**. The evaluator casts the float64 parquet coordinates to float32 first: train and test on float32 coordinates.
- One output named `logits`, `float32`, shape `[batch, 11]` with a static 11. Must be finite. Prediction is the argmax; ties go to the lowest index.
- Standard ONNX domain only. Rejected: custom domains (including `com.microsoft`, so neuralftw's `MatMulNBits` quantization fails), local functions, training graphs, sparse initializers. Must pass `onnx.checker.check_model`.
- Runs on onnxruntime **1.22.0**, CPU, **1 thread** by default, batches of 8,192. Opset not pinned (starter uses `torch.onnx.export(dynamo=True)`).
- Upload `.onnx` (≤ 2 GiB), or a ZIP holding `model.onnx` plus at most one `*.data` file at the root, stored or deflated (≤ 4 GiB, both for the ZIP file and for its unpacked contents; `submission.unpack`). **Confirmed on the server:** T1's `genau-2`, a 3,892.9 MB ZIP, was scored (leaderboard, 8 Dec 03:29 CET).
- Limits (staging defaults): 600 CPU-seconds and 16 GiB address space for about 6.5 M predictions. **A slow model fails.** Measure single-thread speed before submitting.

## Scoring

| Award | Score | Notes |
| --- | --- | --- |
| Most Efficient Overfitter | `S = P + E²`, lower wins | **P = uploaded file size in MB** (bytes / 1,000,000, a deflated ZIP counts at its compressed size). E = wrong predictions on the 5,504,940 training points. One error costs as much as 1 MB. Ties go to the earlier submission |
| Overparameterized Interpolator | Accuracy on the 1 M held-out 1 km points, higher wins | "Most accurate high-resolution land cover location encoder, no size penalty" (slides 7 Dec, slide 26). The kickoff slides said it must also fit every 5 km label; the 7 Dec slides do not say so, and the leaderboard code does **not** check it (2 December) |
| Most Creative Approach | Jury | "An ambitious, original idea that may not have worked out" (slides 7 Dec) |

**P changed on 1 December 2026.** Before then, P counted stored values; the slides and the starter notebook still say so. The Space commit of 1 December switched to file size. Confirm with the organizers which definition applies at the event.

## Submissions

- Only accounts allowlisted and assigned to a team (1–2 members). Each submission has a unique name (≤ 64 characters) and must be logged against the Git commit that produced it.
- Winners give their commit; organizers retrain and expect scores "within a sensible margin". **Our training must be reproducible from the repo.**
- Cutoff: **09:00 on 8 December** (slides 7 Dec). Daily limit: **200 uploads per day** (**confirmed**: server reply to our first upload, 7 Dec 18:12, "199 submissions remaining today").
- Each submission must carry the commit hash from the team repository (rule 3).
- **Server trouble, 8 Dec from 08:02 (confirmed, our uploads):** seven uploads of a 2.2 GB ZIP between 08:02 and 08:14 were all refused after the full transfer with "Hugging Face Hub is unreachable, please try again later"; a 1.5 MB upload at 08:12 was accepted and scored, and a 2.2 GB upload at 07:19 had worked. Hugging Face's status page shows no incident. Other teams have the same trouble (Andrea, 08:14). Nothing is registered by a refused upload. Andrea paused our uploads at 08:14. With Andrea's yes, six more tries of the final 2.2 GB file between 08:28 and 08:58 were refused the same way, while our 8 MB and 14 MB uploads in that time were accepted. So from 08:02 to the cutoff the server took small files and refused large ones.
- Hugging Face account `andrea-federici` is allowlisted (**confirmed** 4 Dec). Upload, polling and score format are in `scripts/submit.py` (from the starter notebook and the Space code).

## Reference numbers

| Model | Size | E (5 km) | 5 km acc. | Held-out acc. | Source |
| --- | --- | --- | --- | --- | --- |
| Starter MLP (wrap encoding, 4→992→496→992→11, 1.0 M params) | 4.02 MB | 1,983,927 | 0.639 | 0.640 (1 km) | Leaderboard |
| Majority class | — | 3,726,802 | 0.323 | 0.333 (2,655 pts) | starter.ipynb |
| 1-nearest neighbour on 5 km points (a lookup: yardstick only, not allowed as a model) | — | 0 | 1.0 | 0.690 (2,655 pts only) | starter.ipynb |
| Vote of the 19 nearest 5 km labels (a lookup: yardstick for what labels alone can give, not allowed as a model) | — | — | — | 0.745 (2,655 pts only, ±0.9 %; 5-NN 0.725, 49-NN 0.727) | Local check, 7 Dec 19:25 (Andrea's agent) |
| Organizer test, best | 16.27 MB | 0 | 1.0 | 0.665 (1 km) | Leaderboard, 25 Nov |
| Organizer test | 8.35 MB | 2,454 | — | 0.651 (1 km) | Leaderboard |

The organizer's best entry (S = 16.27) is the score to beat for the Overfitter, if the rules stay as they are.

**Other teams, leaderboard 7 Dec 19:05 CET** (`nef/leaderboards.json`; its `submitted` times are UTC, one hour behind CET). Best entry per team:

| Team | Best Overfitter entry | Best Interpolator entry |
| --- | --- | --- |
| T2 (us) | `t2-m03-2bd2c2e`: S = 5.312, E = 0 (rank 1) | same file: 0.6425 (rank 4) |
| T4 | `smol-nn`: S = 7.433, E = 0, interp. 0.680 | `hello-there`: 0.718 (5.8 MB, E = 1.47 M) |
| T5 | — (E = 1.46 M) | `sh40-siren-v1`: **0.727** (5.9 MB; name suggests spherical harmonics L = 40 + SIREN) |
| T3 | — | `starter_spherical_harmonics_exp1`: 0.665 |
| T1, T6 | starter baseline only | 0.640 |

## Open questions for the organizers

Most important first. Get answers in writing (Slack) and write each one here with the date. Answered so far: tables (no, rule 1), external data (only the listed remote-sensing products, rule 2), cutoff (09:00, 8 Dec), hash grids (allowed, 7 Dec).

**Must ask (they change the plan)**

1. **Hash grids: answered, allowed** (**confirmed**: organizers to Andrea, in person, 7 Dec evening). A learned multi-resolution hash or feature grid (Instant-NGP style, read by interpolation + MLP) is fine: its values are learned weights. What stays banned is storing labels or corrections in a table (rule 1).
2. **Size definition.** Is P the uploaded file size in MB, with a ZIP counted at its compressed size (Space since 1 December), or stored values (slides)?
3. **Interpolator rule.** Must the Interpolator entry also get every 5 km label right (E = 0)? Is that checked?
4. **Submissions.** Answered: 200 uploads per day; the **best** entry per team counts on each board separately (leaderboard JSON flags `best_efficiency` / `best_interpolator`; after t2-m05 the board kept t2-m04 for the Overfitter, 7 Dec 20:41, confirmed).

**Should ask**

5. **External data beyond the list.** Answered for land cover: only Sentinel-2, MODIS, NDVI, AlphaEarth and Tessera are allowed; label products are banned (rule 2). Elevation and other data outside the list: allowed (organizers to Andrea, 8 Dec ~00:22, see rule 2). Still open: other land-cover maps, other pretrained encoders (for example SatCLIP, GeoCLIP).
6. **Old code and compute.** Is code or tooling written before 7 December allowed? Is personal compute allowed during the event?
7. **Limits.** Will the CPU-time limit (600 s, 1 thread) and onnxruntime 1.22 stay fixed until the deadline?
8. **Hand-over.** Cutoff answered (09:00, 8 Dec). Still open: where the commit hash goes in a submission (name field?).
