# Ideas

Current: 8 December 2026. Only ideas allowed by the rules.

One row per approach. States: **proposed**, **running**, **worked**, **failed**. Update the row in place when a run finishes (with run IDs), and write down *why* an idea failed.

**Out of bounds** (rules 1 and 2, [challenge.md](challenge.md)): lookup tables of labels or corrections, nearest-neighbour or k-NN lookups in the graph, decision trees and similar explicit representations, and any land-cover or label product as data. Do not propose them.

## Shared basics (Andrea's lane)

| ID | Idea | State | Evidence / notes |
| --- | --- | --- | --- |
| F1 | Local scorer that matches the official evaluator (float32 cast, argmax, size in MB, 1-thread CPU time) | worked | `scripts/score.py selfcheck` PASS on real data, 7 Dec 18:15 (E = 3,726,802, test acc 0.333). Needs `data/healpix_5km_worldcover.parquet` (link or copy of the train file) |
| F4 | Export helpers: int8 weights with `DequantizeLinear`, stripped metadata, deflated ZIP, ONNX-vs-PyTorch parity check | proposed | Check ORT 1.22 CPU supports each op we use |

## Most Efficient Overfitter (Andrea's lane): smallest file with E = 0

| ID | Idea | State | Evidence / notes |
| --- | --- | --- | --- |
| O4 | Multi-resolution feature grid (hash or dense) + tiny MLP, trained to E = 0, then quantized | running | **E = 0 reached**: 2D hash grid, 16 levels × 2^20 × 2 features, MLP 2×64, 14.3 M values, 53.4 MB fp32 ZIP (run 1207-1757-af-hg-T20-f8192-s0, 9.5 min). 2^18 table: 1,361 errors. Size sweep: E = 0 also at T17L16F4 (4.75 M values) and T18L16F2 finest 16384 (4.70 M); 8 or 12 levels not enough; 4 features per entry beat 2. Main route: learned grids confirmed allowed (organizers, 7 Dec). Fine-tune after quantizing so it adds no errors |
| O7 | Grid-free network: Fourier or spherical-harmonic features, or SIREN, + MLP, trained to E = 0 | worked (fp32) | Random Fourier (1,024 freqs, scales 1–1024) + MLP 4×1024: **E = 0** at 28k steps, 5.26 M values, 19.6 MB fp32, test acc **0.690** (run 1207-1757-af-ff-n1024-w1024d4-s0). MLP 3×512: 878 k errors (cancelled). Fallback if grids are banned; int8 of MLP weights not tried yet. The safe route if learned grids are refused. Compare file size at E = 0 with O4 |
| O8 | Quantization-aware and sparse training, then a deflated ZIP | worked (int8 PTQ) | int8 grid tables (per-column scale, `DequantizeLinear`), MLP fp32: T20 model keeps E = 0 with no fine-tuning, ZIP 7.897 MB (run 1207-1815-af-int8-T20-s0; deflate shrinks 14.4 → 7.9 MB). QAT (fake-quant, straight-through) fixes small losses: T18L16F4 0 errors at **5.312 MB** after 500 steps (run 1207-1818-af-qat-int8-sweepa-s0); T19L16F2: stuck at ~40 with QAT lr 1e-4 / enc 1e-3, but **0 errors at 4.142 MB** with lr 3e-5 / enc 1e-4 after 1,500 steps (run 1207-1900-af-qat-int8-T19L16F2-lowlr-s0). Bigger, sparser tables compress better: T19L16F2 (8.0 M values) zips to 4.14 MB, T18L16F4 (8.7 M) to 5.31. **T16L16F8 (8 features per entry, 5.17 M values): 0 errors at 3.617 MB** with int8 + QAT (run 1207-1909-af-qat-int8-lowlr-bdx-s0). Fewer bits: T18L16F4 at 6 bits reaches 0 at 4.010 MB, but 2-feature grids and T17L16F4 fail at ≤ 6 bits (one max-abs scale per column rounds most entries to 0). **T16L14F8 (14 levels × 2^16 × 8): 0 errors at 3.153 MB** (run 1207-1923-af-chain-F8-s0); T15L16F16 4.079; T15L20F8 fails (17,967 before int8). **L1 1e-2 on tables shrinks the int8 ZIP ~6 %** at no error cost after QAT (T19L16F2: 4.142 → 3.875). 6 bits on F8 still far from 0. Next: L1 on F8 grids, 12–13 levels (queue running). P is the ZIP size, so zeros and low-entropy int8/int4 weights shrink the file at no cost. Pack int4 into uint8 and unpack with standard ONNX ops (check ORT 1.22) |
| O9 | First layer from fixed pseudo-random numbers computed inside the ONNX (deterministic hash of an index, not stored) | proposed | Random Fourier features cost 0 bytes; only learned layers are stored. Check it is deterministic in ORT 1.22 CPU |
| O10 | Train big to E = 0, then prune and quantize, fine-tuning until E = 0 again | proposed | Reliable path from a working model to a small one |
| O11 | Late training: weight all loss on points still wrong (hard-example mining, margin loss) | running | Built 7 Dec 19:50: `--hard-frac` in `overfit.train` and `overfit.quant` (share of each batch from points that are wrong or right by a logit margin < 2). Benchmark against plain QAT: run 1207-1954-af-hardqat-s0. | Only argmax matters; gets the last few hundred errors to 0 |
| O13 | Prune grid tables: zero the smallest 20–60 % of \|w\| per table, keep them fixed at 0 (mask) during low-LR hard-point int8 QAT, so deflate compresses the zeros. Combines with `--clip-pct` | failed (on T16L14F8) | Asked by Andrea 7 Dec ~20:15 (side chat). `overfit.quant --prune-frac`. T16L14F8 pruned 20 / 40 / 60 %: 173 / 330 k / 1.23 M errors at 3.02 / 2.69 / 2.13 MB (run 1207-2014-af-qat-prune-s0). Why: T16L14F8 is at the size limit; no slack to lose weights. Might work only on a grid with slack |
| O12 | Check single-thread ORT time on 6.5 M points before every upload | proposed | 600 CPU-s limit: a slow model fails |

### Overfitter results by config (Andrea's lane; updated 7 Dec 20:15)

Every hash-grid config tried, good or bad, so nobody repeats it. Name `TxLyFz` = 2^x table entries per level, y levels, z features per entry; finest resolution 8192 cells (lat) unless noted; MLP 2 × 64; seed 0. "fp32 E" = errors after training. Quantized: tables only (MLP stays fp32), size = deflated ZIP (P). Run IDs and commands: `team/andrea.md`, "Runs". **S = P + E², so only E = 0 counts.**

| Config | Values | fp32 E | Quantized result (E, ZIP MB) | Verdict |
| --- | --- | --- | --- | --- |
| **T16L14F8** | 4.53 M | 0 | **int8 QAT: 0, 3.153** (seed 1: 0, 3.154) | **Best so far** |
| T16L16F8 + L1 1e-2 | 5.17 M | 12 | int8 QAT: 0, 3.517 | L1 −3 %; still above T16L14F8 |
| T16L16F8 | 5.17 M | 0 | int8: 0, 3.617 (seed 1: 3.613; trained past 0: 3.616); finest 16384: 0, 3.957; 7 bit: 35 (hard QAT: 9); 6 bit: 6–8 k (clip 99.9 / 99.5 + hard QAT: 86 / **1**, 3.000 / 3.125); 5 bit: 241 k | int8 works; fewer bits fail |
| T16L13F8 + L1 1e-2 | 4.17 M | 7 | int8 QAT: 6, 2.909; L1 3e-3 through int8 (60k): **0, 2.853** | L1 3e-3 + training through int8 works |
| T16L13F8 (base 8 / base 16) | 4.17 M | **0 / 0** (45k steps + hard batches) | int8 hard QAT: 46, 2.935 / **0, 3.233**; trained through int8 from 50 % (`--qat-from 0.5`): 1, 2.921 (int8 export adds 0 errors); **+10k hard int8 QAT: 0, 2.921 (best)**; seed 1: 0 straight from training, 2.924 (reproducible); **60k steps: 0, 2.911 (best)** | Base 16 compresses worse; training through int8 closes the int8 gap. 7 bit through training: 20,801 at 83 % (fails) |
| T16L14F8 + L1 1e-2 | 4.53 M | 8 | int8 QAT: 2, 3.110 | L1 costs fp32 errors at this size |
| T16L14F8 trained through int8 (`--qat-from 0.5`, 45k, hard batches) | 4.53 M | 0 | int8 export: 0, 3.163 (no QAT step) | Same size as the plain route (3.153); saves the QAT step |
| T16L14F8, 6 bit | 4.53 M | 0 | hard QAT: 75,772, 2.358; **with clipped scale** (99 / 99.5 / 99.9th pct): 241 / 306 / 1,628, 2.79 / 2.73 / 2.61 | Clipping cuts errors 50–300×; not 0 yet (30k post-training QAT: clip 98 / 99 → 62 / 128, 2.84 / 2.79 MB). 7 bit clip 99.9: E = 12, 2.994 MB. **6 bit through training** (`--qat-bits 6 --qat-clip 99`, 60k): 59 at step 54k when cancelled (clip 99.5: 182), still falling. 8 bit clip 99.9: 0 but 3.439 MB: clipping at 8 bit makes the ZIP bigger |
| T16L12F8 + L1 3e-3, trained through int8 (`--qat-from 0.5`, 60k, hard batches) | 3.90 M | 0 | int8 + 10k hard QAT: **0, 2.664 (best)**; without L1: 1 / 4 after training (seeds 0 / 1), 0 / 0 after QAT at 2.688 / 2.700 (reproducible; L1 saves ~1 %) | L1 + training through int8 reaches 0 on the smaller grid and shrinks the ZIP |
| T16L12F8 | 3.90 M | 15 (30k steps); **0 with 45k steps + hard batches** | int8: 2,660, 2.688 (from the 15-error model); from the E = 0 model: 338, 2.696; trained through int8 from 50 % (`--qat-from 0.5`): 4,040 at 80 %, gave up; from 80 %: stopped at 75 % with 10,663 (auto-stop too early, inconclusive); from 70 %, 60k steps: 1,266 at 85 %, auto-stopped | Hard batches + longer training fix fp32; training through int8 from 50 % hurts |
| T16L16F6 | 3.88 M | 92 | int8: 4,251, 2.703 | Too small |
| T15L16F16 | 5.62 M | 0 | int8 PTQ: 0, 4.079; 6 bit: 456 (plain QAT) / 485 (hard QAT), 3.065 | Bigger file than F8 |
| T15L16F16 + L1 1e-2 | 5.62 M | 1 | int8 QAT: 0, 3.815 | Works, but larger than T16L14F8 |
| T15L20F8 | 3.49 M | 17,967 | — | Fails |
| T15L16F8 | 2.81 M | 231,046 | — | Fails |
| T17L16F4 | 4.75 M | 0 | int8: 49 plain QAT, 19 hard QAT, 3.107; trained 45k past 0: 25 / 7, 3.080; 6 bit 145 k; 5 bit 536 k | At the int8 edge: never 0 |
| T17L12F4 | 3.55 M | 7,567 | — | Fails |
| T16L20F4 | 3.24 M | 49,784 | — | Fails |
| T16L16F4 | 2.59 M | 274,723 | — | Fails |
| T18L16F4 | 8.74 M | 0 | int8 QAT: 0, 5.312; 7 bit: 0, 4.651; 6 bit: 0, 4.010 | Works but larger |
| T17L16F8 | 9.50 M | 0 | int8: 0, 6.339; 6 bit: 0, 4.788 | Works but larger |
| T19L16F2 | 8.04 M | 0 | int8 QAT (low LR): 0, 4.142; 6/5/4 bit: 32 k / 316 k / 793 k (6 bit hard QAT: 38 k) | 2 features: no low bits |
| T19L16F2 + L1 1e-2 / 1e-3 | 8.04 M | 9 / 1 | int8 QAT: 0, 3.875 / 0, 3.921 | L1 −6 % ZIP when the grid has slack |
| T19L16F2 finest 16384 | 8.72 M | 0 | int8 PTQ: 0, 5.107 | Finer grid compresses worse |
| T19L16F2, MLP 2 × 128 | 8.06 M | 0 | — | Wider MLP: no gain |
| T19L12F2 | 5.94 M | 698 | — | 12 levels too few |
| T19L8F2 / T20L8F2 | 3.97 / 7.12 M | 50,992 / 0 | — | 8 levels too few |
| T20L16F2 | 14.3 M | 0 | int8 PTQ: 0, 7.897 | First upload (`t2-m02`) |
| T18L16F2 | 4.37 M | 1,361 | — | Too small |
| T18L16F2, MLP 3 × 128 | 4.40 M | 191 | — | Depth does not fix it |
| T18L16F2 finest 16384 | 4.70 M | 0 | int8: 242 plain QAT, 114 hard QAT, 2.94 | At the int8 edge |
| Fourier 1,024 freqs + MLP 4 × 1024 (no grid) | 5.26 M | 0 | not quantized, 19.6 fp32 | Fallback if grids are banned; test acc 0.690 |
| Fourier + MLP 3 × 512 | 1.58 M | 878 k (cancelled) | — | Too small |

**Lessons**
1. fp32 E = 0 needs about 4.5 M grid values at 30k plain steps; with 45k steps and hard batches (`--hard-frac 0.5`) 3.9 M is enough (T16L12F8). Below that every layout tried fails. 8 features per entry, 14–16 levels, 2^16 entries is the most efficient layout so far.
2. P is the deflated size, not the value count: F8 grids zip to ~0.7 byte per value in int8.
3. A model trained just to E = 0 near the size limit loses tens of points in int8 and QAT cannot win them all back (T17L16F4, T18L16F2 f16k): the int8 grid is too coarse there. Hard-point QAT halves the leftover errors but did not reach 0. Training past E = 0 helps little.
4. QAT learning rate: 3e-5 (MLP) / 1e-4 (grid). 1e-4 / 1e-3 is too noisy.
5. 6 bits or fewer only work for grids far above the size limit, and then the file is not smaller than int8 of a smaller grid.
6. L1 on tables shrinks the int8 ZIP ~6 % but costs fp32 errors unless the grid has slack.
8. Models that only just reach fp32 E = 0 lose 40–300 points in int8, and post-training QAT does not recover them, even for 30k steps (T16L13F8: 61, T16L12F8: 311; run 1207-2032-af-qat-long-s1). **Training through int8 from 50 % of steps fixes it**: T16L13F8 reaches 0 in the int8 file at 2.911 MB (runs 1207-2022-af-chain-trainqat-s0, 1207-2035-af-chain-tq2-s0). Use `--qat-from 0.5` for every new grid.
7. Errors fall late under the cosine schedule (T16L12F8: 13 k at 60 %, 106 at 80 %, 15 at the end). Auto-stop checks must come at ≥ 80 % of steps; at 60 % they kill good runs (run 1207-2002-af-chain-small-hard-s0).

## Overparameterized Interpolator (Ananda's lane): best accuracy on 1 km points

| ID | Idea | State | Evidence / notes |
| --- | --- | --- | --- |
| I3 | Large coordinate network (no size penalty): multi-resolution encoding + wide MLP, trained on all 5 km labels | running | B1 port (`interp/b1_hash.py`: 3D hash grid on the sphere, 12 levels 2000 -> 5 km, 2^20 x 4, ResMLP 256 x 3) memorises within ~2k steps and interpolates worse as it does: val5 0.657 at step 500, test 0.683-0.690 (run 1208-0009-ak-b1hash-T20-s0). **A coarser finest level is the lever**: finest 10 / 20 / 40 km give val5 0.694 / 0.714 / **0.719**, test 0.723 / 0.737 / **0.737** (2,655 pts), and at 40 km the curve is flat (no memorising). Bigger grids (more features, larger table, finer levels) only add memorising capacity. Select on val5 alone (the 'fit >= 99 %' rule costs ~2 pts). Runs 1208-0059-ak-b1opt-*, 1208-0107-ak-b1opt-* (Ananda) |
| X2 | Embedding teacher: classifier from AlphaEarth / Tessera embeddings (or Sentinel-2, NDVI) to class, trained on the 5 km labels; its predictions on dense extra points train the coordinate network | **worked: 84.19% on the server** (`t2-m07-0941551`, 7 Dec 21:56); improving it (Andrea's agent) | Allowed by rule 2. **Data access confirmed** (7 Dec 20:55): AlphaEarth 2021 is public at `source.coop/tge-labs/aef` (the organizers' lab; no account): 33,281 COGs, 64 int8 bands at 10 m, with mean overviews (320 m, 640 m, …). One file's 640 m level reads in 2–5 s; MARVIN's login node reaches the host at 22 MB/s. **Teacher result (7 Dec 21:27, run 1207-2120-af-sat-teacher-full-s0): 0.8417 on 550 k held-out 5 km points**, 0.841 on the 2,655 test points, against 0.745 for labels alone. Embeddings at 320 m; 960 m gives 0.821, so finer data should add more. Plan: `interp_andrea/sat_fetch.py` → teacher on the 5.5 M labels → held-out accuracy → pseudo-labels on the 1 km grid (HEALPix 6520, see challenge.md) → big hash-grid student. **Student (run 1207-2131-af-sat-student-T24-s0)**: hash grid T24 on 150.6 M teacher labels, 0.8417 held-out, same as the teacher; T23 gives 0.838, T22 0.821. Teacher MLP is saturated at 0.842–0.845 on 320 m inputs (dropout, width, depth, seeds all equal); **Failed add-ons (7 Dec 22:00)**: averaging 4 teacher seeds +0.001 (run 1207-2149-af-sat-teacher-seeds2-s0); label-vote priors as extra teacher inputs −0.001 (run 1207-2154-af-sat-teacher-prior-s0); training noise on student coordinates lowers on-grid accuracy. Next: 160 m and 80 m inputs, extra years |
| X3 | Embeddings as extra targets or pretraining: the coordinate network also predicts the embedding at each point | proposed | Allowed by rule 2. Cheaper than X2 if dense pseudo-labels are too slow |
| I5 | Ensemble of several coordinate networks in one ONNX | dropped (label-only) | `interp/ensemble.py` (greedy selection on val5 under a CPU budget) is ready but was not run: label-only models stop at ~0.726 val5 / 73.5–73.7 % on 1 km (hash 10 km + 6 km jitter, 3 seeds within 0.0004; B4 Fourier + jitter 0.724), far below X2 (84.19 %). Stopped 8 Dec ~02:30 local by Ananda |
| I7 | Random Fourier features of the unit-sphere point (1,024 frequencies, scales 1–1024) + ReLU MLP 4 × 1024 | worked (from Andrea's lane; not yet scored on 1 km) | Run 1207-1757-af-ff-n1024-w1024d4-s0 (commit 514135c): `python -m overfit.train --encoder fourier --fourier-n 1024 --width 1024 --depth 4 --steps 30000` (Adam 1e-3, batch 65,536, cosine). **Test acc 0.690 on the 2,655 test points** (our best; the hash grids give 0.61–0.65, the starter 0.641), and E = 0 on all 5 km points, 5.26 M values, 19.6 MB, 25 min on one A40. 2,655 points is noisy (±0.9 %): upload it to get the 1 km number. Next: more frequencies or scales, wider MLP, and I6 to tune the scales. Code and checkpoint: `overfit/models.py` (`Fourier`), `~/nef/runs/<RUN_ID>/out/model.pt` on Andrea's MARVIN user |
| I8 | Spherical harmonics (degree L ≈ 40) + SIREN, as in Rußwurm et al. 2024 ([knowledge](knowledge.md)) | proposed | Team T5's `sh40-siren-v1` leads the Interpolator board at **0.727** on 1 km (5.9 MB, leaderboard 7 Dec 19:05); T4 has 0.718. The name suggests this method (**assumed**). Combine with I7 (spherical harmonics for the smooth part, Fourier or grid for detail) |
| I9 | Smooth-vote targets: train the coordinate network on soft labels = distance-weighted vote of the nearby 5 km labels (Gaussian, σ ≈ 5–8 km), computed offline at unlimited random points. The vote is only a training target; the ONNX stays a plain network | worked (runs 1207-2021-af-interp-smooth-a-s0, 1207-2025-af-interp-smooth-b-s0) | **Done without a neighbour search**: `interp_andrea/smooth.py --jitter-km S` moves each training point by Gaussian noise (std S km) every batch, so the network learns the Gaussian vote. Hash grid T20, test 2,655 pts: 2 km 0.706, 3 km 0.730, 5 km 0.740, **6 km 0.747**, 8 km 0.742, 10 km 0.736; bigger tables, a wider MLP or another seed change nothing beyond noise. **1 km board: 6 km model = 0.7371** (`t2-m05-b7aad7a`). T4 (0.7380) and T1 (0.7343) sit at the same ceiling, so labels alone will not separate the teams: go to X2. Label-only ceiling measured on the 2,655 test points (±0.9 %): 1-NN 0.690, 5-NN 0.725, 13-NN 0.741, **19-NN 0.745**, 49-NN 0.727; Gaussian vote σ = 8 km 0.744. So memorizing single labels costs ~5 points (our E = 0 models: 0.62–0.64 on 1 km), and T5's 0.727 is already near what labels alone give. Expect ~0.74 (**assumed**). Use an encoding whose finest cell is ~2–5 km |
| I10 | Smoothing inside the ONNX: output the mean of the network's class probabilities at ~16 shifted coordinates (offsets of a few km) around the query. Turns an existing E = 0 model into a vote, no retraining | failed (run 1207-2021-af-interp-smooth-a-s0) | Works, but less than I9: Fourier E = 0 model 0.690 → 0.72, hash grid 0.638 → 0.70 (16–32 points, std 3–5 km), against 0.74 for I9. A memorizing model is too noisy between its training points for averaging to repair. Dropped. CPU cost grows with the number of offsets: our hash grid needs ~11 s per pass, limit 600 s |
| I6 | Offline validation: hold out 5 km points, train on the rest, score them; also the 2,655-point test file | proposed | Ranks Interpolator ideas. Held-out 5 km points are farther from training points than the real 1 km test, so compare ideas with it, do not read it as the expected score |
