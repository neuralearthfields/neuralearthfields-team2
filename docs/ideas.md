# Ideas

Current: 7 December 2026. Only ideas allowed by the rules. Nothing has been run.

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
| O4 | Multi-resolution feature grid (hash or dense) + tiny MLP, trained to E = 0, then quantized | running | **E = 0 reached**: 2D hash grid, 16 levels × 2^20 × 2 features, MLP 2×64, 14.3 M values, 53.4 MB fp32 ZIP (run 1207-1757-af-hg-T20-f8192-s0, 9.5 min). 2^18 table: 1,361 errors. Size sweep: E = 0 also at T17L16F4 (4.75 M values) and T18L16F2 finest 16384 (4.70 M); 8 or 12 levels not enough; 4 features per entry beat 2. Main route if the organizers accept learned grids as neural (open question 1). Fine-tune after quantizing so it adds no errors |
| O7 | Grid-free network: Fourier or spherical-harmonic features, or SIREN, + MLP, trained to E = 0 | worked (fp32) | Random Fourier (1,024 freqs, scales 1–1024) + MLP 4×1024: **E = 0** at 28k steps, 5.26 M values, 19.6 MB fp32, test acc **0.690** (run 1207-1757-af-ff-n1024-w1024d4-s0). MLP 3×512: 878 k errors (cancelled). Fallback if grids are banned; int8 of MLP weights not tried yet. The safe route if learned grids are refused. Compare file size at E = 0 with O4 |
| O8 | Quantization-aware and sparse training, then a deflated ZIP | worked (int8 PTQ) | int8 grid tables (per-column scale, `DequantizeLinear`), MLP fp32: T20 model keeps E = 0 with no fine-tuning, ZIP 7.897 MB (run 1207-1815-af-int8-T20-s0; deflate shrinks 14.4 → 7.9 MB). QAT (fake-quant, straight-through) fixes small losses: T18L16F4 0 errors at **5.312 MB** after 500 steps (run 1207-1818-af-qat-int8-sweepa-s0); T19L16F2: stuck at ~40 with QAT lr 1e-4 / enc 1e-3, but **0 errors at 4.142 MB** with lr 3e-5 / enc 1e-4 after 1,500 steps (run 1207-1900-af-qat-int8-T19L16F2-lowlr-s0). Bigger, sparser tables compress better: T19L16F2 (8.0 M values) zips to 4.14 MB, T18L16F4 (8.7 M) to 5.31. **T16L16F8 (8 features per entry, 5.17 M values): 0 errors at 3.617 MB** with int8 + QAT (run 1207-1909-af-qat-int8-lowlr-bdx-s0). Fewer bits: T18L16F4 at 6 bits reaches 0 at 4.010 MB, but 2-feature grids and T17L16F4 fail at ≤ 6 bits (one max-abs scale per column rounds most entries to 0). **T16L14F8 (14 levels × 2^16 × 8): 0 errors at 3.153 MB** (run 1207-1923-af-chain-F8-s0); T15L16F16 4.079; T15L20F8 fails (17,967 before int8). **L1 1e-2 on tables shrinks the int8 ZIP ~6 %** at no error cost after QAT (T19L16F2: 4.142 → 3.875). 6 bits on F8 still far from 0. Next: L1 on F8 grids, 12–13 levels (queue running). P is the ZIP size, so zeros and low-entropy int8/int4 weights shrink the file at no cost. Pack int4 into uint8 and unpack with standard ONNX ops (check ORT 1.22) |
| O9 | First layer from fixed pseudo-random numbers computed inside the ONNX (deterministic hash of an index, not stored) | proposed | Random Fourier features cost 0 bytes; only learned layers are stored. Check it is deterministic in ORT 1.22 CPU |
| O10 | Train big to E = 0, then prune and quantize, fine-tuning until E = 0 again | proposed | Reliable path from a working model to a small one |
| O11 | Late training: weight all loss on points still wrong (hard-example mining, margin loss) | proposed | Only argmax matters; gets the last few hundred errors to 0 |
| O12 | Check single-thread ORT time on 6.5 M points before every upload | proposed | 600 CPU-s limit: a slow model fails |

## Overparameterized Interpolator (Ananda's lane): best accuracy on 1 km points

| ID | Idea | State | Evidence / notes |
| --- | --- | --- | --- |
| I3 | Large coordinate network (no size penalty): multi-resolution encoding + wide MLP, trained on all 5 km labels | proposed | Baseline. Organizers' best neural field: 0.665 |
| X2 | Embedding teacher: classifier from AlphaEarth / Tessera embeddings (or Sentinel-2, NDVI) to class, trained on the 5 km labels; its predictions on dense extra points train the coordinate network | proposed | Allowed by rule 2. Check data access and download size first. Validate with I6 |
| X3 | Embeddings as extra targets or pretraining: the coordinate network also predicts the embedding at each point | proposed | Allowed by rule 2. Cheaper than X2 if dense pseudo-labels are too slow |
| I5 | Ensemble of several coordinate networks in one ONNX | proposed | Only if time allows; watch the 600 s CPU limit |
| I7 | Random Fourier features of the unit-sphere point (1,024 frequencies, scales 1–1024) + ReLU MLP 4 × 1024 | worked (from Andrea's lane; not yet scored on 1 km) | Run 1207-1757-af-ff-n1024-w1024d4-s0 (commit 514135c): `python -m overfit.train --encoder fourier --fourier-n 1024 --width 1024 --depth 4 --steps 30000` (Adam 1e-3, batch 65,536, cosine). **Test acc 0.690 on the 2,655 test points** (our best; the hash grids give 0.61–0.65, the starter 0.641), and E = 0 on all 5 km points, 5.26 M values, 19.6 MB, 25 min on one A40. 2,655 points is noisy (±0.9 %): upload it to get the 1 km number. Next: more frequencies or scales, wider MLP, and I6 to tune the scales. Code and checkpoint: `overfit/models.py` (`Fourier`), `~/nef/runs/<RUN_ID>/out/model.pt` on Andrea's MARVIN user |
| I8 | Spherical harmonics (degree L ≈ 40) + SIREN, as in Rußwurm et al. 2024 ([knowledge](knowledge.md)) | proposed | Team T5's `sh40-siren-v1` leads the Interpolator board at **0.727** on 1 km (5.9 MB, leaderboard 7 Dec 19:05); T4 has 0.718. The name suggests this method (**assumed**). Combine with I7 (spherical harmonics for the smooth part, Fourier or grid for detail) |
| I9 | Smooth-vote targets: train the coordinate network on soft labels = distance-weighted vote of the nearby 5 km labels (Gaussian, σ ≈ 5–8 km), computed offline at unlimited random points. The vote is only a training target; the ONNX stays a plain network | proposed (Andrea's agent, 7 Dec 19:30) | Label-only ceiling measured on the 2,655 test points (±0.9 %): 1-NN 0.690, 5-NN 0.725, 13-NN 0.741, **19-NN 0.745**, 49-NN 0.727; Gaussian vote σ = 8 km 0.744. So memorizing single labels costs ~5 points (our E = 0 models: 0.62–0.64 on 1 km), and T5's 0.727 is already near what labels alone give. Expect ~0.74 (**assumed**). Use an encoding whose finest cell is ~2–5 km |
| I10 | Smoothing inside the ONNX: output the mean of the network's class probabilities at ~16 shifted coordinates (offsets of a few km) around the query. Turns an existing E = 0 model into a vote, no retraining | proposed (Andrea's agent, 7 Dec 19:30) | Test first on the 2,655 points with an existing checkpoint (minutes). CPU cost grows with the number of offsets: our hash grid needs ~11 s per pass, limit 600 s |
| I6 | Offline validation: hold out 5 km points, train on the rest, score them; also the 2,655-point test file | proposed | Ranks Interpolator ideas. Held-out 5 km points are farther from training points than the real 1 km test, so compare ideas with it, do not read it as the expected score |
