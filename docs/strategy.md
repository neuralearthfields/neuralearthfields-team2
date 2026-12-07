# Strategy

Current: revised 7 December 2026 for the official rules (no lookup tables; listed remote-sensing data allowed). Not yet agreed with Ananda. Facts and rules: [challenge.md](challenge.md).

Every submission is scored for both awards, and each award ranks a team's best entry (**assumed**), so we can send different models for different awards.

## Rules that shape everything

- **The model must be an implicit neural model** (rule 1). No label tables, no correction tables, no nearest-neighbour lookup in the graph, no trees.
- **Remote-sensing data may help training** (rule 2): Sentinel-2, MODIS, NDVI, AlphaEarth, Tessera. Land-cover products may not. The ONNX still takes only coordinates.

## Most Efficient Overfitter: a small network with almost no errors

`S = MB + E²`. One error costs 1 MB, two cost 4 MB, three cost 9 MB. So E must be 0 or very close, and then file size decides. The organizers' entry has E = 0 at 16.27 MB; the starter MLP (4 MB) has E ≈ 2 M.

**Levers**
- An encoding that fits sharp borders with few parameters: multi-resolution feature grids (if hash grids count as neural, open question 1), Fourier or spherical-harmonic features, SIREN-style networks.
- Train until E = 0 on all 5,504,940 points (hard-example weighting late in training).
- Shrink the file: int8 weights with `DequantizeLinear`, prune, strip metadata, deflated ZIP. Fine-tune after quantizing so it creates no new errors.
- Watch the time limit: 600 CPU-seconds on one thread for ~6.5 M predictions.

## Overparameterized Interpolator: accuracy on unseen 1 km points

Size is free; only accuracy on 1 M held-out 1 km points counts. References: the organizers' best neural field 0.665; the starter MLP 0.640; 1-NN on 5 km points 0.690 (2,655 test points; a lookup, so only a yardstick, never a model).

**Main lever: remote-sensing data as a teacher.** AlphaEarth or Tessera embeddings (or Sentinel-2 / NDVI) exist at fine resolution everywhere. Train a classifier from embedding to WorldCover class on the 5 km points, use it to predict a dense set of extra points (pseudo-labels at 1 km or finer), then train a large coordinate network on the 5 km labels plus these pseudo-labels. The submitted ONNX is only the coordinate network. Other uses: embeddings as extra training targets, or pretraining the encoder to predict them.

Check first: data access and download time for AlphaEarth / Tessera tonight, and the CPU-time limit for a large network.

## Most Creative

Present the work as a finding: for example "how much do satellite embeddings help a coordinate-only network", or "the smallest network that memorises global land cover with zero errors". The jury rewards an original idea even if it does not win a score.

## Milestones (7–8 December, CET)

| By | Goal |
| --- | --- |
| ~19:00 Mon | **Exit ticket:** starter baseline trained, exported, checked and on the leaderboard. It is our known-good fallback |
| ~01:00 Tue | First round of ideas run; each person keeps the best one in their lane |
| 07:00 Tue | Candidates exported and checked against the fallback; slides drafted while final jobs run |
| 08:30 Tue | Final uploads done and accepted (cutoff 09:00). Presentations 10:00 |

Always keep one submittable model. Time-box each idea; if it is not ahead after its time box, write down why in [ideas.md](ideas.md) and drop it. Change one thing at a time with fixed seeds.

## Presentation (about 5 minutes, 10:00 Tue)

1. The problem and the award we aimed for.
2. Our method in one picture.
3. Score versus baseline and versus model size.
4. A map: where the model is right and wrong.
5. What did not work, and what we would try next.

