# Background knowledge

Current: condensed from a literature pass on 2 December 2026, trimmed to what the rules allow (7 Dec). **[F]** = stated in the cited source; **[S]** = our reading.

## Reading list (organizers' picks)

- **Rußwurm et al., ICLR 2024, spherical harmonics + SIREN** ([arXiv 2310.06743](https://arxiv.org/abs/2310.06743)). [F] Encode (lon, lat) with spherical harmonics up to degree L, then a small SIREN; no artifacts at the poles. Finest detail of the linear part ≈ 180° / (2L). [S] A good smooth global prior; 5 km detail needs much more.
- **Belkin, "Fit without fear", 2021** ([arXiv 2105.14368](https://arxiv.org/abs/2105.14368)) and **Haas et al., "Mind the spikes", NeurIPS 2023** ([arXiv 2305.14077](https://arxiv.org/abs/2305.14077)). [F] Models that fit every training point can still generalize; in low dimension this needs a smooth part plus narrow spikes at the training points. [S] For the Interpolator: a network with a smooth low-frequency part and a high-frequency part that fits the 5 km labels.
- **Klemmer et al., "Earth Embeddings", IEEE GRSM 2026** ([IEEE 11636001](https://ieeexplore.ieee.org/document/11636001)). [F] Two families: gridded embedding products (AlphaEarth, TESSERA) and location encoders queried by coordinates. [S] Rule 2 lets us use the first to train the second.

## Location encoders

| Encoder | What it is [F] | For a 5 km categorical map [S] |
| --- | --- | --- |
| Wrap (starter) | sin/cos of lon and lat, then an MLP | Smooth; needs a huge net for detail. Starter: 1 M params, 64% accuracy |
| Space2Vec / Sphere2Vec | Multi-scale sinusoids | Better, but needs many scales to reach 0.05° |
| Spherical harmonics (SatCLIP) | L² basis functions | Best smooth global basis; impractical beyond L ≈ 100 |
| Random Fourier features (GeoCLIP) | cos/sin of random projections | High frequency memorizes but interpolates noisily |
| SIREN | sin activations | Unstable at sharp class borders; fragile under quantization |
| Multi-resolution feature grids (Instant-NGP) | Learned feature grids at several scales, interpolated, tiny MLP | Reaches 5 km detail at moderate size. **Ask the organizers whether it counts as neural** (open question 1) |

[F] Instant-NGP defaults: 16 levels, 2 features per entry, 2^14–2^24 entries per level, MLP 2 × 64. [S] A 2D grid with longitude wrap is simpler than a 3D hash on the sphere. Compact variants: TensoRF / K-Planes (low-rank), Variable Bitrate Neural Fields (vector-quantized).

## Small models with zero errors (Overfitter)

- [F] A network stores at most about 2 bits per parameter when memorizing (Collins et al. 2017). [S] Float32 weights waste most of their bytes: quantize.
- [S] Cross-entropy keeps pushing points that are already right. To reach E = 0, switch late to a margin loss or reweight low-margin and wrong points.
- [S] Pruning shrinks the file only if whole neurons or levels go.
- [F] Weight-only int8 is near-lossless; int4 feature grids hurt. Use standard `DequantizeLinear`, not `com.microsoft` ops (the evaluator rejects them).
- [S] Every argmax flip after quantization is an error: recount E with onnxruntime after any change.

## ONNX pitfalls

- Standard domain only. Opset 18 is a safe default.
- `Cast(float → int)` truncates toward zero: use `Floor` first (negative longitudes). Clamp indices before `Gather`.
- The dynamo exporter can fold computed buffers into large initializers: inspect initializer sizes after every export.
- Parity check onnxruntime CPU vs PyTorch on all 5.5 M points, float32 inputs, batch sizes 1, 7 and 8,192.
- Above ~1.8 GB use the external `.data` file inside the ZIP (2 GiB protobuf limit).
- Time the model on 1 CPU thread: about 600 CPU-seconds for ~6.5 M predictions (~90 µs each).
