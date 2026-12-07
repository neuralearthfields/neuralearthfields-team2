# Submissions

Every competition upload, logged against the Git commit that produced it (an organizer requirement: winners must be reproducible). `scripts/submit.py upload` appends the row; fill in the result once it is scored. Upload only after both teammates agreed and the uploader approved that exact submission in chat. For each candidate, keep the exact train, export and evaluation commands, the evaluator version and the ONNX SHA-256 in the run's row in `team/<id>.md`; keep credentials out of recorded commands.

| When (CET) | Name | Commit | File | Size MB | SHA-256 (start) | Result |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-07 18:12 | t2-hashgrid-T20-514135c | 85315736ff | submission.zip | 53.372485 | 17658b737f6b29da | **Scored**: S = 53.372 (E = 0), interpolator 63.50% (1 km). Model from run 1207-1757-af-hg-T20-f8192-s0, code commit 514135c. Exit ticket done |
| 2026-12-07 18:20 | t2-m02-fa75c42 | 463d7b75b8 | submission.zip | 7.897295 | 3af13ceecc0f8854 | **Scored**: S = 7.897 (E = 0), interpolator 63.48% (1 km). int8 PTQ of hash grid T20, run 1207-1815-af-int8-T20-s0, code commit fa75c42 |
| 2026-12-07 19:02 | t2-m03-2bd2c2e | d0d066f1f3 | submission.zip | 5.311554 | 162b8a0d71a3d167 | **Scored**: S = 5.312 (E = 0), interpolator 64.25% (1 km). **Rank 1 Overfitter** at 19:05. int8 + QAT hash grid T18L16F4, run 1207-1818-af-qat-int8-sweepa-s0/T18L16F4, code commit 2bd2c2e |
| 2026-12-07 19:10 | t2-m04-2bd2c2e | 0f5554dbeb | submission.zip | 4.141670 | 20120011d87be27d | **Scored**: S = 4.142 (E = 0), interpolator 62.43% (1 km). int8 + low-LR QAT hash grid T19L16F2, run 1207-1900-af-qat-int8-T19L16F2-lowlr-s0, code commit 2bd2c2e |
| 2026-12-07 20:40 | t2-m05-b7aad7a | 622f60a5d0 | submission.zip | 53.098347 | b0fd25ba37b9c55b | **Scored**: interpolator **73.71%** (1 km), **rank 2** at 20:41 (T4 `precise-boi` 73.80%); Overfitter S = 1.56e12 (E = 1,250,281; our 4.142 entry still counts). Hash grid T20L16F2 trained on coordinates jittered by 6 km, run 1207-2025-af-interp-smooth-b-s0/j6, code commit b7aad7a |
