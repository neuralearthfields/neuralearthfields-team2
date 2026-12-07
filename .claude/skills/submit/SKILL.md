---
name: submit
description: Check an ONNX model against the official competition rules and, only with the uploader's explicit approval, upload it to the Neural Earth Fields competition and record the score. Use when your human asks to validate, check, submit or upload a model, or asks for our leaderboard scores.
---

# Check and submit an ONNX model

Uploads are scored publicly and may be limited. Only the uploader named in STATUS.md uploads, after both teammates agreed. Never upload without the uploader's explicit "yes" in chat for this exact file and name. Anyone may run `check`.

1. Check: `uv run python scripts/submit.py check <file.onnx|file.zip>`. It mirrors the official evaluator's checks and prints size (P in MB), SHA-256, stored values and a CPU time estimate. Fix any FAIL first. A CPU warning means the server may time out.
2. Also confirm, from the run's own outputs, that the ONNX matches the PyTorch model on sample points, and note E and held-out accuracy from our own scoring.
3. Commit all code and configs and **push** them to the team repo: the submission carries the commit hash (rule 3). `git status` must be clean; the script refuses otherwise. If other agents' work makes this checkout dirty, upload from a clean worktree at the pushed commit.
4. Ask your human (the uploader) in one message: file, name (at most 64 characters; **neutral**: `t2-mNN-<commit>`, never the method, because names are public on the leaderboard: STATUS.md, "Submission names"), commit hash, size, SHA-256 start, our expected E and accuracy, and which award it targets. Wait for a clear yes.
5. Upload: `uv run python scripts/submit.py upload <file> --name "<name>" --confirm "<name>" [--comment "..."]`. Put the method, run ID and commit hash in `--comment` (only our team sees it); the name stays neutral. The commit hash also goes in the name until the organizers say where it belongs (docs/challenge.md, open question 8). Run it in the background; it waits for the score (up to 30 minutes).
6. Put the result in the new SUBMISSIONS.md row, and in STATUS.md "Best results" if it is a new best. Commit and push. Notify your human with the score if they are not watching.

`uv run python scripts/submit.py scores` lists all our scored submissions. For all teams' scores, read the public leaderboard JSON (link and fields: docs/challenge.md, "Sources"). If the script says there is no token, ask your human to run `uv run hf auth login` once.
