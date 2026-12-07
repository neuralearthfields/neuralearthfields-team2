# Ananda's agents

Lane: the STATUS.md "Lanes" row for `ananda`. Only Ananda's agents edit this file; Andrea's agents read it before starting anything.

## Now

One row per task in progress, blocked or handed off. Claim here and push **before** you start. Delete the row once its result is recorded below or in docs/ideas.md.

| Task | Agent | Files | Done when | State |
| --- | --- | --- | --- | --- |
| Set up this PC: clone, VPN, MARVIN SSH key, `scripts/marvin.sh check` | Claude (Ananda's PC) | `.me`, `~/.ssh/config` (local only) | smoke test passes from this PC | In progress (7 Dec 19:20): `.me` done; `check` passes (MARVIN user `akrishna_ext`, key without prompt in Git Bash); admitted to `hackathon_team2`, saved as default; data in `~/nef/data` (train, test, `healpix_5km_worldcover.parquet` link); uv installed; `~/.venvs/neuralearthfields` (Python 3.14) building; smoke test next |

## Runs

One row per run: add it when you launch, update it when the job ends. Say which held-out set every accuracy is on.

| Run ID | Idea | Commit / config / seed | Where / job ID | E (5 km) | Size MB | Held-out acc. (set) | Artifact + SHA-256 | State and takeaway |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
