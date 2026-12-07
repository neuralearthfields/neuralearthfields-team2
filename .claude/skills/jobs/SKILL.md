---
name: jobs
description: Show the state of this hackathon's MARVIN jobs and runs, read their logs, or cancel one. Use when your human asks how jobs are going, what is running, why a run failed, or to stop a run.
---

# Job status

1. `scripts/marvin.sh check`; if it fails, see the run-job skill, step 1.
2. `scripts/marvin.sh status` lists your user's queued, running and recent jobs; `scripts/marvin.sh team` shows both teammates' jobs in the reservation. `scripts/marvin.sh logs <RUN_ID>` shows the end of a log.
3. For a failed run, read the log, name the cause in one sentence, and write it in the run's row in your notes file `team/<id>.md` (and docs/ideas.md if the idea itself failed).
4. Compare with your notes file: every job of yours should have a row; fix rows whose state is out of date. Commit and push.
5. Cancel only your human's own jobs, and only when your human asks: `scripts/marvin.sh cancel <RUN_ID>`, then mark the row "cancelled". Never cancel the other person's jobs.

Answer in a short table: RUN_ID, state, elapsed time, key metric if any.
