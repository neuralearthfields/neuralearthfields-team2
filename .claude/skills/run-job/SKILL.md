---
name: run-job
description: Launch a training or evaluation job on MARVIN for this hackathon, watch it, fetch the results and record them. Use whenever your human asks to run, train, test or try something on the cluster or a GPU.
---

# Run a MARVIN job

Your human (named in `.me` at the repo root) never submits jobs by hand. You do all of it with `scripts/marvin.sh` (runbook: docs/compute.md). Your notes file is `team/<id>.md`, with `id` from `.me`.

1. `scripts/marvin.sh check`. If it fails, the VPN is down: follow the VPN note in `.me`, or ask your human to start it. Never handle passwords. Retry `check` once your human says it is up.
2. `git pull --rebase --autostash`. Check docs/ideas.md and **both** notes files in `team/`: has this been tried, or is the other person's agent on it? If so, stop and tell your human.
3. Claim the work in your notes file, "Now"; commit only that file and push before launching.
4. Make sure the team reservation is set: `scripts/marvin.sh reservations`; if none is saved, `scripts/marvin.sh use-reservation hackathon_team2`. You have 4 of the node's 8 GPUs: `scripts/marvin.sh team` shows what is in use. Pack small runs onto one GPU.
5. Submit: `scripts/marvin.sh submit -n <idea>-<variant>-s<seed> [-g GPUS] [-t HH:MM:SS] -- python <script> <args>`. It puts your human's initials from `.me` in front of the name. The script must write `$OUT_DIR/metrics.json`. Note the RUN_ID it prints.
6. Add the row to your notes file, "Runs", now (state: running), with commit, config, seed and job ID. Commit and push.
7. Start `scripts/marvin.sh wait <RUN_ID>` in the background (Claude: Bash `run_in_background: true`). Do not poll by hand.
8. When it ends: `scripts/marvin.sh fetch <RUN_ID>`, read `runs/<RUN_ID>/out/metrics.json`, update the run's row and the idea in docs/ideas.md. A new best goes in STATUS.md, "Best results". Commit and push.
9. If the job ran longer than about 10 minutes, notify your human (Claude: PushNotification tool, load it with ToolSearch) with the RUN_ID and the key number, or the failure cause.
