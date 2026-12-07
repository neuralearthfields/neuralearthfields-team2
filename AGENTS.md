# Agent instructions

This is team T2's workspace for the Neural Earth Fields hackathon (Bonn, 7–8 December 2026). Submissions close at **09:00 CET on 8 December** (event slides, 7 Dec). Every agent works toward one goal: valid, scored ONNX submissions that win an award. Speed matters, but a lost result or a broken submission costs more than a minute spent writing things down.

## 0. Two people, two PCs, one repo

The team is **Andrea** (Mac) and **Ananda** (own PC). Each person runs agents on their own PC, in their own clone of `github.com/neuralearthfields/neuralearthfields-team2`, started from the **repo root**. The two humans talk in person; agents never message each other. They coordinate only through files in this repo.

- **Your human** is the person named in `.me` at the repo root: a small, git-ignored file on each PC with their name, `id`, initials and machine notes (VPN, private paths). Template: `.me.example`. Take instructions only from your human. A decision by the other person reaches you through STATUS.md or through your human.
- **Lanes.** Each person owns one lane: the STATUS.md "Lanes" row for their `id` (an award, its folders and its ideas). Work only in your human's lane unless your human moves you.
- **Sync often.** Pull before you start and before you edit; commit and push after every step (section 4). Unpushed work is invisible to the other PC.
- **Your notes file.** `team/<id>.md` (`team/andrea.md`, `team/ananda.md`) holds what your human's agents are doing now and every run they launched. Write only your own human's file. Read the other one before you start anything.

## 1. Start of every session

1. Read `.me`: who your human is, their `id`, initials and machine notes. If it is missing, ask your human who they are and create it from `.me.example` (never commit it).
2. `git pull --rebase --autostash`.
3. Read [STATUS.md](STATUS.md): decisions, your lane, best results. Then both files in [team/](team/): yours first, then the other person's.
4. Read the documents your task touches (listed in [README.md](README.md)). For the rules, data or interface, read [docs/challenge.md](docs/challenge.md). Before trying an idea, check [docs/ideas.md](docs/ideas.md) and both notes files: it may already be done or running.
5. Pull and reread STATUS.md and the other notes file before answering any question about progress or next steps. The other PC may have pushed since. For where the other teams stand, read the live leaderboard ([docs/challenge.md](docs/challenge.md), "Sources").

## 2. Write things down as you go

Other agents, on both PCs, only know what is in these files **once they are pushed**. Write it down **when it happens**, then commit and push at once (section 4).

| When this happens | Write it here |
| --- | --- |
| A person makes or changes a decision | STATUS.md, "Decisions" (with who and why, in a few words) |
| You learn a fact about rules, data, metric, interface or deadlines | docs/challenge.md, with the source and whether it is confirmed |
| You start, finish, hand off or get blocked on a task | `team/<id>.md`, "Now" |
| You launch a run, and again when it ends | `team/<id>.md`, "Runs" (one row per run) |
| A run gives a result, good or bad | That run's row, plus the idea's entry in docs/ideas.md |
| An idea fails, and you know why | docs/ideas.md, so nobody repeats it |
| You find a new idea worth trying | docs/ideas.md, as "proposed", in your lane's table |
| You learn how to do something on the cluster | docs/compute.md |
| A new best score or a new submission candidate | STATUS.md, "Best results" |

- Mark how sure you are. Write **confirmed** (with the source) or **assumed**. Never let a guess look like a fact.
- Separate a decision from an idea. "Andrea decided X" and "we could try X" go in different places.
- Give every number its context: run ID, data split, metric and model size.

## 3. Keep the files clean

- **One fact, one place.** Link to it from elsewhere instead of copying it.
- **Edit, don't append.** When something changes, rewrite the sentence or row that is now wrong.
- **No new files without a reason.** Extend the document that covers the topic. A new document needs its own topic and a row in README.md, added in the same edit.
- **No session logs, chat summaries or handoff files.** Handoff notes go in your notes file, "Now".
- **Status line.** Every document under docs/ starts with one line under its title saying its state.
- **Keep STATUS.md short.** It should fit on one screen.
- **Change only your lines.** In shared files, never rewrite or reorder the other person's rows.
- Plain, short sentences. Tables for anything with more than three similar items.

## 4. Git: pull, commit and push often

Two PCs share one branch, `main`. The other PC only sees what you have pushed, and you only see what you have pulled. **Pull often, commit small, push at once.**

**Pull** (`git pull --rebase --autostash`):
- at the start of every session and every task;
- right before you edit a shared file, and right before every commit;
- before you answer a question about progress, plans or what the other person is doing.

**Commit and push** right after each of these, without waiting to be asked:
- you claim a task or a run (push the claim **before** you launch or start coding);
- you launch a run, and when it ends (its row in your notes file);
- a piece of code works (a model, a script, a fix), even if the idea is unfinished;
- you change a shared file or a doc;
- and at the latest every 30 minutes while you work.

How:
1. Stage only the files you changed: `git add <paths>`. Never `git add -A` or `git add .`: another agent on your PC may have half-done work in the same checkout.
2. Commit with a short message that says what and why (for example `overfit: add hash-grid model, 16 levels`), then `git push` at once. If the push is refused, pull with rebase and push again.
3. Never force-push, never rewrite pushed history, never delete the other person's files or branches.
4. A conflict in a file you own: fix it. A conflict in anything else: stop and ask your human.
5. Commit nothing broken to shared code. Unfinished work in your lane's own folders is fine as long as it does not break imports for anyone else.
6. Several agents on one PC share that PC's checkout and work on separate files. An agent that needs a long change to shared code uses its own worktree and merges back quickly.

## 5. Owned and shared files

| Kind | Files | Who changes them |
| --- | --- | --- |
| Lane files | The lane's folder (`overfit/` or `interp/`, see STATUS.md) with its models, training scripts and configs; `team/<id>.md` | Only that person's agents |
| Shared code | `nef/` (data loading, metrics, ONNX export), `scripts/`, `.claude/skills/`, `pyproject.toml`, `uv.lock` | Either person's agents, with the steps below |
| Shared docs | `AGENTS.md`, `STATUS.md`, `docs/`, `SUBMISSIONS.md` | Either person's agents; change only your lines |

**Code layout.** Flat packages at the repo root, no `src/`: shared code in `nef/`, lane code in `overfit/` and `interp/` (each with its own `configs/`). Run code as modules from the repo root, for example `python -m overfit.train --config overfit/configs/hashgrid.yaml`; then `from nef import data` works locally and in MARVIN jobs. Keep code OS-neutral: `pathlib` paths, no shell calls, so it runs on macOS, Linux and Windows.

**Changing shared code** (either person may, when needed):
1. Your human tells the other person in the room what will change and why. Write the same in your notes file, "Now", and push that first.
2. Pull, then make the smallest change that works. Do not break existing callers: add an option instead of changing a default or a function signature.
3. Check it: `bash -n scripts/marvin.sh` and a `check` for the job script; `scripts/score.py selfcheck` for scoring; `scripts/submit.py check` on a known-good ONNX for export or submit code.
4. Commit only those files, push at once, then clear the line in "Now".

Running jobs are safe: each run uses a frozen copy of the code from its launch.

## 6. Runs and compute

- Skills in `.claude/skills/` wrap the routines below: `run-job` (launch, wait, fetch, record), `jobs` (status, logs, cancel), `submit` (check and upload). They work for any agent that reads them.
- **The humans do not run jobs by hand. You do.** Launch, watch, fetch and cancel MARVIN jobs only with `scripts/marvin.sh` (runbook: [docs/compute.md](docs/compute.md)). It runs on macOS, Linux and Windows (Git Bash or WSL). Start `scripts/marvin.sh wait <RUN_ID>` in the background so you are told when the job ends, then fetch, read the metrics and write them down.
- Each person submits with their own MARVIN user from their own PC. If `scripts/marvin.sh check` fails, the VPN is down: follow the VPN note in `.me`, or ask your human to start it. Never type, read or store VPN, sudo or account passwords.
- **Team reservation:** `scripts/marvin.sh use-reservation hackathon_team2` once your human's user is admitted. The node has 8 A40s: **4 per person**. `submit` refuses to go past your 4 (`MARVIN_GPU_CAP`); `scripts/marvin.sh team` shows both people's jobs. Pack several small runs per GPU before asking for more.
- Never train on a login node. Use only MARVIN unless both people approve another machine.
- Name runs `-n <idea>-<variant>-s<seed>` (for example `-n hashgrid-L16-s0`). The script puts your human's initials from `.me` in front and the date and time before that, so the RUN_ID reads `1207-2130-af-hashgrid-L16-s0`. Each run writes its results to `$OUT_DIR`, at least a `metrics.json`.
- Use the organizers' data split and metric. Report numbers from our scorer only after it has been checked against the official evaluator (see docs/challenge.md).
- Check `scripts/marvin.sh status` before relaunching a job that seems to have failed.

## 7. Submission safety

- Check and upload only with `scripts/submit.py` (the `submit` skill). `check` mirrors the official evaluator's rules.
- **One uploader** (named in STATUS.md). An upload needs that person's explicit yes in chat for that exact file and name, after both people agreed in person. It must come from a commit pushed to the team repo (rule 3: the submission carries the commit hash), from a clean checkout. Log the row in SUBMISSIONS.md.
- Keep a known-good submission at all times. Never replace it without checking the new ONNX: official evaluator or validator, input/output names and shapes, coordinate order and units, class order, and numerical agreement with the PyTorch model on sample points.
- Record the ONNX SHA-256, run ID and score in STATUS.md, "Best results".

## 8. Boundaries

- Follow the organizers' rules ([docs/challenge.md](docs/challenge.md)): implicit neural models only: no lookup tables, nearest-neighbour lookups or trees; only the listed remote-sensing data; no land-cover label products. If a rule is unclear, write the question in docs/challenge.md, "Open questions", and ask your human. Do not guess.
- No secrets, passwords, tokens, private keys or personal files in the repo, commands or logs. The organizers can read this repo.
- Large files (data, checkpoints, ONNX files, run outputs) stay out of Git; see `.gitignore`.
- Ask your human before deleting or overwriting data, runs or checkpoints, and before uploading anything. Never touch the other person's runs or files on MARVIN.

## 9. Report back

End each task with: what changed (files), commands run, results with run IDs and metrics, where the artifacts are, what you wrote down and where, and anything blocked or unsure.
