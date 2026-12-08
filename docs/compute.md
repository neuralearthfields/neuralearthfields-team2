# Compute

Current: `scripts/marvin.sh` tested on macOS and Linux on 7 December 2026 (runs `1207-1734-af-portable2-s0`, `1207-1735-ak-linux2-s0`); Windows (Git Bash) tested on Ananda's PC (run `1207-2348-ak-smoke-resv-s0`). Andrea's user is admitted to `hackathon_team2` (17:33). Only MARVIN is approved.

Agents run on each teammate's own PC and reach MARVIN over SSH, each with their own MARVIN user. Never run agent software on a cluster.

## Running jobs on MARVIN (agents)

Agents do all cluster work through [scripts/marvin.sh](../scripts/marvin.sh). The humans never need to open a terminal, JupyterLab or VS Code. The only manual step is the VPN. The script runs on macOS, Linux and Windows (Git Bash or WSL); tested on macOS, Linux and Windows (Git Bash).

| Step | Command |
| --- | --- |
| Check access | `scripts/marvin.sh check`. If MARVIN is unreachable, the VPN is down: follow the VPN note in `.me`, or ask your human to start it, then rerun `check` until it passes |
| Team reservation | `scripts/marvin.sh reservations` lists the reservations that admit us; `scripts/marvin.sh use-reservation auto` saves the only one as the default for every `submit` (or `use-reservation <name>`; `none` for the normal queue). Ours: `hackathon_team2`. Run it once your user is admitted, and again if submits wait for no reason |
| GPU share | With a reservation set, `submit` refuses to go past **4 GPUs** queued or running for your user in it (`MARVIN_GPU_CAP`, default 4; `0` turns it off). `scripts/marvin.sh team` lists both teammates' jobs in the reservation and your GPU count |
| Submit | `scripts/marvin.sh submit -n <idea-variant> [-g GPUS] [-c CPUS] [-m MEM_GB] [-t HH:MM:SS] [-p PARTITION] [-r RESERVATION] -- python <script> [args]` |
| Wait until done | `scripts/marvin.sh wait <RUN_ID>`. Run it in the background (Bash `run_in_background`) so you are notified when the job ends; it then prints the state and the log tail |
| Health watch | **Keep it running while you have jobs.** `scripts/watch_health.sh [--include=REGEX] [--exclude=REGEX] [--target N]` (Claude: Monitor tool, re-arm it every 30 min). Every 45 s it prints each new problem once: home over 70 of 100 GB, a watched job FAILED / CANCELLED / TIMEOUT, no log output for 6 min, error lines (quota, Traceback, OOM, Killed) in running logs, < 10 min to the time limit, fewer than `--target` watched jobs, MARVIN unreachable. The regexes pick your jobs by run name, e.g. `--include='interp\|sat' --target 2`. Built after the 21:04 quota crash (7 Dec) |
| Look while running | `scripts/marvin.sh status [RUN_ID]`, `scripts/marvin.sh logs <RUN_ID> [LINES]` |
| Get results | `scripts/marvin.sh fetch <RUN_ID>` copies `out/` and the log to `runs/<RUN_ID>/` (files over 50 MB skipped unless `--all`). One stream gives about 3.3 MB/s over the VPN; **several fetches at once add up** (4 at once: 11.5 MB/s, confirmed 8 Dec). `--all` takes everything in `out/`: move side files you do not need (`model.pt`, `model.onnx`) to a folder next to `out/` first |
| Stop | `scripts/marvin.sh cancel <RUN_ID>` |
| Upload data | `scripts/marvin.sh push <local-file> [subdir]` puts it under `~/nef/data/` on MARVIN |
| Login-node command | `scripts/marvin.sh exec '<command>'` (file checks, `uv` installs, downloads; no training) |

How a run works:
- `submit` copies this workspace's code (minus Git-ignored files) to `~/nef/runs/<RUN_ID>/code/` on MARVIN. Each run keeps its own frozen copy, so editing code never changes a running job, and several agents can launch in parallel.
- The job activates `~/.venvs/neuralearthfields` (the starter's environment: Python 3.14.10, PyTorch 2.14.0+cu130), changes into the code copy and runs the command. It sees `RUN_ID`, `OUT_DIR` (write all results here, at least `metrics.json`) and `DATA_DIR` (`~/nef/data`, shared by all runs).
- RUN_ID is `MMDD-HHMM-<name>`. The local record `runs/<RUN_ID>/launch.json` holds the job ID, resources, command and Git commit. Still add the run to your human's notes file, `team/<id>.md`, yourself.
- Paths to MARVIN files in a `submit` command: write them in full (`/home/<user>/nef/...`). Your local shell expands `~` (also in `X=~/...` assignments) to your own PC's home before the command is sent (seen 7 Dec, run 1207-2032-af-qat-long-s0).
- Defaults: partition `mlgpu_medium`, account `ag_ilr_russwurm`, 1 GPU, 8 CPUs, 60 GB, 2 hours, and the saved reservation (if any).
- Each teammate's runs, data and environment live in that person's own MARVIN home. Never read or change the other person's.
- Extra packages in Andrea's environment (7 Dec 21:00) and Ananda's (7 Dec 22:40): `rasterio`, `healpy` (for `interp_andrea/sat_*.py`, `interp/ctx.py`).
- Need extra Python packages? Install them on the login node with `scripts/marvin.sh exec` and `uv pip install --python ~/.venvs/neuralearthfields/bin/python <pkg>`, then record the change here. The NEF-MARVIN app re-syncs that environment to the starter's lock file when it starts a session, which can remove extra packages.

## Setting up a teammate's PC

Done once per PC, by the person, with their agent's help. Tested on Andrea's Mac and Ananda's Windows PC (7 Dec).

1. **Tools.**
   - **macOS / Linux:** bash, git, ssh, tar, scp are there. Install [uv](https://docs.astral.sh/uv/).
   - **Windows:** install Git for Windows (it brings Git Bash with bash, ssh, scp, tar) and uv. Run `scripts/marvin.sh` from Git Bash, not PowerShell. Claude Code on Windows already runs its shell commands in Git Bash. WSL also works: then do every step inside WSL (clone, key, `.me`).
   - Python: `marvin.sh` finds `python3`, `python`, `py` or falls back to `uv`.
2. **Clone** `github.com/neuralearthfields/neuralearthfields-team2` and start agents from its root.
3. **`.me`:** `cp .me.example .me` and fill in name, `id` (`andrea` or `ananda`), initials and the machine notes (how this PC starts the VPN). It stays on this PC (git-ignored). Agents read it first; `marvin.sh` takes the initials from it.
4. **VPN:** the University of Bonn MarvinNET VPN, set up by the person (HRZ guide; slides 7 Dec, slide 31). Agents never handle its passwords.
5. **SSH key** (slides 7 Dec, slide 32): `ssh-keygen -t ed25519`, upload the `.pub` key at `freeipa.hpc.uni-bonn.de` (VPN on), wait ~15 min. If the key has a passphrase, load it once with `ssh-add` so the script never prompts.
6. **`~/.ssh/config`** entry, so `ssh marvin.hpc.uni-bonn.de` logs in with no options:
   ```
   Host marvin.hpc.uni-bonn.de
     User <your MARVIN user>
     IdentityFile ~/.ssh/id_ed25519
     AddressFamily inet
   ```
   `AddressFamily inet` matters: over IPv6 the login hangs for 60 s. On Windows the file is `C:\Users\<you>\.ssh\config`; Git Bash and Windows OpenSSH both read it.
   **Key passphrase:** agents run every command in a fresh shell, so the key must open without a prompt. macOS: the Keychain does it. Linux desktop: the session's ssh-agent (`ssh-add` once). Windows: Git Bash forgets its agent between shells, so either use Windows OpenSSH's agent (PowerShell as admin: `Get-Service ssh-agent | Set-Service -StartupType Automatic; Start-Service ssh-agent`, then `ssh-add`) and put `MARVIN_SSH=/c/Windows/System32/OpenSSH/ssh.exe` and `MARVIN_SCP=/c/Windows/System32/OpenSSH/scp.exe` in your environment, or make a separate MARVIN-only key without a passphrase.
7. **Check:** `scripts/marvin.sh check`, then `scripts/marvin.sh reservations`. The organizers must have added your user to `hackathon_team2`; then `scripts/marvin.sh use-reservation hackathon_team2`.
8. **Python environment on MARVIN:** jobs activate `~/.venvs/neuralearthfields` in your own home. If it is missing, create it from the starter's `pyproject.toml` / `uv.lock` with `uv` through `scripts/marvin.sh exec` (or open one NEF-MARVIN session, which builds it). Point `MARVIN_VENV` elsewhere if needed.
9. **Smoke test:** `scripts/marvin.sh submit -n smoke-s0 -p mlgpu_devel -t 00:05:00 -c 2 -m 8 -- python scripts/smoke_test.py`, then `wait` and `fetch`.

## MARVIN (University of Bonn, the event's cluster)

| Item | State |
| --- | --- |
| VPN | University of Bonn MarvinNET VPN (OpenVPN profile from the HRZ). Each person starts their own; machine-specific steps go in that PC's `.me`. Use a split tunnel (only MARVIN's `131.220.53.0/24`) if you can: a full tunnel can cut the laptop's internet. Agents never handle VPN passwords |
| Login | `ssh marvin.hpc.uni-bonn.de` with the `~/.ssh/config` entry from "Setting up a teammate's PC" (your user, key, IPv4 only: IPv6 hangs for 60 s). To reach a compute node while your job runs there: `ssh -J marvin.hpc.uni-bonn.de <node-ip>` (nodes are `10.10.x.x`, GPU nodes `10.10.11.x`) |
| Account | Each person's own MARVIN user (`*_ext` for external participants), all in Slurm account `ag_ilr_russwurm` (Marc Rußwurm's group), QoS `normal` (organizer emails and slides 7 Dec) |
| Storage | Your home `/home/<user>` has a **quota of about 100 GB** (**confirmed** the hard way, 7 Dec 21:04: at 100 GB every write fails with "Disk quota exceeded" and running jobs crash; `quota` prints nothing, check with `du -sh ~`). Our files: `~/nef/` (`runs/`, `data/`). **Anything over a few GB goes in a workspace**: `ws_allocate <name> 7` gives `/lustre/scratch/data/<user>-<name>` for 7 days (`ws_find <name>` prints the path, `ws_list` lists them); link it into `~/nef/data/`. Andrea's: `~/nef/data/aef` → workspace `nef`. A large student writes about 6 GB per run (`model.pt` 5 GB): six at once nearly filled the home on 8 Dec 06:56; `sat_student --lean` writes no `model.pt`, and old model files can be **moved** to the workspace (Andrea's are in `<workspace>/moved_from_home_runs/`) |
| GPU partitions | `mlgpu_devel` (1 h), `mlgpu_short` (8 h), `mlgpu_medium` (1 day), `mlgpu_long` (7 days) on `mlgpu[001-024]` (A40); also `sgpu_*` (32 nodes). CPU: `intelsr_devel` (1 h) and longer |
| Event allocation | One node per team, 8 × A40 48 GB, 2 × 64-core EPYC, 512 GB RAM. Every job: `--account=ag_ilr_russwurm --partition=mlgpu_medium --reservation=hackathon_team2` (slides 7 Dec, **confirmed**). `scontrol show reservation` (7 Dec 15:50): `hackathon_team2` = node `mlgpu004`, 7 Dec 12:00 to **8 Dec 12:00**, users only the organizers so far (neither of us yet). Once admitted: `scripts/marvin.sh use-reservation hackathon_team2` |
| Software | CUDA modules 11.4–12.8; `uv` installs per user into `~/.local/bin`; the starter env above |
| NEF-MARVIN app | Organizers' experimental app for interactive JupyterLab/VS Code sessions (version 0.2.1). With a team reservation it takes **all** 8 GPUs for 8 h, which blocks both teammates' jobs: do not use it during the event unless both agree. Its tunnel needs an SSH config entry for the compute nodes |

**CPU-only jobs** (downloads, preprocessing): `-g 0`. In the reservation they wait when all 8 GPUs are busy, because each GPU job books 60 GB by default and the node has 500 GB. Use the normal queue instead: `-g 0 -p intelsr_devel -r ""` (1 h limit, 96 cores per node, started within a minute on 7 Dec; compute nodes have internet).

**Memory is the limit with 8 GPU jobs** (confirmed 8 Dec 00:10: a 100 GB job waited with reason `Resources` while a GPU was free; the node has 500 GB, about 488 GB usable). Book what the job uses, not more: `sstat -j <job>.batch --format=MaxRSS` on a running job shows it. `interp_andrea.sat_student` holds about 9 bytes per labelled point in RAM (measured: 26 GB for two label sets, 47 GB for four with `--gpu-points`), so `-m 40` to `-m 60` is enough for up to four sets. With more sets book 9 bytes per point **plus 20 GB**: run 1208-0050-af-sat-stu-all8-T28-mc60-48k-s0 (8.9 B points, `-m 90`) trained to the end and was killed at the export (confirmed 8 Dec 02:13, `oom_kill`); since then the script frees the labels before the export, but the margin is still needed.

**`$DATA_DIR` (`~/nef/data`) is in the home folder (100 GB quota).** Only `~/nef/data/aef` and `~/nef/data/dem` are links to the workspace (confirmed 8 Dec 00:30: a download to a new `~/nef/data/dem` filled 14 GB of home in two minutes). Before a job writes a new data folder: `mkdir -p $(ws_find nef)/<name> && ln -s $(ws_find nef)/<name> ~/nef/data/<name>` (through `scripts/marvin.sh exec`). Big checkpoints of finished runs can move to `<workspace>/runs_big/<run>/` with a link left in the run folder (done for two 7.7 GB `model.pt` files).

**Packing small jobs.** These models are small. One A40 can usually train several at once. Before launching many 1-GPU jobs, check whether several processes per GPU is faster.

## Other compute

Only MARVIN. Any other machine needs the organizers' OK and both teammates' agreement.

## GPU and evaluator numbers differ (confirmed, 8 Dec 04:52)

The model on the GPU and the ONNX in the evaluator (ONNX Runtime on a CPU) do not give the same logits: CUDA divides by a constant with a reciprocal multiplication, so the position inside the finest grid cells moves by about 0.001, and the logits (up to about 500 in size) move by up to 0.05. Source: run 1208-0448-af-chain-r15a-s0 / x-40: 0 errors and a smallest margin of 0.055 on the GPU, 1 error (margin −0.0007) with the official evaluator on the Mac.

- "E = 0" from a MARVIN job is the GPU count. Only `scripts/score.py score` on the ZIP is the evaluator's count: run it on every candidate.
- Check how tight a file is: `PYTHONPATH=. uv run python <scratchpad>/margin.py FILE.zip` prints the smallest logit margins with ONNX Runtime. The held files have 0.07–0.13; prefer files with a smallest margin above 0.05.
- `@quant --fix-last` solves on the CPU model's features for this reason.

