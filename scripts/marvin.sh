#!/bin/bash
# Run and track Slurm jobs on MARVIN from your laptop (macOS or Linux). Written for agents; see docs/compute.md.
#
#   scripts/marvin.sh check
#   scripts/marvin.sh submit -n <idea-variant> [-g GPUS] [-c CPUS] [-m MEM_GB] [-t HH:MM:SS]
#                            [-p PARTITION] [-r RESERVATION] -- <command> [args...]
#   scripts/marvin.sh status [RUN_ID]
#   scripts/marvin.sh team                       (all jobs in the team reservation, both teammates)
#   scripts/marvin.sh logs RUN_ID [LINES]
#   scripts/marvin.sh wait RUN_ID [POLL_SECONDS]
#   scripts/marvin.sh fetch RUN_ID [--all]
#   scripts/marvin.sh cancel RUN_ID
#   scripts/marvin.sh reservations               (list reservations that admit us)
#   scripts/marvin.sh use-reservation [NAME|auto|none]  (default for submit; auto = the only one)
#   scripts/marvin.sh push LOCAL_PATH [SUBDIR]   (copy data to ~/nef/data on MARVIN)
#   scripts/marvin.sh exec '<command>'           (login node only: no training here)
#
# Each run gets a frozen copy of this workspace's code on MARVIN, so later edits never change a
# running job. Remote layout: ~/nef/runs/<RUN_ID>/{code/,out/,slurm.log,job.sbatch,job_id}.
# Local record: runs/<RUN_ID>/launch.json (+ out/ after fetch). Jobs see RUN_ID, OUT_DIR, DATA_DIR.
# Run names get the initials from .me in front (af-..., ak-...), so both teammates' runs stay apart.
# Runs on macOS (bash 3.2), Linux and Windows (Git Bash or WSL).
# Needs: bash, git, ssh (key loaded, e.g. in ssh-agent: BatchMode never prompts), tar, scp, and
# Python 3 (python3, python, py, or uv). No rsync. MARVIN_SSH / MARVIN_SCP pick other ssh/scp
# programs (for example Windows' own OpenSSH, whose agent remembers a key passphrase).
# GPU share: with a reservation set, submit refuses to go over MARVIN_GPU_CAP GPUs (default 4)
# queued or running for your user in that reservation. MARVIN_GPU_CAP=0 turns the check off.

set -euo pipefail

HOST="${MARVIN_HOST:-marvin.hpc.uni-bonn.de}"
ACCOUNT="${MARVIN_ACCOUNT:-ag_ilr_russwurm}"
PARTITION="${MARVIN_PARTITION:-mlgpu_medium}"
VENV="${MARVIN_VENV:-\$HOME/.venvs/neuralearthfields}"
REMOTE_ROOT='$HOME/nef'
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOCAL_RUNS="$ROOT/runs"
RESV_FILE="$ROOT/.marvin-reservation"
# Reservation used by submit unless -r is given: env var, else the one saved by `use-reservation`.
RESERVATION="${MARVIN_RESERVATION:-$(cat "$RESV_FILE" 2>/dev/null || true)}"
GPU_CAP="${MARVIN_GPU_CAP:-4}"
# Who runs agents on this PC: `key: value` lines in the git-ignored .me (template: .me.example).
ME_FILE="$ROOT/.me"
me_get() { [ -f "$ME_FILE" ] && awk -v k="$1" -F': *' '$1 == k { sub(/\r$/, "", $2); print $2; exit }' "$ME_FILE"; }
INITIALS="${MARVIN_INITIALS:-$(me_get initials || true)}"

die() { echo "error: $*" >&2; exit 1; }
SSH_BIN="${MARVIN_SSH:-ssh}"
SCP_BIN="${MARVIN_SCP:-scp}"
rsh() { "$SSH_BIN" -o BatchMode=yes -o ConnectTimeout=15 "$HOST" "$@"; }

# Run local Python 3, whatever it is called on this OS. Output has Windows \r removed.
pyrun() {
  local c found=""
  for c in python3 python py; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 8))' >/dev/null 2>&1; then
      found="$c"; break
    fi
  done
  if [ -n "$found" ]; then "$found" "$@" | tr -d '\r'
  elif command -v uv >/dev/null 2>&1; then uv run --no-project --quiet python "$@" | tr -d '\r'
  else die "no Python 3 found: install Python 3 or uv"; fi
}

# Copy this workspace's code (Git-tracked and untracked-but-not-ignored files, minus .claude/) to
# remote dir $1. Uses tar over ssh, so it works where rsync is missing (Git Bash on Windows).
ship_code() {
  git -C "$ROOT" rev-parse --git-dir >/dev/null 2>&1 || die "$ROOT is not a Git checkout"
  ( cd "$ROOT" &&
    git ls-files -z --cached --others --exclude-standard -- . ':!:.claude' |
      while IFS= read -r -d '' f; do [ -f "$f" ] && printf '%s\0' "$f"; done |
      COPYFILE_DISABLE=1 tar --no-xattrs --null -T - -czf - ) | rsh "mkdir -p '$1' && tar -xzf - -C '$1'"
}

check() {
  # Plain TCP test on port 22 (portable: no nc, whose flags differ between macOS and Linux).
  if ! pyrun -c 'import socket, sys; socket.create_connection((sys.argv[1], 22), 5).close()' "$HOST" >/dev/null 2>&1; then
    die "MARVIN is unreachable: the VPN is down. Start your VPN (docs/compute.md) and ask your human to answer any password prompt."
  fi
  rsh true 2>/dev/null || die "VPN is up but SSH failed. Check ~/.ssh/config, that the key is loaded (ssh-add) and uploaded to FreeIPA (docs/compute.md)."
}

# GPUs your user has queued or running in reservation $1 (counts jobs from both teammates' PCs).
gpus_in_use() {
  rsh "squeue -h -u \$USER -t PENDING,RUNNING,CONFIGURING,SUSPENDED -R '$1' -O tres-per-node:60" 2>/dev/null |
    awk -F: '/gpu/ { n = $NF; gsub(/[^0-9]/, "", n); s += (n == "" ? 1 : n) } END { print s + 0 }'
}

run_dir() { echo "$REMOTE_ROOT/runs/$1"; }

job_id_of() {
  local id="$1" f="$LOCAL_RUNS/$1/launch.json"
  if [ -f "$f" ]; then
    pyrun -c 'import json,sys; print(json.load(open(sys.argv[1]))["job_id"])' "$f"
  else
    rsh "cat $(run_dir "$id")/job_id" 2>/dev/null || die "unknown run $id"
  fi
}

cmd_submit() {
  local name="" gpus=1 cpus=8 mem=60 time="02:00:00" part="$PARTITION" resv="$RESERVATION"
  while [ $# -gt 0 ]; do
    case "$1" in
      -n) name="$2"; shift 2 ;;
      -g) gpus="$2"; shift 2 ;;
      -c) cpus="$2"; shift 2 ;;
      -m) mem="$2"; shift 2 ;;
      -t) time="$2"; shift 2 ;;
      -p) part="$2"; shift 2 ;;
      -r) resv="$2"; shift 2 ;;
      --) shift; break ;;
      *) die "unknown option $1 (did you forget -- before the command?)" ;;
    esac
  done
  [ -n "$name" ] || die "-n <idea-variant> is required"
  [ $# -gt 0 ] || die "give the command after --"
  echo "$name" | grep -Eq '^[A-Za-z0-9._-]+$' || die "name may only use letters, digits, . _ -"
  [ -n "$INITIALS" ] || die "no initials: create .me from .me.example at the repo root (docs/compute.md)"
  case "$name" in "$INITIALS"-*) ;; *) name="$INITIALS-$name" ;; esac
  check
  if [ -n "$resv" ] && [ "$gpus" -gt 0 ] && [ "$GPU_CAP" -gt 0 ]; then
    local used; used="$(gpus_in_use "$resv")"
    [ $((used + gpus)) -le "$GPU_CAP" ] || die "GPU share: you already have $used GPU(s) queued or running in $resv; $gpus more would pass your cap of $GPU_CAP. Wait for a job to end, pack runs onto fewer GPUs, or ask your teammate (MARVIN_GPU_CAP overrides)."
  fi

  local id; id="$(date +%m%d-%H%M)-$name"
  local n=2 base="$id"
  while [ -e "$LOCAL_RUNS/$id" ]; do id="$base-$n"; n=$((n + 1)); done
  local rhome; rhome="$(rsh 'echo $HOME')"
  local L="$LOCAL_RUNS/$id" R="$rhome/nef/runs/$id" D="$rhome/nef/data"
  mkdir -p "$L"

  local commit="none" dirty="unknown"
  if git -C "$ROOT" rev-parse --git-dir >/dev/null 2>&1; then
    commit="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo none)"
    if [ -z "$(git -C "$ROOT" status --porcelain 2>/dev/null)" ]; then dirty=false; else dirty=true; fi
  fi

  # The command, quoted safely, as a script the job runs inside the code copy.
  { echo '#!/bin/bash'; echo 'set -euo pipefail'; printf '%q ' "$@"; echo; } > "$L/run.sh"

  {
    echo '#!/bin/bash'
    echo "#SBATCH --job-name=nef-$id"
    echo "#SBATCH --account=$ACCOUNT"
    echo "#SBATCH --partition=$part"
    echo "#SBATCH --nodes=1"
    echo "#SBATCH --ntasks=1"
    echo "#SBATCH --cpus-per-task=$cpus"
    echo "#SBATCH --mem=${mem}G"
    echo "#SBATCH --time=$time"
    echo "#SBATCH --output=$R/slurm.log"
    if [ "$gpus" -gt 0 ]; then echo "#SBATCH --gres=gpu:$gpus"; fi
    if [ -n "$resv" ]; then echo "#SBATCH --reservation=$resv"; fi
    echo 'set -uo pipefail'
    echo "export RUN_ID='$id'"
    echo "export OUT_DIR='$R/out' DATA_DIR='$D'"
    echo 'mkdir -p "$OUT_DIR" "$DATA_DIR"'
    echo "set +u; source \"$VENV/bin/activate\"; set -u"
    echo 'echo "[nef] run $RUN_ID job $SLURM_JOB_ID on $(hostname) at $(date -Is)"'
    echo 'command -v nvidia-smi >/dev/null && nvidia-smi -L || echo "[nef] no GPU visible"'
    echo "cd \"$R/code\""
    echo 'start=$(date +%s)'
    echo "bash \"$R/run.sh\""
    echo 'rc=$?'
    echo 'echo "$rc" > "$OUT_DIR/exit_code"'
    echo 'echo "[nef] exit $rc after $(( $(date +%s) - start )) s at $(date -Is)"'
    echo 'exit $rc'
  } > "$L/job.sbatch"

  rsh "mkdir -p '$R/code' '$D'"
  ship_code "$R/code"
  COPYFILE_DISABLE=1 tar --no-xattrs -czf - -C "$L" run.sh job.sbatch | rsh "tar -xzf - -C '$R'"

  local jid; jid="$(rsh "cd '$R' && sbatch --parsable job.sbatch")" || die "sbatch failed"
  jid="${jid%%;*}"
  rsh "echo $jid > '$R/job_id'"

  pyrun -c '
import json, sys
k = ["run_id","job_id","name","submitted","git_commit","git_dirty","partition","reservation","gpus","cpus","mem_gb","time","remote_dir"]
d = dict(zip(k, sys.argv[2:]))
d["command"] = open(sys.argv[1].replace("launch.json", "run.sh")).read().splitlines()[-1].strip()
json.dump(d, open(sys.argv[1], "w"), indent=2)
' "$L/launch.json" "$id" "$jid" "$name" "$(date +%Y-%m-%dT%H:%M:%S%z)" "$commit" "$dirty" \
    "$part" "$resv" "$gpus" "$cpus" "$mem" "$time" "$R"
  echo "submitted run $id as job $jid ($part, ${gpus} GPU)"
  echo "next: scripts/marvin.sh wait $id   (record the run in team/<id>.md now)"
}

cmd_status() {
  check
  if [ $# -gt 0 ]; then
    local jid; jid="$(job_id_of "$1")"
    rsh "sacct -j $jid -X -n -P -o JobID,JobName%40,State,Elapsed,Timelimit,NodeList,ExitCode; squeue -j $jid -h -o 'queue reason: %R' 2>/dev/null"
  else
    rsh 'echo "== queued or running:"; squeue -u $USER -o "%.10i %.40j %.9T %.10M %.10l %R"; echo "== nef runs in the last 24 h:"; sacct -u $USER -S "$(date -d "-1 day" +%Y-%m-%dT%H:%M)" -X -o JobID,JobName%40,State,Elapsed,ExitCode | grep -E "nef-|JobID" || true'
  fi
}

cmd_team() {
  [ -n "$RESERVATION" ] || die "no reservation saved: scripts/marvin.sh use-reservation <name>"
  check
  rsh "squeue -R '$RESERVATION' -o '%.10i %.12u %.40j %.9T %.10M %.10l %.12b %R'"
  echo "your GPUs in $RESERVATION: $(gpus_in_use "$RESERVATION") of cap $GPU_CAP"
}

cmd_logs() {
  [ $# -ge 1 ] || die "usage: logs RUN_ID [LINES]"
  check
  rsh "tail -n ${2:-60} $(run_dir "$1")/slurm.log 2>/dev/null || echo '(no log yet: job still queued?)'"
}

cmd_wait() {
  [ $# -ge 1 ] || die "usage: wait RUN_ID [POLL_SECONDS]"
  local id="$1" poll="${2:-30}" jid state
  jid="$(job_id_of "$id")"
  while true; do
    state="$(rsh "sacct -j $jid -X -n -P -o State" 2>/dev/null | head -1 | awk '{print $1}')" || state=""
    case "$state" in
      COMPLETED|FAILED|CANCELLED*|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|PREEMPTED|BOOT_FAIL|DEADLINE) break ;;
    esac
    sleep "$poll"
  done
  echo "run $id (job $jid) ended: $state"
  cmd_logs "$id" 30
}

cmd_fetch() {
  [ $# -ge 1 ] || die "usage: fetch RUN_ID [--all]"
  check
  local id="$1" rhome; rhome="$(rsh 'echo $HOME')"
  mkdir -p "$LOCAL_RUNS/$id/out"
  local filt="-size -50M"; [ "${2:-}" = "--all" ] && filt=""
  local skipped=0
  [ -n "$filt" ] && skipped="$(rsh "cd '$rhome/nef/runs/$id' 2>/dev/null && find out -type f ! $filt | wc -l" | tr -d ' ')"
  rsh "cd '$rhome/nef/runs/$id' && { find out -type f $filt; [ -f slurm.log ] && echo slurm.log; true; } | tar -czf - -T -" |
    tar -xzf - -C "$LOCAL_RUNS/$id" || die "fetch failed (does run $id exist?)"
  echo "fetched to runs/$id/ (${skipped:-0} file(s) of 50 MB or more skipped; --all takes them)"
}

cmd_cancel() {
  [ $# -ge 1 ] || die "usage: cancel RUN_ID"
  check
  local jid; jid="$(job_id_of "$1")"
  rsh "scancel $jid" && echo "cancelled job $jid (run $1)"
}

# Reservations that admit us (by user, one of our groups, or our account) and have not ended.
# Prints: name state start end nodes gpus
list_resv() {
  rsh 'scontrol show reservation -o 2>/dev/null; echo "@@ME $USER $(id -Gn)"' | pyrun -c '
import sys, datetime
lines = sys.stdin.read().splitlines()
me = [l for l in lines if l.startswith("@@ME ")][0].split()[1:]
user, groups = me[0], set(me[1:])
now = datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
for l in lines:
    if not l.startswith("ReservationName="):
        continue
    f = dict(p.split("=", 1) for p in l.split() if "=" in p)
    users = set(f.get("Users", "(null)").split(","))
    grps = set(f.get("Groups", "(null)").split(","))
    accts = set(f.get("Accounts", "(null)").split(","))
    if not (user in users or groups & grps or "'"$ACCOUNT"'" in accts):
        continue
    if "MAINT" in f.get("Flags", "") or f.get("EndTime", "") < now:
        continue
    tres = f.get("TRES", "")
    gpus = [t.split("=")[1] for t in tres.split(",") if t.startswith("gres/gpu=")]
    print(f["ReservationName"], f.get("State"), f.get("StartTime"), f.get("EndTime"), f.get("Nodes"), "gpus=" + (gpus[0] if gpus else "?"))
'
}

cmd_reservations() {
  check
  local out; out="$(list_resv)"
  if [ -z "$out" ]; then
    echo "No reservation admits $ACCOUNT / your user yet. Organizers admit teams one by one; try again later."
  else
    echo "name state start end nodes gpus"; echo "$out"
  fi
  echo "saved for submit: ${RESERVATION:-(none: normal queue)}"
}

cmd_use_reservation() {
  local want="${1:-auto}"
  if [ "$want" = none ]; then rm -f "$RESV_FILE"; echo "submit will use the normal queue"; return; fi
  check
  local out names count
  out="$(list_resv)"; names="$(echo "$out" | awk 'NF{print $1}')"
  count="$(echo "$names" | awk 'NF' | wc -l | tr -d ' ')"
  if [ "$want" = auto ]; then
    [ "$count" = 1 ] || die "found $count reservations for us; pick one: scripts/marvin.sh use-reservation <name>
$out"
    want="$names"
  else
    echo "$names" | grep -qx "$want" || die "reservation $want does not admit us (see: scripts/marvin.sh reservations)"
  fi
  echo "$want" > "$RESV_FILE"
  echo "submit will now use reservation $want (saved in .marvin-reservation)"
}

cmd_push() {
  [ $# -ge 1 ] || die "usage: push LOCAL_PATH [SUBDIR]"
  check
  local rhome; rhome="$(rsh 'echo $HOME')"
  rsh "mkdir -p $REMOTE_ROOT/data/${2:-}"
  "$SCP_BIN" -r -o BatchMode=yes "$1" "$HOST:$rhome/nef/data/${2:-}"
}

sub="${1:-}"; [ $# -gt 0 ] && shift
case "$sub" in
  check) check && echo "MARVIN reachable over VPN and SSH" ;;
  submit) cmd_submit "$@" ;;
  status) cmd_status "$@" ;;
  team) cmd_team ;;
  logs) cmd_logs "$@" ;;
  wait) cmd_wait "$@" ;;
  fetch) cmd_fetch "$@" ;;
  cancel) cmd_cancel "$@" ;;
  push) cmd_push "$@" ;;
  reservations) cmd_reservations ;;
  use-reservation) cmd_use_reservation "$@" ;;
  exec) check; rsh "$@" ;;
  *) sed -n '2,27p' "$0"; exit 1 ;;
esac
