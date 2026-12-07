"""Health check for your MARVIN jobs. Runs on the login node (stdlib only); scripts/watch_health.sh calls it.

Prints one line per problem, nothing when all is well. Each line starts with a stable key (up to the first ':')
so the watcher reports each problem once. Checks: home quota, failed/cancelled/timed-out jobs today, runs with
no log output, error lines in running logs, time limit close, fewer running jobs than --target.
  python3 health.py [--include REGEX] [--exclude REGEX] [--target N]
--include / --exclude pick which of your jobs (by run name) count as yours for the job checks; the quota check
always covers your whole home, because one full home crashes every job (7 Dec 21:04).
"""
import argparse, glob, os, re, subprocess, time

ap = argparse.ArgumentParser()
ap.add_argument("--include", default=".", help="regex on the run name: jobs to watch")
ap.add_argument("--exclude", default="^$", help="regex on the run name: jobs to skip")
ap.add_argument("--target", type=int, default=0, help="alarm when fewer of the watched jobs are running or pending; 0 = off")
args = ap.parse_args()

HOME = os.path.expanduser("~")
RUNS = HOME + "/nef/runs/"
QUOTA_GB = 100          # home quota (docs/compute.md)
WARN_GB = 70
STALL_MIN = 6           # no log output for this long while running = stalled
BAD = re.compile(r"Disk quota|No space left|Traceback|CUDA out of memory|OutOfMemory|Killed|Bus error|Segmentation fault|Stale file handle")


def mine(name):
    return re.search(args.include, name) and not re.search(args.exclude, name)


def secs(t):  # slurm time "D-HH:MM:SS" / "HH:MM:SS" / "MM:SS"
    d = 0
    if "-" in t:
        d, t = t.split("-")
    p = [int(x) for x in t.split(":")]
    while len(p) < 3:
        p.insert(0, 0)
    return int(d) * 86400 + p[0] * 3600 + p[1] * 60 + p[2]


# 1. Home quota: at 100 GB every write fails and all jobs crash (7 Dec 21:04).
try:
    kb = int(subprocess.run(["du", "-sx", HOME], capture_output=True, text=True, timeout=60).stdout.split()[0])
    gb = kb / 1e6
    if gb >= WARN_GB:
        print(f"HEALTH_QUOTA_{int(gb // 5) * 5}: home at {gb:.0f} GB of {QUOTA_GB} GB; move data to a workspace NOW")
except Exception as e:
    print(f"HEALTH_DU_FAIL: du failed ({e})")

# 2. Running jobs: stalls, error lines, time limit.
q = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%i|%j|%T|%L|%M"],
                   capture_output=True, text=True).stdout.split("\n")
active = 0
for line in filter(None, q):
    jid, name, state, left, used = line.split("|")
    run = name[4:] if name.startswith("nef-") else name
    if not mine(run):
        continue
    if state in ("RUNNING", "PENDING", "CONFIGURING"):
        active += 1
    if state != "RUNNING":
        if state == "PENDING":
            print(f"HEALTH_PENDING {run}: job {jid} is pending")
        continue
    logs = [RUNS + run + "/slurm.log"] + glob.glob(RUNS + run + "/out/**/train.log", recursive=True)
    logs = [l for l in logs if os.path.exists(l)]
    if logs and secs(used) > STALL_MIN * 60:
        age = (time.time() - max(os.path.getmtime(l) for l in logs)) / 60
        if age > STALL_MIN:
            print(f"HEALTH_STALL {run}: no log output for {age:.0f} min (job {jid} running {used})")
    for l in logs:
        try:
            with open(l, errors="ignore") as f:
                f.seek(max(0, os.path.getsize(l) - 20000))
                hit = [x for x in f.read().splitlines() if BAD.search(x)]
        except OSError:
            continue
        if hit:
            print(f"HEALTH_ERROR {l[len(RUNS):]}: {hit[-1][:160]}")
    if left not in ("INVALID", "UNLIMITED") and secs(left) < 600:
        print(f"HEALTH_TIMELIMIT {run}: {left} left before the time limit (job {jid})")

# 3. Idle GPUs: fewer watched jobs than the target.
if active < args.target:
    print(f"HEALTH_IDLE_{active}: only {active} watched job(s) running or pending (target {args.target})")

# 4. Watched jobs that ended badly today.
acct = subprocess.run(["sacct", "-X", "-n", "-u", os.environ.get("USER", ""), "-S", time.strftime("%Y-%m-%dT00:00"),
                       "--format=JobID,JobName%80,State%30"], capture_output=True, text=True).stdout
for line in acct.splitlines():
    p = line.split()
    if len(p) < 3 or not p[1].startswith("nef-") or not mine(p[1][4:]):
        continue
    if not re.match(r"RUNNING|PENDING|COMPLETED|CONFIGURING", p[2]):
        print(f"JOB_{p[2].rstrip('+')} {p[1][4:]}: job {p[0]} ended {p[2]}")
