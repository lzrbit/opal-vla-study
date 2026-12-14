"""Run one GPU job under the project's sharing rules, resuming it after retryable exits.

Rules (user): GPU 6 not for now (2026-11-27); GPUs 2 and 3, banned until then, may be used since 2026-11-27 19:20; the other cards may be used and our jobs may
share a card (2026-11-27; until then at most two jobs, one per card); share a card only when it has enough free memory;
do not disturb other people's jobs. At most OPAL2_SLOTS (default 5) of our jobs at once.

Admission: free memory on each allowed card is sampled every --sample seconds; a job starts only on a card whose
*minimum* free memory over the last --window minutes is at least --min-free-gb (the user's AgenticRobot queue uses the
same kind of rule: 25 GB free for 20 minutes). The job caps its own PyTorch memory (OPAL2_MEM_FRAC).

Exit codes of the job: 0 done; EXIT_RETRY (75) out of memory / yielded a crowded card -> wait and resume, possibly on
another card; EXIT_STOPPED (76) or a signal to the launcher -> stop without retry; anything else counts as a failure.

The slot lock is inherited by the job (pass_fds), so killing the launcher can never let an extra job start while the
job still runs; the job also gets SIGTERM if the launcher dies (PR_SET_PDEATHSIG) and then checkpoints and exits.

  python -m opal2.launch --name static_s0 --min-free-gb 20 --mem-gb 14 -- python -m opal2.train --run-dir ...
"""
import argparse
import ctypes
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

from .common import DATA_ROOT, EXIT_RETRY, EXIT_STOPPED, now, write_json

FORBIDDEN = {int(x) for x in os.environ.get("OPAL2_FORBIDDEN_GPUS", "6").split(",") if x.strip()}  # user rules
SLOTS = int(os.environ.get("OPAL2_SLOTS", "5"))
_LIBC = ctypes.CDLL(None, use_errno=True)
_LAUNCHER_PID = os.getpid()


def _die_with_launcher():  # preexec_fn: runs in the child before exec
    _LIBC.prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    if os.getppid() != _LAUNCHER_PID:
        os.kill(os.getpid(), signal.SIGTERM)


def allowed_gpus():
    raw = os.environ.get("OPAL2_ALLOWED_GPUS", "0,1,4,5,7")
    return [int(x) for x in raw.split(",") if x.strip() and int(x) not in FORBIDDEN]


def free_memory_mb():
    """{card: free MiB}, or None when nvidia-smi does not answer in time (it can take >30 s on a busy machine)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=120).stdout
    except (subprocess.TimeoutExpired, OSError):
        return None
    free = {}
    try:
        for line in out.strip().splitlines():
            idx, mb = [x.strip() for x in line.split(",")]
            free[int(idx)] = int(mb)
    except ValueError:  # an error message instead of the table
        return None
    return free or None


def locks_dir():
    d = DATA_ROOT / "locks"
    d.mkdir(parents=True, exist_ok=True)
    return d


def slot_files():
    return [(locks_dir() / f"slot{k}.lock", locks_dir() / f"slot{k}.json") for k in range(SLOTS)]


def acquire_slot(name, poll, stop_requested=()):
    while True:
        if stop_requested:  # a signal while waiting for a slot: leave without starting anything
            raise SystemExit(EXIT_STOPPED)
        for lock_path, info_path in slot_files():
            fh = open(lock_path, "a+")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                fh.close()
                continue
            return fh, info_path
        print(f"[{now()}] {name}: all {SLOTS} job slots busy; waiting", flush=True)
        time.sleep(poll)


def group_caps(var="OPAL2_GPU_GROUPS"):
    """[(cards, max GPU processes)] from OPAL2_GPU_GROUPS, e.g. "0,1,2,3:7" (at most 7 processes, anyone's, on 0-3).

    Why: GPUs 0-3 share one PCIe switch; with 5 of our jobs on them (2026-11-27 19:40 and 2026-11-28 01:17) every job
    on those cards fell to ~70 W and ~10x slower, and stopping one brought them back to full power within a minute."""
    caps = []
    for part in os.environ.get(var, "").split(";"):
        if ":" in part:
            cards, n = part.rsplit(":", 1)
            caps.append(({int(x) for x in cards.split(",") if x.strip()}, int(n)))
    return caps


def gpu_processes():
    """{card: set of pids of compute processes using >= 1 GiB}, everyone's (not only ours); None if nvidia-smi fails.

    Why: 2026-11-28 13:31 GPUs 0-3 stalled again with only 4 of our jobs there, because the user's own AgenticRobot
    queue had 4 more (8 processes in the group); killing one of ours (7 left) brought them back."""
    try:
        idx = subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=120).stdout
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid,used_memory",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=120).stdout
        bus = {}
        for line in idx.strip().splitlines():
            i, b = [x.strip() for x in line.split(",")]
            bus[b.lower()] = int(i)
        procs = {g: set() for g in bus.values()}
        for line in apps.strip().splitlines():
            if not line.strip():
                continue
            b, pid, mb = [x.strip() for x in line.split(",")]
            if b.lower() in bus and mb.isdigit() and int(mb) >= 1024:
                procs[bus[b.lower()]].add(int(pid))
        return procs
    except (subprocess.TimeoutExpired, OSError, ValueError):
        return None


def our_training_gpus(own_info):
    """Cards running one of our training jobs (slot name not starting with "eval_"), from slot files whose lock is held.

    Used by --not-with-training: an evaluation (~20 GB) next to a training job (~15 GB) left it < 3 GB and made it
    self-yield (2026-11-29 11:59)."""
    cards = set()
    for info_path in sorted(locks_dir().glob("slot*.json")):
        if info_path == own_info:
            continue
        fh = open(info_path.with_suffix(".lock"), "a+")
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh, fcntl.LOCK_UN)
        except BlockingIOError:
            try:
                info = json.loads(info_path.read_text())
                if info.get("gpu") is not None and not str(info.get("name", "")).startswith("eval_"):
                    cards.add(int(info["gpu"]))
            except (ValueError, OSError):
                pass
        finally:
            fh.close()
    return cards


def our_children_per_gpu(own_info):
    """{card: set of child pids of our running jobs}, from slot files whose lock is really held."""
    kids = {}
    for info_path in sorted(locks_dir().glob("slot*.json")):
        if info_path == own_info:
            continue
        fh = open(info_path.with_suffix(".lock"), "a+")
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh, fcntl.LOCK_UN)
        except BlockingIOError:
            try:
                info = json.loads(info_path.read_text())
                if info.get("gpu") is not None:
                    kids.setdefault(int(info["gpu"]), set()).add(info.get("child_pid"))
            except (ValueError, OSError):
                pass
        finally:
            fh.close()
    return kids


def gpus_over_group_cap(own_info):
    """Cards in a group whose number of GPU processes (everyone's, plus our jobs not yet visible to nvidia-smi
    because they are still loading) has reached the group's cap. If nvidia-smi fails, only our jobs are counted."""
    procs = gpu_processes()
    ours = our_children_per_gpu(own_info)
    full = set()
    for cards, cap in group_caps():
        n = 0
        for g in cards:
            seen = procs.get(g, set()) if procs is not None else set()
            n += len(seen) + sum(1 for pid in ours.get(g, set()) if pid not in seen)
        if n >= cap:
            full |= cards
    # A second cap on our own jobs alone (OPAL2_GPU_GROUPS_OURS, same format): 2026-11-28 21:30 the group slowed ~3x
    # at 6 processes when 3 were ours (it ran at full power at 6 with 2 of ours); stopping one of ours fixed it.
    for cards, cap in group_caps("OPAL2_GPU_GROUPS_OURS"):
        if sum(len(ours.get(g, ())) for g in cards) >= cap:
            full |= cards
    return full


def gpus_of_other_slots(own_info, settle_s):
    """Cards where another of our jobs started less than settle_s ago (only if that slot's lock is really held).

    Jobs may share a card, but a job that has just started is still loading and its memory is not yet visible in the
    free-memory history, so no second job is placed on that card until the first one has settled."""
    used = set()
    # every slot file on disk, not only the first SLOTS: launchers started under a different OPAL2_SLOTS share the dir
    infos = sorted(locks_dir().glob("slot*.json"))
    for info_path in infos:
        lock_path = info_path.with_suffix(".lock")
        if info_path == own_info or not info_path.exists():
            continue
        fh = open(lock_path, "a+")
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh, fcntl.LOCK_UN)  # nobody holds it: stale info
        except BlockingIOError:
            try:
                info = json.loads(info_path.read_text())
                if info.get("gpu") is not None:
                    since = time.mktime(time.strptime(info["since"], "%Y-%m-%d %H:%M:%S"))
                    if time.time() - since < settle_s:
                        used.add(int(info["gpu"]))
            except (ValueError, OSError):
                pass
        finally:
            fh.close()
    return used


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--min-free-gb", type=float, default=20.0)
    p.add_argument("--window", type=float, default=15.0, help="minutes of free-memory history required")
    p.add_argument("--sample", type=int, default=30, help="seconds between free-memory samples")
    p.add_argument("--mem-gb", type=float, default=14.0, help="PyTorch memory cap passed to the job")
    p.add_argument("--poll", type=int, default=60, help="seconds to wait before a retry")
    p.add_argument("--max-retries", type=int, default=100)
    p.add_argument("--max-failures", type=int, default=2, help="non-retryable failures before giving up")
    p.add_argument("--gpu", type=int, default=None, help="pin to one allowed card")
    p.add_argument("--not-with-training", action="store_true", help="never start on a card running our training")
    p.add_argument("cmd", nargs=argparse.REMAINDER)
    args = p.parse_args(argv)
    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        raise SystemExit("no command")
    if args.gpu is not None and args.gpu in FORBIDDEN:
        raise SystemExit(f"GPU {args.gpu} is not to be used (OPAL2_FORBIDDEN_GPUS)")
    cards = [args.gpu] if args.gpu is not None else allowed_gpus()
    need_samples = max(1, int(args.window * 60 / args.sample))

    stop_requested = []
    child = {"proc": None}

    def on_stop(signum, _frame):
        stop_requested.append(signum)
        proc = child["proc"]
        if proc is not None:
            try:
                proc.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                pass

    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, on_stop)

    slot_fh, info_path = acquire_slot(args.name, args.poll, stop_requested)
    select_lock = locks_dir() / "select.lock"
    history = {g: deque(maxlen=need_samples) for g in cards}
    retries = failures = 0
    last_msg = 0.0
    try:
        while not stop_requested:
            gpu = None
            with open(select_lock, "a+") as lk:
                fcntl.flock(lk, fcntl.LOCK_EX)
                busy = gpus_of_other_slots(info_path, args.window * 60 + 300) | gpus_over_group_cap(info_path)
                if args.not_with_training:
                    busy |= our_training_gpus(info_path)
                free = free_memory_mb()
                ok = []
                if free is None:  # no reading this time: keep the history as it is, start nothing, look again later
                    print(f"[{now()}] {args.name}: nvidia-smi did not answer; trying again", flush=True)
                else:
                    for g in cards:
                        history[g].append(free.get(g, 0))
                    ok = [g for g in cards if g not in busy and len(history[g]) == need_samples
                          and min(history[g]) >= args.min_free_gb * 1024]
                if ok:
                    gpu = max(ok, key=lambda g: (min(history[g]), free[g]))
                    write_json(info_path, {"name": args.name, "gpu": gpu, "pid": os.getpid(), "since": now()})
            if gpu is None:
                if time.time() - last_msg > 600:
                    shown = {g: (min(history[g]) if history[g] else None, len(history[g])) for g in cards}
                    print(f"[{now()}] {args.name}: waiting for a card with >= {args.min_free_gb:g} GB free for "
                          f"{args.window:g} min; (min MiB, samples) {shown}", flush=True)
                    last_msg = time.time()
                time.sleep(args.sample)
                continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(gpu),
                       OPAL2_PHYSICAL_GPU=str(gpu), OPAL2_MEM_FRAC=f"{min(0.95, args.mem_gb * 1024 / 40960):.3f}")
            print(f"[{now()}] {args.name}: start on GPU {gpu} (min free {min(history[gpu])} MiB over "
                  f"{args.window:g} min), attempt {retries + failures + 1}", flush=True)
            proc = subprocess.Popen(cmd, env=env, pass_fds=(slot_fh.fileno(),), preexec_fn=_die_with_launcher)
            child["proc"] = proc
            write_json(info_path, {"name": args.name, "gpu": gpu, "pid": os.getpid(), "child_pid": proc.pid,
                                   "since": now()})
            rc = proc.wait()
            child["proc"] = None
            write_json(info_path, {"name": args.name, "gpu": None, "pid": os.getpid(), "since": now()})
            for g in cards:  # our own job was in the history; start the window again
                history[g].clear()
            if rc == 0:
                print(f"[{now()}] {args.name}: finished", flush=True)
                return 0
            if stop_requested or rc == EXIT_STOPPED:
                print(f"[{now()}] {args.name}: stopped (exit code {rc})", flush=True)
                return EXIT_STOPPED
            if rc == EXIT_RETRY:
                retries += 1
                if retries > args.max_retries:
                    print(f"[{now()}] {args.name}: too many retries", flush=True)
                    return rc
                print(f"[{now()}] {args.name}: retryable exit; waiting for a card again", flush=True)
            else:
                failures += 1
                print(f"[{now()}] {args.name}: exit code {rc} (failure {failures}/{args.max_failures})", flush=True)
                if failures >= args.max_failures:
                    return rc
            time.sleep(args.poll)
        return EXIT_STOPPED
    finally:
        slot_fh.close()  # no explicit unlock: a still-running job keeps the inherited lock


if __name__ == "__main__":
    sys.exit(main())
