"""Run a list of commands with bounded concurrency while holding the GPU lock.

The lock is a plain file containing the task name. If it exists and names a
different task, wait (poll every --poll seconds) before starting. The lock is
removed when the queue finishes, only if it still names this task.

    python experiments/shd_clean/queue_runner.py --lock <LOCK_FILE> \
        --task esfa-clean --jobs 3 --log-dir <LOG_DIR> queue.txt

queue.txt: one command per line ('#' comments allowed); each line is run by
the shell from the repository root.
"""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def acquire(lock: Path, task: str, poll: int) -> None:
    while True:
        if lock.exists():
            owner = lock.read_text(encoding="utf-8", errors="ignore").strip()
            if owner == task:
                return
            print(f"[lock] held by '{owner}', waiting {poll}s", flush=True)
            time.sleep(poll)
            continue
        lock.write_text(task, encoding="utf-8")
        return


def release(lock: Path, task: str) -> None:
    try:
        if lock.exists() and lock.read_text(encoding="utf-8").strip() == task:
            lock.unlink()
    except OSError:
        pass


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("queue", type=Path)
    p.add_argument("--lock", type=Path, required=True)
    p.add_argument("--task", default="esfa-clean")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--poll", type=int, default=300)
    p.add_argument("--log-dir", type=Path, required=True)
    p.add_argument("--keep-lock", action="store_true", help="do not release the lock at the end")
    a = p.parse_args()
    cmds = [l.strip() for l in a.queue.read_text(encoding="utf-8").splitlines() if l.strip() and not l.strip().startswith("#")]
    a.log_dir.mkdir(parents=True, exist_ok=True)
    acquire(a.lock, a.task, a.poll)
    running = []
    i = 0
    try:
        while i < len(cmds) or running:
            running = [(pr, c, f) for pr, c, f in running if pr.poll() is None or (f.close() and False)]
            while i < len(cmds) and len(running) < a.jobs:
                log = open(a.log_dir / f"job_{a.queue.stem}_{i:03d}.log", "w", encoding="utf-8")
                log.write(cmds[i] + "\n")
                log.flush()
                pr = subprocess.Popen(cmds[i], shell=True, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                print(f"[start {i}] {cmds[i][:160]}", flush=True)
                running.append((pr, cmds[i], log))
                i += 1
            time.sleep(5)
    finally:
        if not a.keep_lock:
            release(a.lock, a.task)
    print("[queue] done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
