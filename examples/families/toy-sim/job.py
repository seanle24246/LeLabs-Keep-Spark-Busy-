#!/usr/bin/env python3
"""Example feeder job: a toy 1-D diffusion "simulation" that follows the job contract.

  job.py <size> <seed> [steps]

Contract (checked by `gpu-feeder conform`):
  * exit 0 = finished, exit 3 = checkpointed on SIGTERM (the feeder requeues it), anything else = failed;
  * on SIGTERM: save state and exit within ~30 s; tolerate SIGSTOP/SIGCONT at any moment;
  * the same command resumes from the checkpoint and prints a line containing RESUME;
  * print a heartbeat (PROGRESS ...) at least every few minutes; a job silent for heartbeat_min is killed;
  * write only under $KSB_FEEDER_DIR/out/<family>/ and delete scratch when done.

Replace the inner loop with real GPU work (load the model ONCE, then loop over items, checkpointing as you go).
"""
import json
import os
import random
import signal
import sys
import time

size, seed = int(sys.argv[1]), int(sys.argv[2])
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
feeder = os.path.expanduser(os.environ.get("KSB_FEEDER_DIR", "~/.local/share/keep-spark-busy/feeder"))
out = os.path.join(feeder, "out", "toy-sim")
os.makedirs(out, exist_ok=True)
ckpt = os.path.join(out, f"n{size}-s{seed}.ckpt.json")
result = os.path.join(out, f"n{size}-s{seed}.result.json")

stop = []
signal.signal(signal.SIGTERM, lambda *_: stop.append(1))


def save(step, u):
    tmp = ckpt + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"step": step, "u": u}, f)
    os.replace(tmp, ckpt)                   # atomic: a kill mid-write never corrupts the checkpoint


if os.path.exists(result):
    print("already finished", result, flush=True)
    sys.exit(0)
if os.path.exists(ckpt):
    with open(ckpt) as f:
        st = json.load(f)
    step, u = st["step"], st["u"]
    print(f"RESUME from step {step}", flush=True)
else:
    rng = random.Random(seed)
    step, u = 0, [rng.random() for _ in range(size)]

last_save = last_beat = time.time()
while step < steps:
    u = [u[i] + 0.25 * (u[i - 1] - 2 * u[i] + u[(i + 1) % size]) for i in range(size)]
    step += 1
    if stop:
        save(step, u)
        print(f"CHECKPOINT at step {step}", flush=True)
        sys.exit(3)
    now = time.time()
    if now - last_save > 60:                # checkpoint at least every 10 min; this toy does it every minute
        save(step, u)
        last_save = now
    if now - last_beat > 30:
        print(f"PROGRESS {step / steps:.3f}", flush=True)
        last_beat = now

with open(result, "w") as f:
    json.dump({"size": size, "seed": seed, "steps": steps, "mean": sum(u) / size}, f)
if os.path.exists(ckpt):
    os.remove(ckpt)                         # clean up scratch once the product exists
print("DONE", result, flush=True)
