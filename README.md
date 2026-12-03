# LeLabs-Keep-Spark-Busy

A scheduler that keeps your DGX Spark busy: run many agents and jobs on one GB10 without wedging it.

## The problem

A DGX Spark has one GB10: 20 Arm cores, one GPU and 128 GB of memory that the CPU and GPU share. A common way to
use it is a vLLM server that runs all day, plus several autonomous coding agents that send it requests and also
start their own work: image models, simulations, builds, benchmarks.

Two things go wrong.

1. **Nothing stops two agents loading models at the same time.** GPU allocations on unified memory are invisible to
   the OOM killer and to cgroup limits. When memory runs out, no process gets killed; the machine hangs and needs a
   power cycle. Two agents that each check `free -h`, see 40 GB, and each load a 30 GB model will wedge the box.
2. **The GPU sits idle between bursts.** GPU utilization is all-or-nothing: when agents send requests it is at 90%+,
   and when they pause it drops to 0%. On the box these tools come from, daily averages ranged from 87% down to 0%,
   depending on whether the agents were busy.

This repo is the scheduling stack that fixed both on that box: four small programs in plain Python, with no
database. Only the proxy and the filler run as services.

## The four pieces

| Piece | What it does |
|---|---|
| `bin/gpu-job` | Memory admission gate + watchdog. Every model load or heavy job runs as `gpu-job --need 20G -- cmd`. It admits the job only if MemAvailable minus the unclaimed reservations of running jobs covers need + margin, and only if enough pages are *truly free* for the GPU driver. It also queues CPU cores (`--cpus`), pins benchmarks to the fast cores (`--fast-cores`, including `docker run`), runs evictable filler jobs (`--filler`), gives benchmarks a measurement lease (`--measure`), and can pause LLM background lanes while a GPU job runs (`--exclusive`, `--when-idle`). |
| `bin/gpu-feeder` | Idle-GPU filler daemon. It keeps one low-priority, checkpointable job on the GPU whenever nothing real is using it, freezes it within ~1 s when real demand appears, and has it evicted (checkpoint, exit 3, requeue) when a real job needs memory. Jobs come from self-refilling *families*. Optional night mode stops vLLM when nobody has used it for 30 minutes and wakes it on the next request; big jobs can be batched into a "vLLM off" phase. |
| `proxy/priority_proxy.py` | OpenAI-compatible proxy in front of vLLM with a fixed slot count and two classes: foreground (interactive) and background (agents). Foreground preempts the newest background request, which is buffered and retried transparently. It also offers a token-protected *GPU hold* lease that `gpu-job --exclusive` uses, and it holds requests while vLLM wakes up. |
| `bin/compute-audit` | Samples every 5 minutes who uses CPU and GPU, by project, and whether it went through `gpu-job`/`gpu-feeder`. Reports core-hours managed vs unmanaged and can leave a notice for projects that skip the queue. |

Plus `bin/evict-file-cache` (drops big files' page cache without root, used by `gpu-job`), an example filler family
in `examples/families/toy-sim`, systemd user units in `systemd/`, and a rules block for coding agents in
[`docs/AGENTS.md`](docs/AGENTS.md). Why each rule exists is in [`docs/DESIGN.md`](docs/DESIGN.md).

Requirements: Linux, Python 3.11+, `nvidia-smi`. The proxy also needs `fastapi`, `uvicorn` and `httpx`. Built for
GB10, but nothing is hard-coded to it: core counts, fast cores, ports and paths come from sysfs, config or
environment variables.

## Quickstart (5 minutes)

```bash
git clone <this repo> ~/keep-spark-busy && cd ~/keep-spark-busy
export PATH="$HOME/keep-spark-busy/bin:$PATH"

# 1. Gate a job. Exit 75 = no room within --wait, nothing started.
gpu-job --need 12G --label my-sdxl -- python generate.py
gpu-job --need 1G --cpus 8 -- make -j 8          # CPU-heavy: wait for 8 free cores
gpu-job --measure 600 --need 20G --fast-cores -- python bench.py   # benchmark with the GPU to itself

# 2. Run the smoke test (temp state dir, dead proxy port, no GPU use).
tests/smoke.sh

# 3. Optional: the priority proxy in front of vLLM on :8888.
python3 -m venv .venv && .venv/bin/pip install fastapi uvicorn httpx
mkdir -p ~/.config/keep-spark-busy && head -c 24 /dev/urandom | base64 > ~/.config/keep-spark-busy/admin-token
chmod 600 ~/.config/keep-spark-busy/admin-token
cp systemd/priority-proxy.service ~/.config/systemd/user/ && systemctl --user daemon-reload
systemctl --user enable --now priority-proxy
#    interactive clients -> http://127.0.0.1:8889/priority/v1 ; agents/batch -> http://127.0.0.1:8889/v1

# 4. Optional: the filler daemon with the example family.
mkdir -p ~/.local/share/keep-spark-busy/feeder/families
cp -r examples/families/toy-sim ~/.local/share/keep-spark-busy/feeder/families/
cp config.example.json ~/.local/share/keep-spark-busy/feeder/config.json   # edit vllm_dir etc.; night mode is off
(cd examples/families/toy-sim && CONFORM_RUN_S=20 gpu-feeder conform conform.json)  # contract test
cp systemd/gpu-feeder.service ~/.config/systemd/user/ && systemctl --user daemon-reload
systemctl --user enable --now gpu-feeder
gpu-feeder status --short

# 5. Optional: the audit timer.
cp systemd/compute-audit*.{service,timer} ~/.config/systemd/user/ && systemctl --user daemon-reload
systemctl --user enable --now compute-audit.timer
compute-audit --report
```

The units assume the repo lives at `~/keep-spark-busy`; edit the paths if it does not.
Then paste [`docs/AGENTS.md`](docs/AGENTS.md) into your agents' instructions so they use the queue.

## Configuration

| Variable | Default | Used by |
|---|---|---|
| `KSB_STATE_DIR` | `~/.local/state/keep-spark-busy` | gpu-job (lock, ledger, log), gpu-feeder (samples in `logs/`), compute-audit, evict-file-cache |
| `KSB_FEEDER_DIR` | `~/.local/share/keep-spark-busy/feeder` | gpu-feeder (queue, families, config.json, out), proxy (wake file) |
| `KSB_ADMIN_TOKEN_FILE` | `~/.config/keep-spark-busy/admin-token` | gpu-job, proxy (`PROXY_ADMIN_TOKEN_FILE` overrides) |
| `GPU_JOB_PROXY` | `http://127.0.0.1:8889` | gpu-job |
| `GPU_JOB_MAX` | `4` | gpu-job: max concurrent jobs |
| `GPU_JOB_EVICT_CMD` | `bin/evict-file-cache` | gpu-job |
| `GPU_JOB_PRESSURE` | `1` | gpu-job: `0` disables the anonymous-memory reclaim step |
| `KSB_GPU_JOB` | `bin/gpu-job` | gpu-feeder |
| `KSB_EVICT_DIRS` / `KSB_EVICT_SKIP` / `KSB_EVICT_KEEP` | `~/models:~/.cache/huggingface` / none / none | evict-file-cache (colon-separated) |
| `PROXY_UPSTREAM`, `PROXY_MAX_SLOTS`, `PROXY_MAX_BACKGROUND_SLOTS`, `PROXY_REQUEST_TIMEOUT`, `PROXY_WAKE_FILE`, `PROXY_WAKE_WAIT` | `:8888`, 5, slots-1, 1800, feeder wake file, 600 | proxy |
| `KSB_PROJECTS_ROOT`, `KSB_PRIVATE_PROJECTS`, `KSB_AUDIT_EXEMPT`, `KSB_AUDIT_NOTICE_FILE`, `KSB_AUDIT_FLAG_CH`, `KSB_AUDIT_INTERVAL_MIN` | `$HOME`, none, none, `INBOX.md`, 2.0, 5 | compute-audit |

gpu-feeder's own settings (weights, thresholds, night window, vLLM start/stop commands, URLs) live in
`$KSB_FEEDER_DIR/config.json`; see `config.example.json` and `DEFAULTS` in `bin/gpu-feeder`. Each program's
`--help` lists its options.

## Writing a filler family

A family is a directory `families/<name>/` with an executable `generate` that prints one JSON job spec per line
(`id`, `need_gib`, `cmd`, `cwd`, optional `disk_gib`, `est_min`, `private`). Each job must follow the contract:
exit 0 when finished, save and exit 3 on SIGTERM, resume from its checkpoint when re-run (print `RESUME`), print
a heartbeat, and write only under `$KSB_FEEDER_DIR/out/<family>/`. `examples/families/toy-sim` is a complete,
tiny example. Give the family a weight in `config.json` (`"weights": {"toy-sim": 1}`).

## Related work

- **gpusched** (PyPI), **gpuq**, **simple_gpu_scheduler**: queue commands onto free GPUs, usually by checking
  per-GPU VRAM or utilization on multi-GPU machines.
- **gflow**: a Slurm-like job scheduler for a single machine, written in Rust.
- **task-spooler** (`ts`): the classic Unix batch queue; newer versions can assign GPUs.
- **vLLM `--scheduling-policy priority`**: orders vLLM's waiting queue by request priority. It does not cap how many
  slots a class may take, and does not preempt or retry running requests across clients.
- **NVIDIA Dynamo**: request priority hints in a distributed inference stack.
- **ConServe** (arXiv 2410.01228): co-serving latency-critical online and best-effort offline LLM requests on the
  same GPUs, with preemption and checkpointing of the offline work.

What is different here:
- **Unified-memory-aware admission.** The gate is on MemAvailable minus unclaimed reservations, plus a truly-free-page
  check for the GPU driver, not per-GPU VRAM. On GB10 there is no separate VRAM to check, and failing it hangs the box.
- **CPU-core queueing** in the same tool, with fast-core pinning that also reaches containers.
- **An evictable filler class**: background work that freezes in ~1 s and checkpoints out when real work needs memory.
- **A measurement lease**: benchmarks get the GPU to themselves without priority and with a bounded delay for others.
- **An LLM-lane hold/preempt proxy** that lets GPU jobs and agent LLM traffic take turns, and wakes a stopped vLLM.
- **Agent-facing rules** ([`docs/AGENTS.md`](docs/AGENTS.md)) and an audit, because the users are autonomous agents.

## Status

These tools ran in production on one box shared by many autonomous agents. They are small and opinionated; expect to
read the code. Paths and ports are configurable, but they have only been tested on that one machine.

MIT licensed.
