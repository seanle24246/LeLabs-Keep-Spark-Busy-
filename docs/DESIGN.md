# Design notes

These tools grew on one DGX Spark (GB10: 20 Arm cores, one Blackwell GPU, 128 GB of memory shared by CPU and GPU)
that runs a vLLM server around the clock plus many autonomous coding agents, image/video jobs, simulations and
benchmarks. Every rule below came from something that went wrong. Dates are kept so you can tell old lessons from
new ones.

## 1. On unified memory, an OOM wedges the box; it does not kill a process

On a discrete-GPU machine, running out of VRAM fails one CUDA allocation and running out of RAM wakes the OOM
killer. On GB10 there is one pool. GPU allocations do not show up in process RSS or in cgroup memory accounting, so:

- the kernel OOM killer cannot see the memory that is actually the problem, and cannot reclaim it;
- `MemoryMax=` / `docker --memory` limits do not cover GPU allocations;
- when the pool runs out, the whole machine hangs: no SSH, no console, hard power cycle.

So protection has to happen **before** a model is loaded, by something that knows what every job will need.
That is `gpu-job`: each job declares its peak (`--need`), and the gate admits it only if

    MemAvailable - (unclaimed reservations of running jobs) >= need + margin

A per-job watchdog then kills its own job if MemAvailable falls below a floor (default 8 GiB) while it runs.
Killing our own job early is always better than the box hanging.

2026-09-26: an agent launched a 31 GiB bf16 image-model job four times in a row into ~40 GiB free. The last one was
SIGKILLed; earlier attempts would have wedged the box without the gate.

Budget on the reference box: usable pool ~121.7 GiB. A 27B NVFP4 model in vLLM held ~35-58 GiB depending on the
KV-cache size; `free -h` "available" then sat around 30-50 GiB for everything else.

Practical rules that follow:
- Every container gets a hard `--memory`/`mem_limit` so Docker kills it instead of the kernel failing to.
- Check MemAvailable before loading any model outside vLLM, or better, never load one outside `gpu-job`.
- A 70B Q4 GGUF (~42 GB) does not load next to a resident vLLM. Stop vLLM deliberately first (night mode or a big
  phase, below).
- To really shrink vLLM, pass an explicit `--kv-cache-memory-bytes` rather than lowering
  `--gpu-memory-utilization`: on unified memory vLLM's util budget undercounts the weights, so lowering util from 0.40
  to 0.33 saved only ~2.6 GiB.

## 2. MemAvailable is not enough: the GPU driver needs truly free pages

2026-10-02: new CUDA contexts failed with `NV_ERR_NO_MEMORY` while MemAvailable said 59 GiB. MemFree was ~3 GiB;
the rest was page cache. The GB10 driver allocates from truly free pages and does not wait for page-cache reclaim.

So admission has a second test: `MemFree >= min(need, 8G) + 4G`. If it fails, `gpu-job`:
1. runs `evict-file-cache`, which calls `posix_fadvise(DONTNEED)` on big files under configured trees (model
   weights, HF cache). No root needed, nothing deleted; the data is just re-read next time. It skips the vLLM
   weights (`KSB_EVICT_KEEP`): evicting them right before a vLLM start made the start read 23 GB cold.
2. if that is not enough (root-owned cache), briefly allocates and touches anonymous memory equal to the deficit
   (+2 GiB), but only if MemAvailable stays >= 14 GiB while doing so; the kernel reclaims cache to satisfy it, then
   the memory is released. (`GPU_JOB_PRESSURE=0` turns this off.)
3. keeps MemFree at the target for the job's first 180 s, because a job that reads a big file right after admission
   refills the page cache just before it creates its CUDA context.

## 3. Reservations, and the unclaimed-reservation discount

The admission flock is held only for the few milliseconds of the decision. Admitted jobs are written to a ledger
(JSON, pruned of dead pids on every read) with their `--need`, so a job that is still loading its weights is not
forgotten by the next admission (that race was the reason for an older whole-job lock).

Counting the full `--need` of every running job double-counts: once a job has loaded, its memory already shows up
as "used" in MemAvailable. Since 2026-12-02 each reservation counts only its unclaimed part:

    unclaimed = max(0, need - (GPU memory + RssAnon + RssShmem of the job's process tree))

A still-loading job has claimed little, so it keeps nearly its whole reservation. If measuring fails for any reason
(nvidia-smi error, unattributed `[N/A]` rows), the full `--need` is counted. Errors fall on the safe side.

`GPU_JOB_MAX` (default 4) caps concurrent jobs regardless of memory.

## 4. CPU cores are queued too

2026-12-01: with many autonomous projects wanting compute, CPU-heavy work (builds, sims, docking, encodes, scrapers)
was starving interactive work. `--cpus N` queues a job until both:
- the 1-minute load average + N fits in the core count, and
- the `--cpus` of the other running gpu-jobs + N fits.

A job that waits for cores never evicts a filler for memory it does not need. `make -j N` should use the same N.

GB10 has 10 fast Cortex-X925 cores (3.9 GHz) and 10 A725 (2.8 GHz). An unpinned benchmark's speed depends on where
the scheduler puts it. `--fast-cores` reads `cpuinfo_max_freq` from sysfs and pins to the fastest set; on other
hardware it picks whatever the fastest set is (all cores if they are equal).

### Containers escape taskset and nice

dockerd starts the container's processes, not `gpu-job`, so `taskset`, `nice` and the watchdog's SIGTERM do not reach
them. Therefore:
- `--fast-cores` on a direct `docker run`/`podman run` inserts `--cpuset-cpus=<fast set>`; other docker verbs are
  refused. A docker call hidden inside `bash -c` or a script is not pinned; add `--cpuset-cpus` yourself.
- Always give containers `--memory`, a `--name` (use `$GPU_JOB_LABEL`), and a wrapper that `docker kill`s the
  container on SIGTERM.
- Background/filler containers add `--cpu-shares 2`, the container equivalent of `nice 19`.

## 5. Filler: evictable work, checkpoint on SIGTERM, exit 3

GPU utilization on a box like this is **all-or-nothing**: any vLLM work pegs the GPU at 90%+, and otherwise it sits
at ~0%. Measured daily averages swung from 87% (agents busy) to 0% (agents paused). So the gap is idle time, and the
fix is "never be idle", not "work harder".

**Never judge utilization by watts.** On GB10 the busy days averaged only ~30 W. Use `utilization.gpu`.

`gpu-feeder` keeps exactly one filler job on the GPU whenever nothing real is using it. A filler job runs as
`gpu-job --filler` at `nice 19` / idle I/O class, and:
- is admitted only when no non-filler job is running or queued (queued jobs leave a marker so nothing new jumps them);
- is **frozen** (SIGSTOP on its process group) within ~1 s when real demand appears: any vLLM request, a lane hold,
  a foreign GPU process, any non-filler gpu-job, or GPU >= 85 C; it is thawed after 20 s of quiet, so even short gaps
  between agent requests get filled. Freezing keeps its memory;
- is **evicted** by any non-filler gpu-job that cannot be admitted: SIGCONT + SIGTERM, up to `--grace` (45 s) to
  checkpoint, then SIGKILL. The newcomer then re-measures and is admitted. Filler memory behaves like page cache:
  used, but handed back on demand. Nobody has to "clear RAM" before a real job;
- has a higher watchdog floor (14 GiB) than real jobs (8 GiB), so it always goes first.

The job contract (`gpu-feeder conform` tests it: run, freeze, thaw, SIGTERM, restart, expect RESUME):
1. Declare honest peak memory.
2. Checkpoint at least every 10 minutes; the same command resumes from the checkpoint.
3. On SIGTERM: save and **exit 3** within ~30 s. Tolerate SIGSTOP/SIGCONT at any moment.
4. Print a heartbeat; a job silent for `heartbeat_min` is killed; 3 failures move it to `failed/`.
5. Write only under the feeder's `out/<family>/`; delete scratch when done.

Jobs come from **families**: `families/<name>/generate` prints JSON job specs and is called whenever that family has
fewer than 3 queued jobs, so the backlog refills itself. Families get weighted fair-share by running time, rotated
every `chunk_min`. Lessons:
- 2026-11-24: a registered gpu-job that sat at 0% GPU (a placeholder) froze the filler for 45% of a day. A non-filler
  only counts as demand while it is starting up (5 min) or actually holds >= 1 GiB of GPU memory.
- 2026-12-01: fair-share rotation kept parking several half-done jobs, each holding its checkpoint on disk, until
  `out/` hit its quota and the GPU idled ~3 h. Now started jobs resume first, and above 75% of the quota no fresh
  disk-writing job starts.
- **Co-run**: if real work only keeps the GPU under 35% busy for 2 minutes, the filler runs alongside it for 20 min,
  then freezes briefly to re-measure.

## 6. Load models once

2026-12-01: per-item jobs that each reloaded a model ran the GPU at ~35% for hours; the rest was load time. One
process per batch: load once, loop over every item, write each result as it finishes so a restart skips finished
items. Never one job per item.

## 7. Measurement lease

Benchmarks need the GPU to themselves, but must not be allowed to stall everyone. `--measure SECS`:
- has no priority: it waits for every running non-filler job to finish on its own; fillers are evicted (they
  checkpoint); it implies `--exclusive`, so background LLM lanes are held too;
- `--wait` defaults to 900 s and may be raised to 3600 s, but newcomers queue behind it only during the **last**
  900 s of that wait. So a benchmark delays others by at most 15 min of waiting plus its run;
- while it runs, every other gpu-job is refused and queues;
- hard cap SECS (60..1800): SIGTERM, then SIGKILL 10 s later, rc 124;
- if its lane hold lapses mid-run (proxy restarted, renewals failed for a full TTL), the file named by
  `GPU_JOB_HOLD_STATUS` changes from `held` to `lapsed <epoch>` and a run that would have exited 0 exits 75: a
  measurement that lost its exclusivity is "box busy, not measured".

Not excluded: foreground LLM requests and anything that bypasses gpu-job. Record utilization before and during the
run if you will publish the number, and pin with `--fast-cores`, recording the load average.

## 8. Lane holds: GPU jobs vs. LLM background lanes

`priority_proxy.py` sits in front of vLLM with a fixed number of slots and two classes:
- **foreground** (`/priority/v1`, or header `x-priority: foreground`): interactive clients. If all slots are busy,
  the newest background request is preempted (the one that has made the least progress).
- **background** (`/v1`): agents and batch work, capped one slot short of the total so foreground always finds room.

Background responses are buffered until complete, so a preempted request is cancelled upstream and transparently
retried later; the client never sees a partial stream. Measured on the reference box: 7 concurrent lanes gave
36.3 tok/s aggregate vs 27.9 at 9 (prefill is the ceiling, so more lanes lose).

`gpu-job --exclusive` takes a **hold**: a heartbeat lease (5-min TTL, renewed every 60 s) on the proxy's background
admission. New lane requests queue (not fail), running ones get `--drain` seconds to finish, then are preempted and
retried after the job. Foreground is never held. A crashed gpu-job frees the lanes within 5 minutes. `--when-idle`
instead waits until the lane pool has been empty for 60 s. Lane-holding jobs take a second lock so holds never
overlap (the proxy has a single lease). If the proxy is unreachable, the job still runs with the memory gate intact.

The admin endpoints need a token file (`PROXY_ADMIN_TOKEN_FILE` / `KSB_ADMIN_TOKEN_FILE`), because requests
forwarded by other local gateways also arrive from 127.0.0.1.

## 9. Night mode and big phases

Inside a night window (default 00:00-08:00), after `idle_min` (30) minutes with no LLM traffic and no lanes, the
feeder stops vLLM so jobs get its memory (~35 GiB on the reference box). Every request resets the idle timer, so
after a wake vLLM stays up for 30 minutes past the last request.

A request that arrives while vLLM is down is **held** by the proxy, not failed: it touches a wake file and forwards
once the upstream answers (default wait 600 s). The feeder then frees memory in a fixed order, re-measuring after
each step: freeze the filler, evict it if still short, drop file cache, stop idle containers the operator listed
(`trim_container_prefixes`), and for a foreground wake (if `foreground_wake_evicts_jobs`) SIGTERM real gpu-jobs,
biggest first. It starts vLLM, sends one warm-up request, and logs the time. At the end of the window it wakes vLLM
so the first daytime request is fast.

Costs: the first reply after a wake takes ~2 minutes (model load ~80-160 s plus warm-up); on a long conversation the
prefix cache is empty too, so add uncached prefill (a 78k-token prompt took 260-400 s once).

Rules:
- **Your start script must refuse to start without enough memory** (non-zero exit). Starting vLLM into memory a
  night job still holds wedges the box. The feeder treats a failed start as "not now" and retries.
- vLLM's own sleep mode was not usable on the reference build (level 1 leaked its pinned weight copy, level 2 left
  the MTP drafter dead), so "off" means a full stop and start.
- Never stop vLLM by hand while requests or lanes are running; the feeder checks `num_requests_running/waiting`
  and the proxy's waiters first.

**Big phases** (2026-11-27): jobs submitted with `--vllm off` are too big to share memory with vLLM. They wait until
`big_batch_min` are queued (or the oldest waited `big_max_wait_min`) and the LLM has been quiet for `big_quiet_min`;
then vLLM is stopped and they run back to back, lingering `big_linger_s` for a pipeline's next round. A background
LLM request waits for the current big job; a foreground request evicts it at once. Pipelines: write prompts with the
LLM, `gpu-feeder submit --vllm off --batch X`, `gpu-feeder wait --batch X`, QA with the LLM (it wakes on demand).

## 10. Auditing

Rules nobody checks erode. `compute-audit` samples every 5 minutes which processes use >= 1 core or the GPU, which
project (first directory under `KSB_PROJECTS_ROOT`) they run in, and whether they run under gpu-job/gpu-feeder.
It records command names only, never arguments. `--report` gives core-hours per project, managed vs unmanaged;
`--flag` appends a notice to a project's notice file (default `INBOX.md`) after 2+ unmanaged core-hours in a day.
Projects in `KSB_PRIVATE_PROJECTS` are counted but never inspected.
