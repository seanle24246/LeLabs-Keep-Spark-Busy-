# Rules block for coding agents

Paste the block below into your `CLAUDE.md`, `AGENTS.md` or equivalent so coding agents on the box queue their
heavy work instead of running it bare. Adjust the numbers (cores, memory) and paths to your machine.

---

## Compute discipline: queue it, load once

This machine has one GPU and 128 GB of memory **shared by CPU and GPU**. GPU memory is invisible to the OOM killer:
if memory runs out, the whole machine hangs and needs a power cycle. Many agents and jobs share it. Nothing heavy
runs bare.

1. **Queue everything heavy through `gpu-job`.**
   - GPU work or any model load: `gpu-job --need <peak>G -- cmd`. Overstate the peak. Exit 75 means "no room, nothing
     started": wait or use a smaller model, don't retry in a loop.
   - CPU-heavy work (2+ cores for 10+ minutes: builds, sims, encodes, scrapers): `gpu-job --need 1G --cpus N -- cmd`.
     It waits until N cores are free. Builds use `make -j N` with the same N.
   - Big or long work (over ~30 GB, or hours), or anything "whenever": submit it to the feeder instead of running it in
     the foreground: `gpu-feeder submit --id <id> --need <G> [--vllm off] --batch <name> -- cmd`, then
     `gpu-feeder wait --batch <name>`. It runs in idle gaps.
   - Benchmarks you will publish: `gpu-job --measure <secs> --fast-cores ...`, and record the load average and GPU
     utilization with the result.
2. **Containers:** dockerd starts the container, not gpu-job, so taskset, nice and the watchdog's SIGTERM don't reach
   it. Give every container `--memory`, a `--name "${GPU_JOB_LABEL}-$$"`, and a wrapper that `docker kill`s it on
   SIGTERM. Pin with `--cpuset-cpus` yourself if the docker call is inside a script. Background containers add
   `--cpu-shares 2`.
3. **Load models once.** One process per batch: load, loop over every item, write each result as it finishes so a
   restart skips finished items. Never one job per item that reloads the model.
4. **Checkpoint on SIGTERM** (save, exit 3) for anything over 15 minutes, so an eviction costs minutes, not hours.
5. **Your work always wins over filler.** Background filler on the GPU pauses within ~1 s of your request and is
   evicted if you need its memory. You never need to "clear RAM" yourself.
6. **Don't start or stop the vLLM server yourself.** Use `gpu-feeder wake` / `gpu-feeder sleep`. At night it may be
   asleep: your first request waits ~2-5 minutes while it wakes. That is not an outage.
7. **LLM traffic:** interactive use goes to `/priority/v1`, agent and batch traffic to `/v1` on the proxy. Keep
   prompts lean; many agents share one KV cache.
8. **Clean up:** delete scratch and checkpoints when a job finishes, close headless browsers, leave no idle process
   holding the GPU.
9. **Audited.** `compute-audit` samples every 5 minutes who uses CPU/GPU and whether it went through gpu-job or the
   feeder. A project with 2+ unmanaged core-hours in a day gets a notice.
