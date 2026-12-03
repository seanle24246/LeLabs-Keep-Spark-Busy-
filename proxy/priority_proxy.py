#!/usr/bin/env python3
"""Priority-aware OpenAI-compatible proxy in front of a local vLLM server.

Two lanes share a fixed number of upstream slots:
  /priority/v1/...  (or header `x-priority: foreground`)  foreground: interactive clients. Preempts the newest
                    background request when all slots are full.
  /v1/...           background: coding agents, batch work. Capped at PROXY_MAX_BACKGROUND_SLOTS so one slot stays
                    free for foreground work.

Background responses are buffered until complete. This lets a foreground
request cancel an in-flight background attempt and transparently retry the
same request after foreground work releases a slot, without leaking a partial
SSE stream to the original client.

Admin API (token in PROXY_ADMIN_TOKEN_FILE, header x-admin-token): /admin/gpu-hold?ttl=&owner= (heartbeat lease that
pauses background admission, used by `gpu-job --exclusive`), /admin/gpu-release, /admin/gpu-preempt-background.
/healthz shows slots, waiters and the hold.

Wake-on-request: if the upstream is down when a generation request arrives (gpu-feeder night mode), the request is
held, a wake file is touched for gpu-feeder, and the request is forwarded once the upstream answers.

Environment:
  PROXY_UPSTREAM                 vLLM base URL (default http://127.0.0.1:8888)
  PROXY_MAX_SLOTS                total concurrent upstream requests (default 5)
  PROXY_MAX_BACKGROUND_SLOTS     background cap (default PROXY_MAX_SLOTS - 1)
  PROXY_REQUEST_TIMEOUT          seconds (default 1800)
  PROXY_WAKE_FILE                gpu-feeder wake request file (default $KSB_FEEDER_DIR/state/wake-request)
  PROXY_WAKE_WAIT                seconds to wait for a wake (default 600)
  PROXY_ADMIN_TOKEN_FILE         admin token file (default ~/.config/keep-spark-busy/admin-token)
Run: uvicorn priority_proxy:app --host 127.0.0.1 --port 8889
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import os
import time
from dataclasses import dataclass, field

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response


# Reuse Uvicorn's configured logger so preemption decisions are visible in the
# systemd journal without installing a second handler.
LOG = logging.getLogger("uvicorn.error")


def _env(name: str, default: str) -> str:
    return os.environ.get("PROXY_" + name, default)


UPSTREAM = _env("UPSTREAM", "http://127.0.0.1:8888").rstrip("/")
MAX_SLOTS = max(1, int(_env("MAX_SLOTS", "5")))
# Background (worker-lane) admission stops one slot short of the ceiling so an
# interactive request always finds room without preempting a coding lane.
MAX_BACKGROUND_SLOTS = max(
    1,
    min(
        MAX_SLOTS,
        int(_env("MAX_BACKGROUND_SLOTS", str(max(1, MAX_SLOTS - 1)))),
    ),
)
REQUEST_TIMEOUT = max(1.0, float(_env("REQUEST_TIMEOUT", "1800")))
# Wake-on-request (2026-11-23, gpu-feeder night mode): if vLLM is asleep when a generation request arrives, hold the
# request (no slot taken), ask gpu-feeder to wake vLLM via a request file, and forward once it is up.
_FEEDER_DIR = os.path.expanduser(os.environ.get("KSB_FEEDER_DIR", "~/.local/share/keep-spark-busy/feeder"))
WAKE_FILE = os.path.expanduser(_env("WAKE_FILE", os.path.join(_FEEDER_DIR, "state", "wake-request")))
WAKE_WAIT = float(_env("WAKE_WAIT", "600"))
_UP = {"t": 0.0, "up": True}

_GENERATION_PATHS = {
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
}
_HOP_BY_HOP_HEADERS = {
    "connection",
    "content-encoding",
    "content-length",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
}


@dataclass(eq=False)
class Lease:
    lease_id: int
    foreground: bool
    started_at: float = field(default_factory=time.monotonic)
    preempt: asyncio.Event = field(default_factory=asyncio.Event)
    released: bool = False


class CapacityBroker:
    """Cooperative slot broker with foreground-first admission."""

    def __init__(self, capacity: int, background_capacity: int | None = None) -> None:
        self.capacity = max(1, capacity)
        if background_capacity is None:
            background_capacity = max(1, self.capacity - 1)
        self.background_capacity = max(1, min(self.capacity, background_capacity))
        self._condition = asyncio.Condition()
        self._active: set[Lease] = set()
        self._foreground_waiters = 0
        self._background_waiters = 0
        self._ids = itertools.count(1)
        # GPU hold: while set, background admission waits so a GPU job gets the GPU to itself.
        # A heartbeat lease -- the holder renews it; if the holder dies it lapses on its own.
        self._hold_until = 0.0
        self._hold_owner = ""
        self._hold_timer: asyncio.Task | None = None

    def _held(self) -> bool:
        return time.monotonic() < self._hold_until

    async def acquire(self, foreground: bool) -> Lease:
        if foreground:
            async with self._condition:
                self._foreground_waiters += 1
                self._request_background_preemption_locked()
                try:
                    await self._condition.wait_for(
                        lambda: len(self._active) < self.capacity
                    )
                    lease = Lease(next(self._ids), foreground=True)
                    self._active.add(lease)
                    return lease
                finally:
                    self._foreground_waiters -= 1
                    self._condition.notify_all()

        async with self._condition:
            self._background_waiters += 1
            try:
                await self._condition.wait_for(
                    lambda: (
                        len(self._active) < self.capacity
                        and self._background_active_locked() < self.background_capacity
                        and self._foreground_waiters == 0
                        and not self._held()
                    )
                )
            finally:
                self._background_waiters -= 1
            lease = Lease(next(self._ids), foreground=False)
            self._active.add(lease)
            return lease

    async def hold(self, ttl: float, owner: str) -> float:
        """Start or renew the GPU hold for ttl seconds (capped at 20 min per renewal)."""
        ttl = max(5.0, min(ttl, 1200.0))
        async with self._condition:
            fresh = not self._held()
            self._hold_until = time.monotonic() + ttl
            self._hold_owner = owner
            if self._hold_timer is None or self._hold_timer.done():
                self._hold_timer = asyncio.create_task(self._expire_hold())
        if fresh:
            LOG.info("gpu hold ON owner=%s ttl=%.0fs", owner, ttl)
        return ttl

    async def release_hold(self) -> None:
        async with self._condition:
            was = self._held()
            self._hold_until = 0.0
            self._condition.notify_all()
        if was:
            LOG.info("gpu hold OFF owner=%s", self._hold_owner)

    async def _expire_hold(self) -> None:
        # wait_for only re-checks on notify, so wake background waiters when the lease lapses.
        while True:
            remaining = self._hold_until - time.monotonic()
            if remaining <= 0:
                break
            await asyncio.sleep(min(remaining, 5.0))
        async with self._condition:
            self._condition.notify_all()
        LOG.info("gpu hold lapsed/cleared owner=%s", self._hold_owner)

    async def preempt_background(self) -> int:
        """Preempt every running background lease; they retry (and wait out the hold)."""
        async with self._condition:
            victims = [x for x in self._active if not x.foreground and not x.preempt.is_set()]
            for v in victims:
                v.preempt.set()
        if victims:
            LOG.info("gpu hold preempted %d background lease(s)", len(victims))
        return len(victims)

    async def release(self, lease: Lease) -> None:
        async with self._condition:
            if lease.released:
                return
            lease.released = True
            self._active.discard(lease)
            self._condition.notify_all()

    def _background_active_locked(self) -> int:
        return sum(not lease.foreground for lease in self._active)

    def _request_background_preemption_locked(self) -> None:
        if len(self._active) < self.capacity:
            return
        candidates = [
            lease
            for lease in self._active
            if not lease.foreground and not lease.preempt.is_set()
        ]
        if not candidates:
            return
        # All background requests have equal priority. Drop the newest one so
        # the worker with the most completed generation keeps its progress.
        victim = max(candidates, key=lambda lease: lease.started_at)
        victim.preempt.set()
        LOG.info("preempt requested for background lease=%s", victim.lease_id)

    async def snapshot(self) -> dict[str, int]:
        async with self._condition:
            return {
                "capacity": self.capacity,
                "background_capacity": self.background_capacity,
                "active": len(self._active),
                "foreground_active": sum(x.foreground for x in self._active),
                "background_active": sum(not x.foreground for x in self._active),
                "foreground_waiters": self._foreground_waiters,
                "background_waiters": self._background_waiters,
                "held": self._held(),
                "hold_remaining_s": round(max(0.0, self._hold_until - time.monotonic()), 1),
                "hold_owner": self._hold_owner if self._held() else "",
            }


class BackgroundPreempted(Exception):
    pass


broker = CapacityBroker(MAX_SLOTS, MAX_BACKGROUND_SLOTS)
app = FastAPI(title="LLM foreground-priority proxy")
_client: httpx.AsyncClient | None = None


@app.on_event("startup")
async def _startup() -> None:
    global _client
    timeout = httpx.Timeout(REQUEST_TIMEOUT, connect=10.0)
    _client = httpx.AsyncClient(timeout=timeout, trust_env=False)
    LOG.info(
        "proxy ready upstream=%s capacity=%s background_capacity=%s",
        UPSTREAM,
        MAX_SLOTS,
        MAX_BACKGROUND_SLOTS,
    )


@app.on_event("shutdown")
async def _shutdown() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


def _is_foreground(request: Request) -> bool:
    return (
        request.url.path.startswith("/priority/")
        or request.headers.get("x-priority", "").strip().lower()
        in {"foreground", "priority"}
    )


def _upstream_path(request: Request) -> str:
    path = request.url.path
    if path.startswith("/priority/"):
        path = "/" + path.removeprefix("/priority/")
    query = request.url.query
    return f"{path}?{query}" if query else path


def _forward_headers(request: Request) -> dict[str, str]:
    return {
        key: value
        for key, value in request.headers.items()
        if key.lower() not in _HOP_BY_HOP_HEADERS
        and key.lower() not in {"host", "x-priority"}
    }


def _response_headers(response: httpx.Response) -> dict[str, str]:
    return {
        key: value
        for key, value in response.headers.items()
        if key.lower() not in _HOP_BY_HOP_HEADERS
    }


async def _buffer_upstream(
    request: Request,
    body: bytes,
    lease: Lease | None,
) -> tuple[int, dict[str, str], bytes]:
    if _client is None:
        raise RuntimeError("HTTP client is not initialized")

    request_args = {
        "method": request.method,
        "url": f"{UPSTREAM}{_upstream_path(request)}",
        "headers": _forward_headers(request),
        "content": body,
    }

    async def read_response() -> tuple[int, dict[str, str], bytes]:
        async with _client.stream(**request_args) as response:
            content = bytearray()
            async for chunk in response.aiter_raw():
                content.extend(chunk)
            return response.status_code, _response_headers(response), bytes(content)

    upstream_task = asyncio.create_task(read_response())
    preempt_task = None
    try:
        if lease is None or lease.foreground:
            return await upstream_task
        preempt_task = asyncio.create_task(lease.preempt.wait())
        done, _ = await asyncio.wait(
            {upstream_task, preempt_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if upstream_task in done:
            return await upstream_task
        upstream_task.cancel()
        try:
            await upstream_task
        except asyncio.CancelledError:
            pass
        raise BackgroundPreempted
    finally:
        upstream_task.cancel()
        if preempt_task:
            preempt_task.cancel()
        await asyncio.gather(upstream_task, *([preempt_task] if preempt_task else []), return_exceptions=True)


async def _run_scheduled_request(
    request: Request,
    body: bytes,
    foreground: bool,
) -> tuple[int, dict[str, str], bytes, int]:
    preemptions = 0
    while True:
        lease = await broker.acquire(foreground=foreground)
        try:
            result = await _buffer_upstream(request, body, lease)
            return (*result, preemptions)
        except BackgroundPreempted:
            preemptions += 1
            LOG.info(
                "background lease=%s preempted; retrying after foreground work",
                lease.lease_id,
            )
        finally:
            await broker.release(lease)


async def _upstream_up() -> bool:
    if time.monotonic() - _UP["t"] < 2:
        return _UP["up"]
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            up = (await client.get(f"{UPSTREAM}/v1/models")).status_code == 200
    except httpx.HTTPError:
        up = False
    _UP.update(t=time.monotonic(), up=up)
    return up


async def _wake_upstream(foreground: bool = False) -> bool:
    if await _upstream_up():
        return True
    LOG.info("upstream asleep: asking gpu-feeder to wake vLLM")
    deadline, touched = time.monotonic() + WAKE_WAIT, 0.0
    while time.monotonic() < deadline:
        if time.monotonic() - touched > 30:
            try:
                open(WAKE_FILE, "a").close()
                if foreground:   # an interactive request: gpu-feeder may evict big renders to make room
                    open(WAKE_FILE + ".fg", "a").close()
            except OSError as exc:
                LOG.warning("cannot write wake request %s: %s", WAKE_FILE, exc)
            touched = time.monotonic()
        await asyncio.sleep(3)
        _UP["t"] = 0.0
        if await _upstream_up():
            LOG.info("upstream awake")
            return True
    return False


@app.get("/healthz")
async def healthz() -> JSONResponse:
    state = await broker.snapshot()
    return JSONResponse({"ok": True, "upstream": UPSTREAM, **state})


# --- GPU hold admin API. Local callers only: requires the token in PROXY_ADMIN_TOKEN_FILE, so requests forwarded
# by another gateway on the same host (which also arrive from 127.0.0.1) cannot toggle it. ---
ADMIN_TOKEN_FILE = os.path.expanduser(
    os.environ.get("PROXY_ADMIN_TOKEN_FILE",
                   os.environ.get("KSB_ADMIN_TOKEN_FILE", "~/.config/keep-spark-busy/admin-token")))


def _admin_ok(request: Request) -> bool:
    try:
        token = open(ADMIN_TOKEN_FILE).read().strip()
    except OSError:
        return False
    return bool(token) and request.headers.get("x-admin-token", "") == token


@app.post("/admin/gpu-hold")
async def admin_gpu_hold(request: Request) -> JSONResponse:
    if not _admin_ok(request):
        return JSONResponse(status_code=403, content={"error": "forbidden"})
    ttl = float(request.query_params.get("ttl", "300"))
    granted = await broker.hold(ttl, request.query_params.get("owner", "unknown"))
    return JSONResponse({"ok": True, "ttl": granted, **(await broker.snapshot())})


@app.post("/admin/gpu-release")
async def admin_gpu_release(request: Request) -> JSONResponse:
    if not _admin_ok(request):
        return JSONResponse(status_code=403, content={"error": "forbidden"})
    await broker.release_hold()
    return JSONResponse({"ok": True, **(await broker.snapshot())})


@app.post("/admin/gpu-preempt-background")
async def admin_gpu_preempt(request: Request) -> JSONResponse:
    if not _admin_ok(request):
        return JSONResponse(status_code=403, content={"error": "forbidden"})
    n = await broker.preempt_background()
    return JSONResponse({"ok": True, "preempted": n, **(await broker.snapshot())})


class ClientDisconnected(Exception):
    pass


async def _scheduled_until_disconnect(request, body, foreground):
    async def watch():
        while True:
            if (await request.receive())['type'] == 'http.disconnect':
                return
    work = asyncio.create_task(_run_scheduled_request(request, body, foreground))
    disconnected = asyncio.create_task(watch())
    try:
        async with asyncio.timeout(REQUEST_TIMEOUT):
            done, _ = await asyncio.wait({work, disconnected}, return_when=asyncio.FIRST_COMPLETED)
            if work in done:
                return await work
            raise ClientDisconnected()
    finally:
        work.cancel()
        disconnected.cancel()
        await asyncio.gather(work, disconnected, return_exceptions=True)


@app.api_route(
    "/{path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
)
async def proxy(request: Request, path: str) -> Response:
    del path
    body = await request.body()
    upstream_path = _upstream_path(request).split("?", 1)[0]
    scheduled = request.method == "POST" and upstream_path in _GENERATION_PATHS
    foreground = _is_foreground(request)

    if scheduled and not await _upstream_up() and not await _wake_upstream(foreground):
        return JSONResponse(
            status_code=503,
            content={"error": {"message": "local model is asleep and did not wake in time"}},
        )
    try:
        if scheduled:
            status, headers, content, preemptions = await _scheduled_until_disconnect(
                request, body, foreground
            )
        else:
            status, headers, content = await _buffer_upstream(request, body, None)
            preemptions = 0
    except ClientDisconnected:
        return Response(status_code=499)
    except (TimeoutError, httpx.TimeoutException) as exc:
        LOG.warning("upstream timeout: %s", exc)
        return JSONResponse(
            status_code=504,
            content={"error": {"message": "local model request timed out"}},
        )
    except httpx.HTTPError as exc:
        LOG.warning("upstream unavailable: %s", exc)
        return JSONResponse(
            status_code=502,
            content={"error": {"message": "local model server is unavailable"}},
        )

    headers["x-proxy-preemptions"] = str(preemptions)
    headers["x-proxy-request-class"] = "foreground" if foreground else "background"
    return Response(content=content, status_code=status, headers=headers)
