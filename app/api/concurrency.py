"""
Concurrency guards for hot-path endpoints.

`max_concurrent_pipelines` is declared in settings but was never enforced
before — a burst of 50 simultaneous /chat requests would all start
embedding + LLM calls in parallel and OOM the 1.5 GB uvicorn worker.
This module turns the setting into a real asyncio.Semaphore and exposes
two helpers:

  - `acquire_pipeline_slot()` for non-streaming endpoints: returns the
    semaphore, release in `finally`.
  - `acquire_pipeline_slot_or_503()`: for streaming endpoints that need
    the slot held for the entire SSE lifetime. Returns a release
    callable so the generator's `finally` can let go when the stream
    ends or the client disconnects.

A 5s acquire timeout matches the original setting; on saturation the
route returns 503 with `Retry-After: 5` so clients back off cleanly
instead of queueing invisibly.
"""
from __future__ import annotations

import asyncio
import os
from typing import Callable

from fastapi import HTTPException, status

from app.config.settings import get_settings

_settings = get_settings()
_pipeline_sem: asyncio.Semaphore = asyncio.Semaphore(_settings.max_concurrent_pipelines)
_MAX_CONCURRENT_PER_USER = 3
_user_active_slots: dict[str, int] = {}

# Pipeline semaphore is in-process. Scaling to multiple uvicorn workers
# (--workers 2 or more) would multiply the effective concurrency gate
# (e.g. 2 workers * 24 = 48 in-flight LLM calls), which the 8 GB host
# cannot sustain and which silently defeats the safety margin of
# `max_concurrent_pipelines`. Fail loud at startup instead.
_workers_env = os.getenv("WEB_CONCURRENCY", "1")
if _workers_env not in ("1", ""):
    raise RuntimeError(
        f"Pipeline semaphore is in-process; WEB_CONCURRENCY must be 1, "
        f"got {_workers_env!r}. Set in docker-compose command or move "
        f"semaphore to a Redis token-bucket first."
    )


def _release_slot() -> None:
    """Release one permit on the pipeline semaphore."""
    _pipeline_sem.release()


def _acquire_user_slot(user_id: str | None) -> None:
    if not user_id:
        return
    active = _user_active_slots.get(user_id, 0)
    if active >= _MAX_CONCURRENT_PER_USER:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many concurrent requests. Please wait for the active response to finish.",
            headers={"Retry-After": "3"},
        )
    _user_active_slots[user_id] = active + 1


def _release_user_slot(user_id: str | None) -> None:
    if not user_id:
        return
    remaining = _user_active_slots.get(user_id, 0) - 1
    if remaining <= 0:
        _user_active_slots.pop(user_id, None)
    else:
        _user_active_slots[user_id] = remaining


async def acquire_pipeline_slot(user_id: str | None = None) -> Callable[[], None]:
    """Acquire one permit for a non-streaming CAG call.

    Returns an idempotent release callable to invoke in a `finally` block.
    """
    _acquire_user_slot(user_id)
    try:
        await asyncio.wait_for(
            _pipeline_sem.acquire(),
            timeout=_settings.pipeline_acquire_timeout_s,
        )
    except asyncio.TimeoutError as exc:
        _release_user_slot(user_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CAG pipeline is at capacity. Please retry shortly.",
            headers={"Retry-After": "5"},
        ) from exc

    released = False

    def _release_once() -> None:
        nonlocal released
        if not released:
            released = True
            _release_user_slot(user_id)
            _pipeline_sem.release()

    return _release_once


async def acquire_pipeline_slot_or_503(user_id: str | None = None) -> Callable[[], None]:
    """Acquire a permit for a streaming CAG call (SSE).

    Returns a synchronous idempotent `release` callable that the
    StreamingResponse generator MUST invoke in its `finally` block.
    """
    _acquire_user_slot(user_id)
    try:
        await asyncio.wait_for(
            _pipeline_sem.acquire(),
            timeout=_settings.pipeline_acquire_timeout_s,
        )
    except asyncio.TimeoutError as exc:
        _release_user_slot(user_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CAG pipeline is at capacity. Please retry shortly.",
            headers={"Retry-After": "5"},
        ) from exc

    released = False

    def _release_once() -> None:
        nonlocal released
        if not released:
            released = True
            _release_user_slot(user_id)
            _pipeline_sem.release()

    return _release_once
