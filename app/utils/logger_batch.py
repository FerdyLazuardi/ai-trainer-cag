import asyncio
from contextlib import suppress
from datetime import datetime, timezone
from typing import Any, Dict

from loguru import logger
from sqlalchemy import insert

from app.database.models import AgentLog
from app.database.postgres import AsyncSessionLocal
from app.utils.pii import redact_pii

_PII_COLUMNS = ("query", "rewritten_query", "answer")

def _redact_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(entry)
    for col in _PII_COLUMNS:
        if col in out and isinstance(out[col], str):
            out[col] = redact_pii(out[col])
    return out

_VALID_LOG_COLS = {c.name for c in AgentLog.__table__.columns}
_STRING_COL_LENGTHS: dict[str, int] = {}
for _col in AgentLog.__table__.columns:
    _col_len = getattr(_col.type, "length", None)
    if isinstance(_col_len, int) and _col_len > 0:
        _STRING_COL_LENGTHS[_col.name] = _col_len


def _clean_row(log_data: Dict[str, Any]) -> Dict[str, Any]:
    cleaned: Dict[str, Any] = {}
    for k, v in log_data.items():
        if k not in _VALID_LOG_COLS:
            continue
        if isinstance(v, str):
            v = v.replace("\x00", "")
            max_len = _STRING_COL_LENGTHS.get(k)
            if max_len and len(v) > max_len:
                v = v[:max_len]
        cleaned[k] = v
    return cleaned


async def _do_insert(log_data: Dict[str, Any]):
    try:
        cleaned = _clean_row(log_data)
        async with AsyncSessionLocal() as session:
            await session.execute(insert(AgentLog).values(**cleaned))
            await session.commit()
    except Exception as e:
        logger.error(f"Failed to insert log directly to DB: {e}")


async def _do_insert_batch(rows: list[Dict[str, Any]]):
    if len(rows) == 1:
        await _do_insert(rows[0])
        return
    try:
        cleaned_rows = [_clean_row(r) for r in rows]
        async with AsyncSessionLocal() as session:
            await session.execute(insert(AgentLog), cleaned_rows)
            await session.commit()
    except Exception as e:
        logger.warning(f"Batch log insert failed ({e}); falling back to single-row insert")
        for r in rows:
            await _do_insert(r)


class BatchLogger:
    def __init__(self):
        self._queue: asyncio.Queue[Dict[str, Any]] | None = None
        self._worker: asyncio.Task | None = None

    async def start(self):
        if self._queue is not None:
            return
        self._queue = asyncio.Queue(maxsize=1000)
        self._worker = asyncio.create_task(self._run())

    async def stop(self):
        if self._queue is None:
            return
        await self._queue.join()
        if self._worker is not None:
            self._worker.cancel()
            with suppress(asyncio.CancelledError):
                await self._worker
        self._queue = None
        self._worker = None

    async def _run(self):
        assert self._queue is not None
        while True:
            first = await self._queue.get()
            batch = [first]
            while len(batch) < 50:
                try:
                    batch.append(self._queue.get_nowait())
                except asyncio.QueueEmpty:
                    break
            try:
                await _do_insert_batch(batch)
            finally:
                for _ in batch:
                    self._queue.task_done()

    async def add_log(self, log_entry: Dict[str, Any]):
        if "created_at" not in log_entry:
            log_entry["created_at"] = datetime.now(timezone.utc).isoformat()
        
        redacted = _redact_entry(log_entry)
        
        if "created_at" in redacted and isinstance(redacted["created_at"], str):
            try:
                redacted["created_at"] = datetime.fromisoformat(redacted["created_at"])
            except ValueError:
                pass

        if self._queue is None:
            await _do_insert(redacted)
            return
        await self._queue.put(redacted)

batch_logger = BatchLogger()
