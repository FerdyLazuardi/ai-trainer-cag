from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.config.settings import Settings


def _make_settings(**overrides):
    base = {
        "app_env": "development",
        "postgres_password": "secret-password",
        "jwt_secret": "a" * 32,
        "ADMIN_API_KEY": "k" * 16,
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)


def test_agent_log_retention_defaults_to_disabled():
    s = _make_settings()
    assert s.agent_log_retention_days == 0


@pytest.mark.parametrize("days", [0, 7, 90, 365])
def test_agent_log_retention_valid_values(days):
    s = _make_settings(AGENT_LOG_RETENTION_DAYS=days)
    assert s.agent_log_retention_days == days


@pytest.mark.parametrize("days", [-1, 1, 6, 366])
def test_agent_log_retention_invalid_values(days):
    with pytest.raises(ValidationError):
        _make_settings(AGENT_LOG_RETENTION_DAYS=days)


@pytest.mark.asyncio
async def test_prune_agent_logs_skips_when_disabled(monkeypatch):
    from app import worker

    monkeypatch.setattr(worker, "settings", SimpleNamespace(agent_log_retention_days=0))

    def fail_if_called():
        raise AssertionError("AsyncSessionLocal should not be opened when retention is disabled")

    monkeypatch.setattr(worker, "AsyncSessionLocal", fail_if_called)

    result = await worker.prune_agent_logs_cron_task()
    assert result == {
        "status": "skipped",
        "reason": "retention_disabled",
        "deleted_rows": 0,
        "retention_days": 0,
    }


@pytest.mark.asyncio
async def test_prune_agent_logs_executes_delete_when_enabled(monkeypatch):
    from app import worker

    monkeypatch.setattr(worker, "settings", SimpleNamespace(agent_log_retention_days=90))

    fake_session = AsyncMock()
    fake_session.execute.return_value = SimpleNamespace(rowcount=12)

    class _FakeSessionCtx:
        async def __aenter__(self):
            return fake_session

        async def __aexit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(worker, "AsyncSessionLocal", lambda: _FakeSessionCtx())

    result = await worker.prune_agent_logs_cron_task()
    assert result == {"status": "pruned", "deleted_rows": 12, "retention_days": 90}
    fake_session.execute.assert_awaited_once()
    fake_session.commit.assert_awaited_once()
