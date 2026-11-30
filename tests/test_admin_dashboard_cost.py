import pytest

from app.api.routes import admin


class Result:
    def __init__(self, *, scalar=None, one=None, all=None):
        self._scalar = scalar
        self._one = one
        self._all = all or []

    def scalar(self):
        return self._scalar

    def fetchone(self):
        return self._one

    def fetchall(self):
        return self._all


@pytest.mark.asyncio
async def test_dashboard_cost_uses_openrouter_logged_cost_only(monkeypatch):
    async def forbid_price_fetch():
        raise AssertionError("cost must come from agent_logs.or_cost")

    async def fake_run_one(sql, params=None):
        if "SUM(or_prompt_tokens)" in sql and "SUM(or_cost)" in sql and "SELECT COUNT(*)" in sql:
            return Result(one=(2, 25.0, 1000, 250, 80, 0.00042))
        if "SELECT COUNT(*)" in sql:
            return Result(scalar=2)
        if "AVG(latency_ms)" in sql:
            return Result(scalar=25.0)
        if "SUM(or_prompt_tokens)" in sql and "SUM(or_cost)" in sql:
            return Result(one=(1000, 250, 80, 0.00042))
        if "GROUP BY intent" in sql:
            return Result(all=[("KNOWLEDGE", 2)])
        if "GROUP BY DATE(created_at)" in sql:
            return Result(all=[("2026-07-06", 2)])
        if "SELECT created_at, id" in sql:
            return Result(all=[
                (
                    "2026-07-06 00:00:00+00:00",
                    2,
                    "KNOWLEDGE",
                    10.0,
                    False,
                    "q with cost",
                    "a",
                    "s1",
                    12,
                    0,
                    None,
                    None,
                    None,
                    None,
                    [],
                    100,
                    20,
                    8,
                    "google-vertex",
                    None,
                    0.00042,
                    "gen-with-cost",
                ),
                (
                    "2026-07-05 00:00:00+00:00",
                    1,
                    "KNOWLEDGE",
                    15.0,
                    False,
                    "q without cost",
                    "a",
                    "s1",
                    10,
                    0,
                    None,
                    None,
                    None,
                    None,
                    [],
                    90,
                    0,
                    6,
                    "alibaba",
                    None,
                    None,
                    None,
                ),
            ])
        if "FROM user_ltm_memories" in sql:
            return Result(all=[])
        if "percentile_cont" in sql:
            return Result(one=(10.0, 15.0, None, 0, 0))
        raise AssertionError(sql)

    monkeypatch.setattr(admin, "get_openrouter_prices", forbid_price_fetch, raising=False)
    monkeypatch.setattr(admin, "_run_one", fake_run_one)

    data = await admin.get_dashboard_logs(limit=10, _="ok")

    assert data["kpis"]["total_cost"] == 0.00042
    assert data["logs"][0]["cost"] == 0.00042
    assert data["logs"][1]["cost"] == 0.0
    assert data["logs"][0]["or_provider"] == "google-vertex"
    assert data["logs"][0]["or_generation_id"] == "gen-with-cost"


async def _async_return(val):
    return val


@pytest.mark.asyncio
async def test_dashboard_logs_applies_date_range_bounds(monkeypatch):
    seen_queries = []

    async def fake_run_one(sql, params=None):
        seen_queries.append((sql, params or {}))
        if "SUM(or_prompt_tokens)" in sql and "SELECT COUNT(*)" in sql:
            return Result(one=(1, 10.0, 100, 50, 20, 0.001))
        if "GROUP BY intent" in sql:
            return Result(all=[("KNOWLEDGE", 1)])
        if "GROUP BY DATE(created_at)" in sql:
            return Result(all=[("2026-11-15", 1)])
        if "SELECT created_at, id" in sql:
            return Result(all=[])
        if "FROM user_ltm_memories" in sql:
            return Result(all=[])
        if "percentile_cont" in sql:
            return Result(one=(10.0, 15.0, None, 0, 0))
        raise AssertionError(sql)

    monkeypatch.setattr(admin, "_run_one", fake_run_one)
    monkeypatch.setattr(admin, "_get_cached_logs_response", lambda key: _async_return(None))
    monkeypatch.setattr(admin, "_set_cached_logs_response", lambda key, payload: _async_return(None))

    data = await admin.get_dashboard_logs(
        limit=50,
        date_from="2026-11-01",
        date_to="2026-11-30",
        _="ok",
    )

    assert data["range"] == {"date_from": "2026-11-01", "date_to": "2026-11-30"}
    dated = [q for q in seen_queries if "date_from" in q[1] and "date_to" in q[1]]
    assert len(dated) == 4  # kpi, intents, trends, logs
    for sql, params in dated:
        assert "created_at >= :date_from" in sql
        assert "created_at < :date_to" in sql
        assert params["date_from"].isoformat() == "2026-11-01T00:00:00+07:00"
        assert params["date_to"].isoformat() == "2026-12-01T00:00:00+07:00"


@pytest.mark.asyncio
async def test_dashboard_logs_rejects_invalid_date():
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        await admin.get_dashboard_logs(limit=10, date_from="not-a-date", _="ok")
    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_dashboard_logs_uses_redis_cache_and_honors_refresh(monkeypatch):
    cached = {"kpis": {"total_queries": 99}, "logs": [], "intents": [], "trends": [], "users": [], "adoption": {}}
    set_calls = []

    async def forbid_db(sql, params=None):
        raise AssertionError("DB must not be queried on cache hit")

    monkeypatch.setattr(admin, "_run_one", forbid_db)
    monkeypatch.setattr(admin, "_get_cached_logs_response", lambda key: _async_return(cached))
    monkeypatch.setattr(admin, "_set_cached_logs_response", lambda key, payload: _async_return(set_calls.append(key)))

    hit = await admin.get_dashboard_logs(limit=50, date_from="2026-11-01", date_to="2026-11-30", _="ok")
    assert hit is cached
    assert set_calls == []

    db_called = False

    async def fake_run_one(sql, params=None):
        nonlocal db_called
        db_called = True
        if "SUM(or_prompt_tokens)" in sql and "SELECT COUNT(*)" in sql:
            return Result(one=(5, 10.0, 100, 50, 20, 0.001))
        if "GROUP BY intent" in sql:
            return Result(all=[])
        if "GROUP BY DATE(created_at)" in sql:
            return Result(all=[])
        if "SELECT created_at, id" in sql:
            return Result(all=[])
        if "FROM user_ltm_memories" in sql:
            return Result(all=[])
        if "percentile_cont" in sql:
            return Result(one=(0.0, 0.0, None, 0, 0))
        raise AssertionError(sql)

    monkeypatch.setattr(admin, "_run_one", fake_run_one)
    fresh = await admin.get_dashboard_logs(
        limit=50,
        date_from="2026-11-01",
        date_to="2026-11-30",
        refresh=True,
        _="ok",
    )
    assert db_called
    assert fresh["kpis"]["total_queries"] == 5
    assert set_calls == ["cag:admin:logs:v1:50:2026-11-01:2026-11-30"]
