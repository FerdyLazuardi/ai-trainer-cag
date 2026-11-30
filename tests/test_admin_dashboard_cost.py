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


@pytest.mark.asyncio
async def test_dashboard_sessions_paginates_and_counts_unique_users(monkeypatch):
    async def fake_run_one(sql, params=None):
        if "FROM branch_data" in sql:
            return Result(all=[])
        if "SELECT COUNT(*) FROM user_kpi_data" in sql:
            return Result(scalar=100)
        if "WITH filtered AS" in sql:
            assert params["limit"] == 25
            assert params["offset"] == 0
            return Result(all=[
                (
                    "101_budi_fo_bandung",
                    4,
                    "2026-11-30 09:00:00+07:00",
                    "NIK001",
                    "Budi Santoso",
                    "BP",
                    "Bandung",
                    "Area Jabar",
                    "Regional Jawa Barat",
                    "Jawa",
                    12,
                    9,
                ),
            ])
        raise AssertionError(sql)

    monkeypatch.setattr(admin, "_run_one", fake_run_one)
    monkeypatch.setattr(admin, "_get_cached_logs_response", lambda key: _async_return(None))
    monkeypatch.setattr(admin, "_set_cached_logs_response", lambda key, payload: _async_return(None))

    data = await admin.get_dashboard_sessions(
        date_from="2026-11-01",
        date_to="2026-11-30",
        account_type="REAL",
        search=None,
        page=1,
        limit=25,
        refresh=False,
        _="ok",
    )

    assert data["total_sessions"] == 12
    assert data["unique_users_count"] == 9
    assert data["total_headcount"] == 100
    assert len(data["sessions"]) == 1
    assert data["sessions"][0]["session_id"] == "101_budi_fo_bandung"
    assert data["sessions"][0]["turns_count"] == 4


@pytest.mark.asyncio
async def test_dashboard_classification_aggregates_server_side(monkeypatch):
    async def fake_run_one(sql, params=None):
        if "FROM branch_data" in sql:
            return Result(all=[])
        if "SELECT conversation_id, query" in sql:
            return Result(all=[
                ("101_budi_fo_bandung", "cara cek kpi saya bulan ini", "NIK001", "Budi", "BP", "Bandung", "Area Jabar", "Regional Jawa Barat", "Jawa"),
                ("102_siti_bm_medan", "cara turunin par dan npl", "NIK002", "Siti", "BM", "Medan", "Area Sumut", "Regional Sumatera Utara", "Sumatera"),
            ])
        raise AssertionError(sql)

    monkeypatch.setattr(admin, "_run_one", fake_run_one)
    monkeypatch.setattr(admin, "_get_cached_logs_response", lambda key: _async_return(None))
    monkeypatch.setattr(admin, "_set_cached_logs_response", lambda key, payload: _async_return(None))

    data = await admin.get_dashboard_classification(
        date_from=None,
        date_to=None,
        account_type="REAL",
        pulau=None,
        regional=None,
        area=None,
        point=None,
        position=None,
        search=None,
        refresh=False,
        _="ok",
    )

    assert data["total"] == 2
    assert data["unique_islands_count"] == 2
    assert set(data["filter_options"]["pulau"]) == {"Jawa", "Sumatera"}
    assert sum(c["count"] for c in data["categories"]) == 2


@pytest.mark.asyncio
async def test_dashboard_export_streams_logs_csv(monkeypatch):
    call_count = 0

    async def fake_run_one(sql, params=None):
        nonlocal call_count
        if "FROM branch_data" in sql:
            return Result(all=[])
        if "SELECT created_at, id, intent, latency_ms, query, answer" in sql:
            call_count += 1
            if call_count == 1:
                return Result(all=[
                    (
                        "2026-11-30 10:00:00+07:00",
                        42,
                        "KNOWLEDGE",
                        1200.0,
                        "apa itu par?",
                        "PAR adalah...",
                        "101_budi_fo_bandung",
                        500,
                        0.001,
                        "NIK001",
                        "Budi",
                        "BP",
                        "Bandung",
                        "Area Jabar",
                        "Regional Jawa Barat",
                        "Jawa",
                    ),
                ])
            return Result(all=[])
        raise AssertionError(sql)

    monkeypatch.setattr(admin, "_run_one", fake_run_one)

    resp = await admin.export_dashboard_csv(
        scope="logs",
        date_from=None,
        date_to=None,
        intent=None,
        search=None,
        account_type="REAL",
        pulau=None,
        regional=None,
        area=None,
        point=None,
        position=None,
        usd_to_idr=16500.0,
        _="ok",
    )

    chunks = []
    async for chunk in resp.body_iterator:
        chunks.append(chunk if isinstance(chunk, bytes) else chunk.encode("utf-8"))
    csv_text = b"".join(chunks).decode("utf-8-sig")
    assert "Timestamp,User ID,NIK / Username" in csv_text
    assert "apa itu par?" in csv_text
    assert "Budi" in csv_text


@pytest.mark.asyncio
async def test_kpi_impact_lists_active_users_with_top_topic_and_kpi(monkeypatch):
    async def fake_run_one(sql, params=None):
        if "FROM branch_data" in sql:
            return Result(all=[])
        if "FROM user_kpi_data" in sql:
            return Result(all=[
                ("NIK001", "Budi Santoso", "BP", "bandung", "2026-11", {"Skor KPI": "92%", "KPI Status": "Exceed", "point": "Bandung", "area": "Jabar 1", "regional": "Jawa Barat", "pulau": "Jawa"}),
                ("NIK002", "Ani Wijaya", "Bussines Partner", "bandung", "2026-11", {"Skor KPI": "80%", "KPI Status": "Need Improvement", "point": "Bandung", "area": "Jabar 1", "regional": "Jawa Barat", "pulau": "Jawa"}),
            ])
        if "FROM user_kpi_history" in sql:
            return Result(all=[
                ("NIK001", "Budi Santoso", "2026", "trend", "BP", "bandung", {"scores": {"OCT": "84%", "NOV": "92%"}, "avg_score": "88%"}),
                ("NIK002", "Ani Wijaya", "2026", "trend", "BP", "bandung", {"scores": {"OCT": "78%", "NOV": "80%"}, "avg_score": "79%"}),
            ])
        if "FROM agent_logs" in sql:
            return Result(all=[
                # Budi: 2 greetings + 2 KPI questions -> top topic should be KPI (not greetings!)
                ("101_budi_fo_bandung", "halo", "2026-11-10", "NIK001", "Budi Santoso", "BP", "Bandung", "Jabar 1", "Jawa Barat", "Jawa"),
                ("101_budi_fo_bandung", "pagi", "2026-11-10", "NIK001", "Budi Santoso", "BP", "Bandung", "Jabar 1", "Jawa Barat", "Jawa"),
                ("101_budi_fo_bandung", "cara cek kpi saya", "2026-11-11", "NIK001", "Budi Santoso", "BP", "Bandung", "Jabar 1", "Jawa Barat", "Jawa"),
                ("101_budi_fo_bandung", "kapan insentif kpi cair", "2026-11-12", "NIK001", "Budi Santoso", "BP", "Bandung", "Jabar 1", "Jawa Barat", "Jawa"),
                # Turnover/former FO user with typo "Bussines Partner" -> merges cleanly into "BP"
                ("205_sari_fo_bussines_partner_solo", "strategi penagihan mitra mangkir", "2026-11-12", "NIK998", "Sari FO", "Bussines Partner", "Solo", "", "", ""),
                # FO Field Collector & Field Hunter -> INCLUDED with their exact FO roles!
                ("36356_aldiko_gustianda_saputra_fo_field_collector_kuantan_tengah", "strategi penagihan mitra mangkir", "2026-09-23", "", "Aldiko Gustianda Saputra", "FO Field Collector", "KUANTAN TENGAH", "", "", ""),
                ("36357_dani_fo_field_hunter_bogor", "cara cek kpi saya", "2026-10-15", "", "Dani Hunter", "Field Hunter", "BOGOR", "", "", ""),
                # Head Office user -> EXCLUDED (not Field Office)
                ("206_rina_ho_staff", "cara cek kpi saya", "2026-11-12", "HO999", "Rina HO", "HO Staff", "", "", "", ""),
            ])
        raise AssertionError(sql)

    monkeypatch.setattr(admin, "_run_one", fake_run_one)
    monkeypatch.setattr(admin, "_get_cached_logs_response", lambda key: _async_return(None))
    monkeypatch.setattr(admin, "_set_cached_logs_response", lambda key, payload: _async_return(None))

    data = await admin.get_kpi_impact(
        month="ALL",
        role=None,
        topic=None,
        search=None,
        page=1,
        limit=25,
        refresh=False,
        _="ok",
    )

    assert data["selected_month"] == "ALL"
    # Budi (matched FO) + Sari (turnover BP) + Aldiko (Field Collector) + Dani (Field Hunter); Rina HO excluded!
    assert data["total_users"] == 4
    assert data["summary"]["total_active_users"] == 4
    assert data["summary"]["users_with_kpi"] == 1
    assert data["summary"]["active_avg_kpi"] == 92.0  # Latest actual KPI (92%), NOT YTD avg (88%)
    assert data["summary"]["non_user_avg_kpi"] == 80.0
    assert data["summary"]["kpi_gap"] == 12.0
    assert data["summary"]["active_achieved_pct"] == 100.0
    assert data["summary"]["non_user_achieved_pct"] == 0.0
    assert "Bussines Partner" not in data["filter_options"]["roles"]
    assert "BP" in data["filter_options"]["roles"]

    by_name = {u["full_name"]: u for u in data["users"]}
    budi = by_name["Budi Santoso"]
    assert budi["username"] == "NIK001"
    assert budi["role"] == "BP"
    assert budi["total_turns"] == 4
    assert budi["active_days"] == 3
    assert budi["top_topic"] == "KPI, Target & Remunerasi (Insentif / Bonus)"
    assert budi["top_topic_count"] == 2
    assert budi["kpi_score"] == 92.0
    assert budi["scores"] == {"OCT": 84.0, "NOV": 92.0}

    assert by_name["Sari FO"]["role"] == "BP"
    assert by_name["Sari FO"]["kpi_score"] is None
    assert by_name["Aldiko Gustianda Saputra"]["role"] == "Field Collector"
    assert by_name["Aldiko Gustianda Saputra"]["kpi_score"] is None
    assert by_name["Dani Hunter"]["role"] == "Field Hunter"
    assert "Rina HO" not in by_name

    csv_resp = await admin.export_kpi_impact_csv(
        month="ALL",
        role=None,
        topic=None,
        search=None,
        _="ok",
    )
    chunks = []
    async for ch in csv_resp.body_iterator:
        chunks.append(ch if isinstance(ch, bytes) else ch.encode("utf-8"))
    csv_text = b"".join(chunks).decode("utf-8-sig")
    assert "Total Tanya,Active Days,Topik Sering Ditanya" in csv_text
    assert "NIK001,Budi Santoso,BP" in csv_text
    assert "Aldiko Gustianda Saputra,Field Collector" in csv_text
    assert "Dani Hunter,Field Hunter" in csv_text
    assert "HO999" not in csv_text
