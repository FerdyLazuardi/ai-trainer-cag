import csv
import hashlib
import io
import json
import asyncio
import base64
import secrets
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Security
from fastapi.responses import StreamingResponse
from fastapi.security.api_key import APIKeyHeader
from sqlalchemy import text

from app.config.settings import get_settings
from app.database.postgres import engine
from app.utils.query_classifier import classify_query, infer_pulau_from_regional

settings = get_settings()

router = APIRouter()

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(
    request: Request,
    api_key: str | None = Security(api_key_header),
):
    from app.api.auth import _check_brute_force_throttle, _record_auth_failure

    settings = get_settings()
    await _check_brute_force_throttle(request)
    # Constant-time compare to avoid a timing side-channel that could let an
    # attacker recover the admin key byte-by-byte. `secrets.compare_digest`
    # requires str (not None), so reject the missing-header case first —
    # APIKeyHeader(auto_error=False) yields None when the header is absent.
    if not api_key or not secrets.compare_digest(api_key, settings.admin_api_key):
        await _record_auth_failure(request)
        raise HTTPException(status_code=401, detail="Invalid API Key")
    return api_key


def _sanitize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula triggers on exported string cells."""
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return f"'{value}"
    return value


# Opaque cursor for Recent Logs pagination: base64('<created_at_iso>|<id>').
# Keyset on (created_at, id) avoids duplicates when multiple rows share a
# second-resolution timestamp and is index-friendly (created_at DESC, id DESC).
def _encode_cursor(created_at: str, row_id: int) -> str:
    raw = f"{created_at}|{row_id}".encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _decode_cursor(cursor: str) -> tuple[datetime, int] | None:
    # ponytail: SQLAlchemy text() with asyncpg passes positional params typed —
    # passing the raw ISO string raises DataError("expected datetime"). Parse
    # to a real datetime so the bound parameter survives the driver roundtrip.
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        raw = base64.urlsafe_b64decode(padded.encode()).decode()
        ts, rid = raw.split("|", 1)
        # Accept "YYYY-MM-DD HH:MM:SS.fff+ZZ:ZZ" (Postgres timestamptz default
        # format from text()) and "YYYY-MM-DDTHH:MM:SS.fff+ZZ:ZZ" (ISO).
        ts_norm = ts.replace("T", " ")
        return datetime.fromisoformat(ts_norm), int(rid)
    except Exception:
        return None


async def _run_one(sql: str, params: dict | None = None):
    """Acquire a fresh connection, run one query, return Result, close.

    The original code reused a single connection across 7 awaits, so the
    queries ran serially (each await blocks until the previous query's
    network round-trip finished). Each `_run_one` opens its own connection
    so asyncio.gather can fan them out — Postgres pool (8 base + 12 overflow)
    absorbs the burst on the X-API-Key gated admin endpoint.
    """
    async with engine.connect() as conn:
        return await conn.execute(text(sql), params or {})


def _extract_geo_from_json(data: dict | None) -> dict[str, str]:
    out = {"point": "", "area": "", "regional": "", "pulau": ""}
    if not isinstance(data, dict):
        return out
    for k, v in data.items():
        if v in (None, ""):
            continue
        kl = str(k).lower().strip()
        vs = str(v).strip()
        if not vs or vs.lower() in ("n/a", "na", "none", "null", "-"):
            continue
        if kl in ("point", "cabang") and not out["point"]:
            out["point"] = vs
        elif kl in ("area", "wilayah") and not out["area"]:
            out["area"] = vs
        elif kl in ("regional", "region") and not out["regional"]:
            out["regional"] = vs
        elif kl in ("pulau", "island") and not out["pulau"]:
            out["pulau"] = vs
    if not out["pulau"] and out["regional"]:
        out["pulau"] = infer_pulau_from_regional(out["regional"])
    return out


def _parse_session_id_meta(session_id: str) -> dict[str, str]:
    """Parse {user_id}_{fullname}_{location}_{position}_{point} from session_id."""
    if not session_id or session_id in ("Unknown", "dev_user_123") or "_" not in session_id:
        return {"full_name": "", "position": "", "point": "", "point_norm": ""}
    parts = session_id.split("_")
    role_markers = {
        "fo", "ho", "admin", "bm", "bp", "am", "rm", "hmb",
        "area", "manager", "staff", "lead", "business", "officer",
    }
    marker_idx = -1
    for i in range(1, len(parts)):
        if parts[i].lower() in role_markers:
            marker_idx = i
            break
    if marker_idx > 1:
        name_parts = [p for p in parts[1:marker_idx] if p.lower() not in ("na", "n/a")]
        full_name = " ".join(p.capitalize() for p in name_parts)
        remainder = [p for p in parts[marker_idx:] if p.lower() not in ("na", "n/a")]
        terminal_words = {
            "manager", "partner", "officer", "leader", "staff", "admin",
            "coordinator", "specialist", "analyst", "head", "lead", "trainee",
        }
        term_idx = -1
        for j, tok in enumerate(remainder):
            if tok.lower() in terminal_words:
                term_idx = j
                break
        if term_idx != -1:
            role_tokens = remainder[: term_idx + 1]
            point_tokens = remainder[term_idx + 1 :]
        else:
            role_tokens = remainder[:3]
            point_tokens = remainder[3:]
    else:
        name_parts = [p for p in parts[1:] if p.lower() not in ("na", "n/a")]
        full_name = " ".join(p.capitalize() for p in name_parts)
        role_tokens = []
        point_tokens = []

    acronyms = {"fo", "ho", "bm", "bp", "am", "rm", "hmb"}
    position = " ".join(
        t.upper() if t.lower() in acronyms else t.capitalize()
        for t in role_tokens
    )
    point = " ".join(t.upper() for t in point_tokens)
    point_norm = "".join(t.lower() for t in point_tokens)
    return {
        "full_name": full_name,
        "position": position,
        "point": point,
        "point_norm": point_norm,
    }


async def _backfill_agent_logs(updates: list[dict[str, Any]]) -> None:
    if not updates:
        return
    try:
        async with engine.begin() as conn:
            await conn.execute(
                text("""
                    UPDATE agent_logs
                    SET username = COALESCE(username, :username),
                        full_name = COALESCE(full_name, :full_name),
                        position = COALESCE(position, :position),
                        point = COALESCE(point, :point),
                        area = COALESCE(area, :area),
                        regional = COALESCE(regional, :regional),
                        pulau = COALESCE(pulau, :pulau)
                    WHERE id = :id
                """),
                updates,
            )
    except Exception:
        pass


_WIB_TZ = timezone(timedelta(hours=7))
_ADMIN_LOGS_CACHE_TTL_SECONDS = 45
_ADMIN_SESSIONS_CACHE_TTL_SECONDS = 60
_ADMIN_ANALYTICS_CACHE_TTL_SECONDS = 300
_SPREADSHEET_MEM_CACHE_TTL_SECONDS = 300.0

_branch_geo_cache: dict[str, Any] = {"expires_at": 0.0, "data": {}}
_adoption_meta_cache: dict[str, Any] = {"expires_at": 0.0, "data": {}}
_kpi_role_counts_cache: dict[str, Any] = {"expires_at": 0.0, "data": {}}
_admin_spreadsheet_ver_state: dict[str, Any] = {"version": None, "next_check_at": 0.0}


def _clear_admin_spreadsheet_caches() -> None:
    _branch_geo_cache.update({"expires_at": 0.0, "data": {}})
    _adoption_meta_cache.update({"expires_at": 0.0, "data": {}})
    _kpi_role_counts_cache.update({"expires_at": 0.0, "data": {}})
    _history_periods_cache["expires_at"] = 0.0


async def _sync_admin_spreadsheet_cache_version() -> None:
    """Invalidate in-memory admin spreadsheet caches if worker synced new data."""
    now = time.monotonic()
    if now < _admin_spreadsheet_ver_state["next_check_at"]:
        return
    _admin_spreadsheet_ver_state["next_check_at"] = now + 30.0
    try:
        from app.database.redis_client import get_redis_client
        ver = await asyncio.wait_for(get_redis_client().get("cag:spreadsheet:version"), timeout=1.0)
        if ver and _admin_spreadsheet_ver_state["version"] is not None and ver != _admin_spreadsheet_ver_state["version"]:
            _clear_admin_spreadsheet_caches()
        if ver:
            _admin_spreadsheet_ver_state["version"] = ver
    except Exception:
        pass


def _parse_date_bound(raw: str | None, *, is_end: bool) -> tuple[datetime | None, bool]:
    """Parse YYYY-MM-DD or ISO-8601 datetime bound.

    Returns (aware_datetime, is_exclusive_upper). Date-only end bounds advance
    to the next midnight WIB so the entire `date_to` calendar day is included.
    """
    if not isinstance(raw, str):
        return None, False
    s = raw.strip()
    if not s:
        return None, False
    try:
        if len(s) == 10 and s[4] == "-" and s[7] == "-":
            d = date.fromisoformat(s)
            dt = datetime(d.year, d.month, d.day, tzinfo=_WIB_TZ)
            if is_end:
                return dt + timedelta(days=1), True
            return dt, False
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=_WIB_TZ)
        return dt, False
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid date parameter '{s}'. Use YYYY-MM-DD or ISO-8601 datetime.",
        )


async def _get_cached_logs_response(cache_key: str) -> Dict[str, Any] | None:
    try:
        from app.database.redis_client import get_redis_client

        raw = await asyncio.wait_for(get_redis_client().get(cache_key), timeout=1.5)
        if raw:
            return json.loads(raw)
    except Exception:
        pass
    return None


async def _set_cached_logs_response(cache_key: str, payload: Dict[str, Any]) -> None:
    try:
        from app.database.redis_client import get_redis_client

        if cache_key.startswith(("cag:admin:kpi_impact:", "cag:admin:classification:")):
            ttl = _ADMIN_ANALYTICS_CACHE_TTL_SECONDS
        elif cache_key.startswith("cag:admin:sessions:"):
            ttl = _ADMIN_SESSIONS_CACHE_TTL_SECONDS
        else:
            ttl = _ADMIN_LOGS_CACHE_TTL_SECONDS

        await asyncio.wait_for(
            get_redis_client().set(
                cache_key,
                json.dumps(payload, default=str),
                ex=ttl,
            ),
            timeout=1.5,
        )
    except Exception:
        pass


_CHAT_WHERE = "(endpoint != 'cache_lookup' OR endpoint IS NULL)"
_REAL_USER_EXPR = (
    "CASE WHEN conversation_id ~ '^[0-9]{1,18}(_|$)' "
    "THEN CAST(split_part(conversation_id, '_', 1) AS BIGINT) > 20 "
    "ELSE FALSE END"
)

_CONSOLIDATED_DOMAINS = [
    "KPI, Target & Remunerasi (Insentif / Bonus)",
    "Portofolio, Penagihan (Collection) & Recovery Cabang",
    "Produk Pembiayaan, Proses Bisnis & Akuisisi Lapangan",
    "Kepemimpinan Cabang & Manajemen Tim (Leadership BM & AM)",
    "Sistem, Aplikasi Lapangan & Helpdesk (PST / Amartha Care)",
    "LMS, Pelatihan & Materi Pembelajaran",
    "HR, Karir, Benefit & Regulasi Kepegawaian",
    "Kepatuhan, Mitigasi Fraud & Perlindungan Nasabah (Client Protection)",
    "Simulasi Interaktif & Roleplay Lapangan (Sales & Penagihan)",
    "Budaya Perusahaan, Profil Organisasi & Personel Lapangan",
    "Interaksi Percakapan, Sapaan & Obrolan Santai (Off-Scope)",
]

_DOMAIN_SUBTOPICS_HINT: dict[str, str] = {
    "KPI, Target & Remunerasi (Insentif / Bonus)": "Pengecekan Skor, Syarat & Jadwal Pencairan Insentif, Parameter Bobot, Metrik Loan Paid & Dashboard Ranking",
    "Portofolio, Penagihan (Collection) & Recovery Cabang": "Penurunan PAR/NPL, Teknik Negosiasi Mitra Mangkir/Kabur, Flow Rate, DPD, WOB, RR & Sistem Tanggung Renteng",
    "Produk Pembiayaan, Proses Bisnis & Akuisisi Lapangan": "Modal Usaha vs GL, Prosedur UK/KL, NTB, ETB/Renewal, Pelunasan Dini (Peldin), AmarthaFin & Pelayanan Majelis",
    "Kepemimpinan Cabang & Manajemen Tim (Leadership BM & AM)": "Briefing Pagi, Penanganan BP Mangkir, Kepemimpinan Situasional, Pemetaan R1-R4 & Revamping Wilayah",
    "Sistem, Aplikasi Lapangan & Helpdesk (PST / Amartha Care)": "Alur Eskalasi Insiden PST, Troubleshooting Aplikasi BP, Input VA/Setoran & Berkas Onboarding Cabang",
    "LMS, Pelatihan & Materi Pembelajaran": "Presensi Kehadiran Pelatihan, Kuis/Post-Test, Akses Modul Amarthapedia & Troubleshooting Video Materi",
    "HR, Karir, Benefit & Regulasi Kepegawaian": "Kompensasi, Reimburse Bensin/Tol, Benefit Melahirkan, Lembur Sabtu, Hak Cuti & Promosi Assesment BM/AM",
    "Kepatuhan, Mitigasi Fraud & Perlindungan Nasabah (Client Protection)": "Mitigasi Fraud Lapangan, Fraud Joki, Pelaporan Fraud, Perlindungan Nasabah & Kode Etik",
    "Simulasi Interaktif & Roleplay Lapangan (Sales & Penagihan)": "Roleplay Pitching Sales Mitra, Penanganan Keberatan Pinjaman & Latihan Negosiasi Penagihan",
    "Budaya Perusahaan, Profil Organisasi & Personel Lapangan": "Internalisasi Nilai Budaya, Yel-Yel Amartha, Profil Pendiri, CEO & Struktur Organisasi",
    "Interaksi Percakapan, Sapaan & Obrolan Santai (Off-Scope)": "Sapaan (Greeting), Tanggapan Singkat Pengguna, Konfirmasi & Obrolan Santai di Luar Konteks",
}


def _clean_na(val: Any) -> str:
    s = str(val).strip() if val else ""
    return "" if s.lower() in ("n/a", "na", "none", "null", "-") else s


def _build_date_filter(
    date_from: str | None,
    date_to: str | None,
) -> tuple[str | None, str | None, str, dict[str, Any]]:
    norm_from = date_from.strip() if isinstance(date_from, str) and date_from.strip() else None
    norm_to = date_to.strip() if isinstance(date_to, str) and date_to.strip() else None
    start_dt, _ = _parse_date_bound(norm_from, is_end=False)
    end_dt, end_exclusive = _parse_date_bound(norm_to, is_end=True)

    clauses: list[str] = []
    params: dict[str, Any] = {}
    if start_dt is not None:
        clauses.append("AND created_at >= :date_from")
        params["date_from"] = start_dt
    if end_dt is not None:
        op = "<" if end_exclusive else "<="
        clauses.append(f"AND created_at {op} :date_to")
        params["date_to"] = end_dt
    return norm_from, norm_to, " ".join(clauses), params


def _account_type_clause(account_type: str | None) -> tuple[str, str]:
    norm = (account_type or "REAL").strip().upper() if isinstance(account_type, str) else "REAL"
    if norm == "REAL":
        return "REAL", f"AND ({_REAL_USER_EXPR})"
    if norm == "TESTING":
        return "TESTING", f"AND NOT ({_REAL_USER_EXPR})"
    return "ALL", ""


def _build_log_search_filter(
    intent: str | None,
    search: str | None,
) -> tuple[str | None, str | None, str, dict[str, Any]]:
    norm_intent = intent.strip() if isinstance(intent, str) and intent.strip() and intent.strip().upper() != "ALL" else None
    norm_search = search.strip() if isinstance(search, str) and search.strip() else None
    clauses: list[str] = []
    params: dict[str, Any] = {}
    if norm_intent:
        clauses.append("AND intent = :intent_filter")
        params["intent_filter"] = norm_intent
    if norm_search:
        clauses.append(
            "AND ("
            "query ILIKE :search_pat "
            "OR COALESCE(username, '') ILIKE :search_pat "
            "OR COALESCE(full_name, '') ILIKE :search_pat "
            "OR COALESCE(position, '') ILIKE :search_pat "
            "OR COALESCE(point, '') ILIKE :search_pat "
            "OR COALESCE(area, '') ILIKE :search_pat "
            "OR COALESCE(regional, '') ILIKE :search_pat "
            "OR COALESCE(pulau, '') ILIKE :search_pat "
            "OR COALESCE(conversation_id, '') ILIKE :search_pat"
            ")"
        )
        params["search_pat"] = f"%{norm_search}%"
    return norm_intent, norm_search, " ".join(clauses), params


@router.get("/logs", summary="Get aggregated logs for Dashboard")
async def get_dashboard_logs(
    limit: int = Query(default=100, ge=1, le=500),
    cursor: str | None = Query(default=None, description="Opaque pagination cursor from a prior response's next_cursor"),
    date_from: str | None = Query(default=None, description="Inclusive start date (YYYY-MM-DD in WIB or ISO-8601 datetime)"),
    date_to: str | None = Query(default=None, description="Inclusive end date (YYYY-MM-DD in WIB or ISO-8601 datetime)"),
    intent: str | None = Query(default=None, description="Optional intent filter (e.g. KNOWLEDGE, COACHING, ALL)"),
    search: str | None = Query(default=None, description="Optional case-insensitive search across query, user, and geo"),
    refresh: bool = Query(default=False, description="Bypass short Redis summary cache"),
    _=Depends(verify_api_key),
) -> Dict[str, Any]:
    cursor_str = cursor if isinstance(cursor, str) and cursor.strip() else None
    bypass_cache = refresh if isinstance(refresh, bool) else False

    decoded = _decode_cursor(cursor_str) if cursor_str else None
    norm_from, norm_to, date_where, date_params = _build_date_filter(date_from, date_to)
    norm_intent, norm_search, table_filter_where, table_filter_params = _build_log_search_filter(intent, search)

    cache_key: str | None = None
    if not decoded:
        base_key = f"cag:admin:logs:v1:{limit}:{norm_from or 'all'}:{norm_to or 'all'}"
        if norm_intent or norm_search:
            extra_sig = hashlib.sha1(f"{norm_intent or ''}|{norm_search or ''}".encode()).hexdigest()[:12]
            cache_key = f"{base_key}:f:{extra_sig}"
        else:
            cache_key = base_key
        if not bypass_cache:
            cached_payload = await _get_cached_logs_response(cache_key)
            if cached_payload is not None:
                return cached_payload

    # cache_lookup rows are observability events (intentional, see audit
    # 5.11) — counted in KPIs/intents/trends but NOT in Recent Logs (would
    # show the same query 3-4× as a fake routing bug).
    chat_where = _CHAT_WHERE

    # Keyset pagination: strict (created_at, id) less-than to avoid duplicates
    # on shared-second timestamps. OR form keeps it valid SQLAlchemy text()
    # (no row-value tuple binding needed).
    cursor_clause = ""
    cursor_params: dict[str, Any] = {}
    if decoded:
        cursor_clause = (
            "AND (created_at < :cursor_ts "
            "OR (created_at = :cursor_ts AND id < :cursor_id)) "
        )
        cursor_params = {"cursor_ts": decoded[0], "cursor_id": decoded[1]}

    # Fetch limit+1 to detect has_more without a separate COUNT(*).
    recent_limit = limit + 1
    filtered_total: int | None = None

    if decoded:
        logs_q = await _run_one(f"""
            SELECT created_at, id, intent, latency_ms, cache_hit, query, answer,
                   conversation_id, llm_tokens_used, chunks_retrieved,
                   faithfulness_score, needs_empathy, needs_reasoning, needs_lookup,
                   NULL::jsonb as retrieved_context, or_prompt_tokens, or_cached_tokens, or_completion_tokens, or_provider,
                   rewritten_query, or_cost, or_generation_id,
                   username, full_name, position, point, area, regional, pulau
            FROM agent_logs
            WHERE {chat_where}
              {date_where}
              {table_filter_where}
              {cursor_clause}
            ORDER BY created_at DESC, id DESC
            LIMIT :limit
        """, {"limit": recent_limit, **date_params, **table_filter_params, **cursor_params})
        kpi_row = None
        perf = None
        intents_rows = []
        trends_rows = []
        users_rows = []
    else:
        trends_date_filter = date_where if date_where else "AND created_at > NOW() - INTERVAL '30 days'"
        tasks = [
            _run_one(f"""
                SELECT COUNT(*),
                       AVG(latency_ms),
                       SUM(or_prompt_tokens),
                       SUM(or_cached_tokens),
                       SUM(or_completion_tokens),
                       SUM(or_cost)
                FROM agent_logs
                WHERE {chat_where}
                  {date_where}
            """, date_params or None),
            _run_one(
                f"SELECT intent, COUNT(*) AS count FROM agent_logs WHERE {chat_where} {date_where} GROUP BY intent",
                date_params or None,
            ),
            _run_one(f"""
                SELECT DATE(created_at) AS date, COUNT(*) AS queries
                FROM agent_logs
                WHERE {chat_where}
                  {trends_date_filter}
                GROUP BY DATE(created_at)
                ORDER BY date ASC
            """, date_params or None),
            _run_one(f"""
                SELECT created_at, id, intent, latency_ms, cache_hit, query, answer,
                       conversation_id, llm_tokens_used, chunks_retrieved,
                       faithfulness_score, needs_empathy, needs_reasoning, needs_lookup,
                       NULL::jsonb as retrieved_context, or_prompt_tokens, or_cached_tokens, or_completion_tokens, or_provider,
                       rewritten_query, or_cost, or_generation_id,
                       username, full_name, position, point, area, regional, pulau
                FROM agent_logs
                WHERE {chat_where}
                  {date_where}
                  {table_filter_where}
                ORDER BY created_at DESC, id DESC
                LIMIT :limit
            """, {"limit": recent_limit, **date_params, **table_filter_params}),
            _run_one("""
                SELECT user_id, learning_summary, updated_at
                FROM user_ltm_memories
                ORDER BY updated_at DESC
                LIMIT 100
            """),
            # Rolling-7d perf + quality. Window matters: an all-time AVG/percentile
            # is dragged for weeks by a single bad day (e.g. a cold-start/retry-storm
            # day with p95=90s), hiding that recent traffic is ~4s p95. 7d tracks
            # "how is it NOW". Latency excludes cache_lookup (no LLM); faithfulness
            # is the sampled judge score (NULL for un-evaluated turns).
            _run_one(f"""
                SELECT
                  percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)
                    FILTER (WHERE latency_ms IS NOT NULL) AS p95,
                  percentile_cont(0.99) WITHIN GROUP (ORDER BY latency_ms)
                    FILTER (WHERE latency_ms IS NOT NULL) AS p99,
                  AVG(faithfulness_score) FILTER (WHERE faithfulness_score IS NOT NULL) AS faith_avg,
                  COUNT(*) FILTER (WHERE faithfulness_score IS NOT NULL) AS faith_n,
                  COUNT(*) FILTER (WHERE faithfulness_score IS NOT NULL
                    AND faithfulness_score < :faith_min) AS faith_fail
                FROM agent_logs
                WHERE {chat_where} AND created_at > NOW() - INTERVAL '7 days'
            """, {"faith_min": settings.faithfulness_min}),
        ]
        if table_filter_where:
            tasks.append(
                _run_one(
                    f"SELECT COUNT(*) FROM agent_logs WHERE {chat_where} {date_where} {table_filter_where}",
                    {**date_params, **table_filter_params},
                )
            )
        results = await asyncio.gather(*tasks)
        kpi_q, intents_q, trends_q, logs_q, users_q, perf_q = results[:6]
        if len(results) > 6:
            filtered_total = int(results[6].scalar() or 0)
        kpi_row = kpi_q.fetchone()
        perf = perf_q.fetchone()
        intents_rows = intents_q.fetchall()
        trends_rows = trends_q.fetchall()
        users_rows = users_q.fetchall()

    total = int(kpi_row[0] or 0) if kpi_row else 0
    avg_latency = float(kpi_row[1] or 0.0) if kpi_row else 0.0
    or_prompt = int(kpi_row[2] or 0) if kpi_row else 0
    or_cached = int(kpi_row[3] or 0) if kpi_row else 0
    or_completion = int(kpi_row[4] or 0) if kpi_row else 0
    total_cost = float(kpi_row[5] or 0.0) if kpi_row else 0.0
    hit_rate = (or_cached / or_prompt * 100.0) if or_prompt > 0 else 0.0

    p95_7d = float(perf[0]) if perf and perf[0] is not None else 0.0
    p99_7d = float(perf[1]) if perf and perf[1] is not None else 0.0
    faith_avg_7d = float(perf[2]) if perf and perf[2] is not None else None
    faith_n_7d = int(perf[3]) if perf and perf[3] is not None else 0
    faith_fail_7d = int(perf[4]) if perf and perf[4] is not None else 0

    intents = [
        {"intent": str(row[0]) if row[0] else "UNKNOWN", "count": int(row[1])}
        for row in intents_rows
    ]

    trends = [
        {"date": str(row[0]), "queries": int(row[1])}
        for row in trends_rows
    ]

    log_rows = logs_q.fetchall()
    has_more = len(log_rows) > limit
    if has_more:
        log_rows = log_rows[:limit]

    # Enrich historical logs missing geo/spreadsheet fields by matching
    # session_id -> user_kpi_data (by username or full_name) & branch_data (by point_norm).
    parsed_by_row: list[dict[str, str]] = []
    lookup_names: set[str] = set()
    lookup_usernames: set[str] = set()
    lookup_points: set[str] = set()

    for row in log_rows:
        sid = str(row[7]) if row[7] else ""
        meta = _parse_session_id_meta(sid)
        parsed_by_row.append(meta)
        db_username = str(row[22]).strip() if len(row) > 22 and row[22] else ""
        db_fullname = str(row[23]).strip() if len(row) > 23 and row[23] else ""
        db_point = str(row[25]).strip() if len(row) > 25 and row[25] else ""
        db_area = str(row[26]).strip() if len(row) > 26 and row[26] else ""
        db_reg = str(row[27]).strip() if len(row) > 27 and row[27] else ""
        db_pulau = str(row[28]).strip() if len(row) > 28 and row[28] else ""
        if not db_area or not db_reg or not db_username or not db_pulau:
            if db_username:
                lookup_usernames.add(db_username)
            name_cand = (db_fullname or meta["full_name"]).lower().strip()
            if name_cand:
                lookup_names.add(name_cand)
            pt_cand = (db_point or meta["point"]).lower().replace(" ", "").replace("_", "")
            if pt_cand:
                lookup_points.add(pt_cand)

    user_by_username: dict[str, dict[str, str]] = {}
    user_by_name: dict[str, dict[str, str]] = {}
    branch_by_point: dict[str, dict[str, str]] = {}

    if lookup_usernames or lookup_names or lookup_points:
        try:
            async with engine.connect() as conn:
                if lookup_usernames or lookup_names:
                    u_res = await conn.execute(
                        text("""
                            SELECT username, full_name, role, point_norm, data
                            FROM user_kpi_data
                            WHERE username = ANY(:unames)
                               OR LOWER(full_name) = ANY(:fnames)
                        """),
                        {
                            "unames": list(lookup_usernames) or [""],
                            "fnames": list(lookup_names) or [""],
                        },
                    )
                    for ur in u_res.fetchall():
                        geo = _extract_geo_from_json(ur[4])
                        u_info = {
                            "username": str(ur[0] or ""),
                            "full_name": str(ur[1] or ""),
                            "role": str(ur[2] or ""),
                            "point_norm": str(ur[3] or ""),
                            **geo,
                        }
                        if u_info["username"]:
                            user_by_username[u_info["username"]] = u_info
                        if u_info["full_name"]:
                            user_by_name[u_info["full_name"].lower().strip()] = u_info
                        if u_info["point_norm"]:
                            lookup_points.add(u_info["point_norm"])

                if lookup_points:
                    b_res = await conn.execute(
                        text("""
                            SELECT point, point_norm, data
                            FROM branch_data
                            WHERE point_norm = ANY(:pts)
                        """),
                        {"pts": list(lookup_points)},
                    )
                    for br in b_res.fetchall():
                        geo = _extract_geo_from_json(br[2])
                        pnorm = str(br[1] or "").strip() or str(br[0] or "").lower().replace(" ", "")
                        if pnorm:
                            branch_by_point[pnorm] = {
                                "point": str(br[0] or "") or geo["point"],
                                "area": geo["area"],
                                "regional": geo["regional"],
                                "pulau": geo["pulau"],
                            }
        except Exception:
            pass

    logs = []
    backfill_updates: list[dict[str, Any]] = []

    def _clean_na(val: Any) -> str:
        s = str(val).strip() if val else ""
        return "" if s.lower() in ("n/a", "na", "none", "null", "-") else s

    for row, meta in zip(log_rows, parsed_by_row):
        row_id = int(row[1])
        db_username = _clean_na(row[22]) if len(row) > 22 else ""
        db_fullname = _clean_na(row[23]) if len(row) > 23 else ""
        db_position = _clean_na(row[24]) if len(row) > 24 else ""
        db_point = _clean_na(row[25]) if len(row) > 25 else ""
        db_area = _clean_na(row[26]) if len(row) > 26 else ""
        db_regional = _clean_na(row[27]) if len(row) > 27 else ""
        db_pulau = _clean_na(row[28]) if len(row) > 28 else ""

        u_match = (
            user_by_username.get(db_username)
            or user_by_name.get((db_fullname or meta["full_name"]).lower().strip())
            or {}
        )
        pt_norm = (
            (db_point or u_match.get("point") or meta["point"])
            .lower()
            .replace(" ", "")
            .replace("_", "")
        )
        b_match = branch_by_point.get(pt_norm) or {}

        final_username = db_username or u_match.get("username") or ""
        final_fullname = db_fullname or u_match.get("full_name") or meta["full_name"] or ""
        final_position = db_position or meta["position"] or u_match.get("role") or ""
        final_point = _clean_na(db_point or u_match.get("point") or b_match.get("point") or meta["point"] or "")
        final_area = _clean_na(db_area or u_match.get("area") or b_match.get("area") or "")
        final_regional = _clean_na(db_regional or u_match.get("regional") or b_match.get("regional") or "")
        final_pulau = _clean_na(db_pulau or u_match.get("pulau") or b_match.get("pulau") or "")
        if not final_pulau and final_regional:
            final_pulau = infer_pulau_from_regional(final_regional)

        if (
            (final_point and not db_point)
            or (final_area and not db_area)
            or (final_regional and not db_regional)
            or (final_username and not db_username)
            or (final_pulau and not db_pulau)
        ):
            backfill_updates.append({
                "id": row_id,
                "username": final_username[:64] or None,
                "full_name": final_fullname[:255] or None,
                "position": final_position[:128] or None,
                "point": final_point[:64] or None,
                "area": final_area[:64] or None,
                "regional": final_regional[:64] or None,
                "pulau": final_pulau[:64] or None,
            })

        raw_query = str(row[5]) if row[5] else ""
        topic_info = classify_query(raw_query)

        logs.append({
            "created_at": str(row[0]),
            "intent": str(row[2]) if row[2] else "UNKNOWN",
            "latency_ms": float(row[3]) if row[3] is not None else 0.0,
            "cache_hit": bool(row[4]),
            "query": raw_query,
            "answer": str(row[6]) if row[6] else "",
            "session_id": str(row[7]) if row[7] else "Unknown",
            "tokens": (
                f"{int(row[8]):,}" if row[8] else "—"
            ) if row[8] is not None else "—",
            "tokens_raw": int(row[8]) if row[8] is not None else 0,
            "retrieved": int(row[9]) if row[9] is not None else 0,
            "faithfulness": float(row[10]) if row[10] is not None else None,
            "empathy": float(row[11]) if row[11] is not None else None,
            "reasoning": float(row[12]) if row[12] is not None else None,
            "lookup": float(row[13]) if row[13] is not None else None,
            "retrieved_context": row[14] if row[14] is not None else [],
            "or_prompt_tokens": int(row[15]) if row[15] is not None else 0,
            "or_cached_tokens": int(row[16]) if row[16] is not None else 0,
            "or_completion_tokens": int(row[17]) if row[17] is not None else 0,
            "or_provider": str(row[18]) if row[18] else "",
            "rewritten_query": str(row[19]) if len(row) > 19 and row[19] else None,
            "cost": float(row[20]) if len(row) > 20 and row[20] is not None else 0.0,
            "or_generation_id": str(row[21]) if len(row) > 21 and row[21] else None,
            "username": final_username,
            "full_name": final_fullname,
            "position": final_position,
            "point": final_point,
            "area": final_area,
            "regional": final_regional,
            "pulau": final_pulau,
            "topic_category": topic_info["category"],
            "subtopic": topic_info["subtopic"],
        })

    if backfill_updates:
        asyncio.create_task(_backfill_agent_logs(backfill_updates))

    next_cursor = None
    if has_more and log_rows:
        last = log_rows[-1]
        next_cursor = _encode_cursor(str(last[0]), int(last[1]))

    users = [
        {
            "user_id": str(row[0]),
            "learning_summary": str(row[1]) if row[1] else "",
            "updated_at": str(row[2]),
        }
        for row in users_rows
    ]

    adoption_meta: dict[str, Any] = {}
    if not decoded:
        await _sync_admin_spreadsheet_cache_version()
        now_adopt = time.monotonic()
        if (
            not bypass_cache
            and _adoption_meta_cache["data"]
            and now_adopt < _adoption_meta_cache["expires_at"]
        ):
            adoption_meta = _adoption_meta_cache["data"]
        else:
            try:
                async with engine.connect() as conn:
                    pt_hc_res = await conn.execute(
                        text("""
                            SELECT point_norm, COUNT(*)
                            FROM user_kpi_data
                            WHERE point_norm IS NOT NULL AND point_norm != '' AND LOWER(point_norm) NOT IN ('na', 'n/a')
                            GROUP BY point_norm
                        """)
                    )
                    role_hc_res = await conn.execute(
                        text("""
                            SELECT COALESCE(role, 'UNKNOWN'), COUNT(*)
                            FROM user_kpi_data
                            GROUP BY role
                        """)
                    )
                    roster_res = await conn.execute(
                        text("""
                            SELECT
                                UPPER(TRIM(COALESCE(data->>'pulau', data->>'Pulau', ''))) AS pulau,
                                UPPER(TRIM(COALESCE(data->>'regional', data->>'Regional', ''))) AS regional,
                                UPPER(TRIM(COALESCE(data->>'area', data->>'Area', ''))) AS area,
                                UPPER(TRIM(COALESCE(data->>'point', data->>'Point', ''))) AS point,
                                COALESCE(role, 'UNKNOWN') AS role,
                                COUNT(*) AS cnt
                            FROM user_kpi_data
                            GROUP BY 1, 2, 3, 4, 5
                        """)
                    )
                    roster_groups = []
                    for rr in roster_res.fetchall():
                        roster_groups.append([
                            _clean_na(rr[0]),
                            _clean_na(rr[1]),
                            _clean_na(rr[2]),
                            _clean_na(rr[3]),
                            _clean_na(rr[4]) or "UNKNOWN",
                            int(rr[5] or 0),
                        ])
                    adoption_meta = {
                        "headcount_by_point": {str(r[0]): int(r[1]) for r in pt_hc_res.fetchall() if r[0]},
                        "headcount_by_role": {str(r[0]): int(r[1]) for r in role_hc_res.fetchall() if r[0]},
                        "roster_groups": roster_groups,
                    }
                    if adoption_meta["headcount_by_role"] or adoption_meta["roster_groups"]:
                        _adoption_meta_cache["data"] = adoption_meta
                        _adoption_meta_cache["expires_at"] = now_adopt + _SPREADSHEET_MEM_CACHE_TTL_SECONDS
            except Exception:
                pass

    response_payload = {
        "kpis": {
            "total_queries": total,
            "avg_latency": avg_latency,
            "hit_rate": hit_rate,
            "or_prompt_tokens": or_prompt,
            "or_cached_tokens": or_cached,
            "or_completion_tokens": or_completion,
            "total_cost": total_cost,
            "p95_latency_7d": p95_7d,
            "p99_latency_7d": p99_7d,
            "faithfulness_avg_7d": faith_avg_7d,
            "faithfulness_n_7d": faith_n_7d,
            "faithfulness_fail_7d": faith_fail_7d,
        },
        "intents": intents,
        "trends": trends,
        "logs": logs,
        "filtered_total": filtered_total if filtered_total is not None else total,
        "next_cursor": next_cursor,
        "users": users,
        "adoption": adoption_meta,
        "range": {
            "date_from": norm_from,
            "date_to": norm_to,
        },
    }

    if cache_key is not None:
        await _set_cached_logs_response(cache_key, response_payload)

    return response_payload


async def _load_branch_geo_lookup() -> dict[str, dict[str, str]]:
    await _sync_admin_spreadsheet_cache_version()
    now = time.monotonic()
    if _branch_geo_cache["data"] and now < _branch_geo_cache["expires_at"]:
        return _branch_geo_cache["data"]

    lookup: dict[str, dict[str, str]] = {}
    try:
        res = await _run_one("SELECT point, point_norm, data FROM branch_data")
        for br in res.fetchall():
            geo = _extract_geo_from_json(br[2])
            pnorm = str(br[1] or "").strip() or str(br[0] or "").lower().replace(" ", "").replace("_", "")
            if pnorm:
                lookup[pnorm] = {
                    "point": str(br[0] or "") or geo["point"],
                    "area": geo["area"],
                    "regional": geo["regional"],
                    "pulau": geo["pulau"],
                }
        if lookup:
            _branch_geo_cache["data"] = lookup
            _branch_geo_cache["expires_at"] = now + _SPREADSHEET_MEM_CACHE_TTL_SECONDS
    except Exception:
        pass
    return lookup


def _resolve_row_user_geo(
    session_id: str,
    username: Any,
    full_name: Any,
    position: Any,
    point: Any,
    area: Any,
    regional: Any,
    pulau: Any,
    branch_lookup: dict[str, dict[str, str]],
) -> dict[str, str]:
    meta = _parse_session_id_meta(session_id)
    db_username = _clean_na(username)
    db_fullname = _clean_na(full_name)
    db_position = _clean_na(position)
    db_point = _clean_na(point)
    db_area = _clean_na(area)
    db_regional = _clean_na(regional)
    db_pulau = _clean_na(pulau)

    pt_raw = db_point or meta["point"]
    pt_norm = pt_raw.lower().replace(" ", "").replace("_", "").replace("-", "")
    b_match = branch_lookup.get(pt_norm) or {}

    final_point = _clean_na(db_point or b_match.get("point") or meta["point"])
    final_area = _clean_na(db_area or b_match.get("area"))
    final_regional = _clean_na(db_regional or b_match.get("regional"))
    final_pulau = _clean_na(db_pulau or b_match.get("pulau"))
    if not final_pulau and final_regional:
        final_pulau = infer_pulau_from_regional(final_regional)

    return {
        "username": db_username,
        "full_name": db_fullname or meta["full_name"] or "",
        "position": db_position or meta["position"] or "",
        "point": final_point,
        "area": final_area,
        "regional": final_regional,
        "pulau": final_pulau,
    }


@router.get("/logs/sessions", summary="Get paginated active user sessions from PostgreSQL")
async def get_dashboard_sessions(
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    account_type: str = Query(default="REAL"),
    search: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=25, ge=1, le=100),
    refresh: bool = Query(default=False),
    _=Depends(verify_api_key),
) -> Dict[str, Any]:
    norm_from, norm_to, date_where, date_params = _build_date_filter(date_from, date_to)
    norm_acc, acc_where = _account_type_clause(account_type)
    norm_search = search.strip() if isinstance(search, str) and search.strip() else ""
    bypass_cache = refresh if isinstance(refresh, bool) else False

    sig = hashlib.sha1(
        f"{norm_from or 'all'}|{norm_to or 'all'}|{norm_acc}|{norm_search}|{page}|{limit}".encode()
    ).hexdigest()[:16]
    cache_key = f"cag:admin:sessions:v1:{sig}"
    if not bypass_cache:
        cached = await _get_cached_logs_response(cache_key)
        if cached is not None:
            return cached

    offset = (page - 1) * limit
    search_pat = f"%{norm_search}%" if norm_search else ""

    sessions_sql = f"""
        WITH filtered AS (
            SELECT
                COALESCE(NULLIF(TRIM(conversation_id), ''), 'Unknown') AS session_id,
                created_at, id, username, full_name, position, point, area, regional, pulau
            FROM agent_logs
            WHERE {_CHAT_WHERE}
              {date_where}
              {acc_where}
        ),
        grouped AS (
            SELECT
                session_id,
                COUNT(*) AS turns_count,
                MAX(created_at) AS latest_activity,
                (ARRAY_AGG(username ORDER BY created_at DESC, id DESC) FILTER (WHERE username IS NOT NULL AND username != ''))[1] AS username,
                (ARRAY_AGG(full_name ORDER BY created_at DESC, id DESC) FILTER (WHERE full_name IS NOT NULL AND full_name != ''))[1] AS full_name,
                (ARRAY_AGG(position ORDER BY created_at DESC, id DESC) FILTER (WHERE position IS NOT NULL AND position != ''))[1] AS position,
                (ARRAY_AGG(point ORDER BY created_at DESC, id DESC) FILTER (WHERE point IS NOT NULL AND point != ''))[1] AS point,
                (ARRAY_AGG(area ORDER BY created_at DESC, id DESC) FILTER (WHERE area IS NOT NULL AND area != ''))[1] AS area,
                (ARRAY_AGG(regional ORDER BY created_at DESC, id DESC) FILTER (WHERE regional IS NOT NULL AND regional != ''))[1] AS regional,
                (ARRAY_AGG(pulau ORDER BY created_at DESC, id DESC) FILTER (WHERE pulau IS NOT NULL AND pulau != ''))[1] AS pulau
            FROM filtered
            GROUP BY session_id
        ),
        searched AS (
            SELECT *,
                CASE
                    WHEN COALESCE(username, '') != '' THEN 'u:' || LOWER(username)
                    WHEN session_id ~ '^[0-9]{1,18}(_|$)' THEN 'id:' || split_part(session_id, '_', 1)
                    ELSE 's:' || session_id
                END AS user_key
            FROM grouped
            WHERE (:search_pat = '' OR (
                session_id ILIKE :search_pat
                OR COALESCE(username, '') ILIKE :search_pat
                OR COALESCE(full_name, '') ILIKE :search_pat
                OR COALESCE(position, '') ILIKE :search_pat
                OR COALESCE(point, '') ILIKE :search_pat
                OR COALESCE(area, '') ILIKE :search_pat
                OR COALESCE(regional, '') ILIKE :search_pat
                OR COALESCE(pulau, '') ILIKE :search_pat
            ))
        )
        SELECT
            session_id, turns_count, latest_activity,
            username, full_name, position, point, area, regional, pulau,
            COUNT(*) OVER() AS total_sessions,
            (SELECT COUNT(DISTINCT user_key) FROM searched) AS unique_users_count
        FROM searched
        ORDER BY latest_activity DESC
        LIMIT :limit OFFSET :offset
    """

    sess_res, hc_res, branch_lookup = await asyncio.gather(
        _run_one(
            sessions_sql,
            {**date_params, "search_pat": search_pat, "limit": limit, "offset": offset},
        ),
        _run_one("SELECT COUNT(*) FROM user_kpi_data"),
        _load_branch_geo_lookup(),
    )

    rows = sess_res.fetchall()
    total_headcount = int(hc_res.scalar() or 0)
    total_sessions = int(rows[0][10] or 0) if rows else 0
    unique_users_count = int(rows[0][11] or 0) if rows else 0

    sessions_out = []
    for r in rows:
        sid = str(r[0] or "Unknown")
        geo = _resolve_row_user_geo(sid, r[3], r[4], r[5], r[6], r[7], r[8], r[9], branch_lookup)
        sessions_out.append({
            "session_id": sid,
            "turns_count": int(r[1] or 0),
            "latest_activity": str(r[2] or ""),
            **geo,
        })

    payload = {
        "sessions": sessions_out,
        "total_sessions": total_sessions,
        "unique_users_count": unique_users_count,
        "total_headcount": total_headcount,
        "page": page,
        "limit": limit,
        "account_type": norm_acc,
        "range": {"date_from": norm_from, "date_to": norm_to},
    }
    await _set_cached_logs_response(cache_key, payload)
    return payload


@router.get("/logs/session-turns", summary="Get chronological chat turns for one session")
async def get_session_turns(
    session_id: str = Query(..., min_length=1),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    _=Depends(verify_api_key),
) -> Dict[str, Any]:
    norm_from, norm_to, date_where, date_params = _build_date_filter(date_from, date_to)
    res, branch_lookup = await asyncio.gather(
        _run_one(
            f"""
            SELECT created_at, id, intent, latency_ms, cache_hit, query, answer,
                   conversation_id, llm_tokens_used, or_cached_tokens, or_cost,
                   username, full_name, position, point, area, regional, pulau
            FROM agent_logs
            WHERE {_CHAT_WHERE}
              AND conversation_id = :session_id
              {date_where}
            ORDER BY created_at ASC, id ASC
            LIMIT 500
            """,
            {"session_id": session_id, **date_params},
        ),
        _load_branch_geo_lookup(),
    )
    rows = res.fetchall()
    turns = []
    for r in rows:
        sid = str(r[7] or session_id)
        geo = _resolve_row_user_geo(sid, r[11], r[12], r[13], r[14], r[15], r[16], r[17], branch_lookup)
        turns.append({
            "created_at": str(r[0] or ""),
            "intent": str(r[2]) if r[2] else "UNKNOWN",
            "latency_ms": float(r[3]) if r[3] is not None else 0.0,
            "cache_hit": bool(r[4]),
            "query": str(r[5] or ""),
            "answer": str(r[6] or ""),
            "session_id": sid,
            "tokens": f"{int(r[8]):,}" if r[8] else "—",
            "tokens_raw": int(r[8]) if r[8] is not None else 0,
            "or_cached_tokens": int(r[9]) if r[9] is not None else 0,
            "cost": float(r[10]) if r[10] is not None else 0.0,
            **geo,
        })
    return {
        "session_id": session_id,
        "turns": turns,
        "turns_count": len(turns),
        "range": {"date_from": norm_from, "date_to": norm_to},
    }


def _aggregate_classification_rows(
    rows: list[Any],
    branch_lookup: dict[str, dict[str, str]],
    *,
    norm_from: str | None,
    norm_to: str | None,
    norm_acc: str,
    f_pulau: str | None,
    f_regional: str | None,
    f_area: str | None,
    f_point: str | None,
    f_position: str | None,
    f_search: str,
    max_verbatims_per_cat: int,
) -> Dict[str, Any]:
    pulau_set: set[str] = set()
    regional_set: set[str] = set()
    area_set: set[str] = set()
    point_set: set[str] = set()
    position_set: set[str] = set()

    cat_aggs: dict[str, dict[str, Any]] = {
        cat: {
            "category": cat,
            "subtopic_hint": _DOMAIN_SUBTOPICS_HINT.get(cat, ""),
            "count": 0,
            "islands": {},
            "regionals": {},
            "points": {},
            "positions": {},
            "verbatim_map": {},
        }
        for cat in _CONSOLIDATED_DOMAINS
    }
    island_totals: dict[str, int] = {}
    island_regionals: dict[str, dict[str, int]] = {}
    point_totals: dict[str, dict[str, Any]] = {}
    role_totals: dict[str, int] = {}
    total = 0

    for r in rows:
        sid = str(r[0] or "Unknown")
        raw_query = str(r[1] or "").strip()
        geo = _resolve_row_user_geo(sid, r[2], r[3], r[4], r[5], r[6], r[7], r[8], branch_lookup)

        pulau_name = geo["pulau"] or "Lainnya"
        reg_name = geo["regional"] or "Lainnya"
        area_name = geo["area"] or "Lainnya"
        pt_name = geo["point"] or "Lainnya"
        role_name = geo["position"] or "Field Staff"
        user_name = geo["full_name"] or ""

        pulau_set.add(pulau_name)
        regional_set.add(reg_name)
        area_set.add(area_name)
        point_set.add(pt_name)
        position_set.add(role_name)

        if f_pulau and pulau_name != f_pulau:
            continue
        if f_regional and reg_name != f_regional:
            continue
        if f_area and area_name != f_area:
            continue
        if f_point and pt_name != f_point:
            continue
        if f_position and role_name != f_position:
            continue

        cat = classify_query(raw_query)["category"]
        if cat not in cat_aggs:
            cat_aggs[cat] = {
                "category": cat,
                "subtopic_hint": _DOMAIN_SUBTOPICS_HINT.get(cat, ""),
                "count": 0,
                "islands": {},
                "regionals": {},
                "points": {},
                "positions": {},
                "verbatim_map": {},
            }

        if f_search:
            if (
                f_search not in raw_query.lower()
                and f_search not in cat.lower()
                and f_search not in user_name.lower()
                and f_search not in pt_name.lower()
                and f_search not in role_name.lower()
            ):
                continue

        total += 1
        agg = cat_aggs[cat]
        agg["count"] += 1
        agg["islands"][pulau_name] = agg["islands"].get(pulau_name, 0) + 1
        agg["regionals"][reg_name] = agg["regionals"].get(reg_name, 0) + 1
        agg["points"][pt_name] = agg["points"].get(pt_name, 0) + 1
        agg["positions"][role_name] = agg["positions"].get(role_name, 0) + 1

        island_totals[pulau_name] = island_totals.get(pulau_name, 0) + 1
        role_totals[role_name] = role_totals.get(role_name, 0) + 1

        reg_bucket = island_regionals.setdefault(pulau_name, {})
        reg_bucket[reg_name] = reg_bucket.get(reg_name, 0) + 1

        pt_bucket = point_totals.get(pt_name)
        if pt_bucket is None:
            pt_bucket = {"point": pt_name, "count": 0, "area": area_name, "regional": reg_name, "pulau": pulau_name}
            point_totals[pt_name] = pt_bucket
        pt_bucket["count"] += 1

        if raw_query:
            v_entry = agg["verbatim_map"].get(raw_query)
            if v_entry is None:
                v_entry = {"query": raw_query, "count": 0, "sample_points": []}
                agg["verbatim_map"][raw_query] = v_entry
            v_entry["count"] += 1
            if pt_name and pt_name != "Lainnya" and pt_name not in v_entry["sample_points"] and len(v_entry["sample_points"]) < 3:
                v_entry["sample_points"].append(pt_name)

    sorted_cats = []
    for agg in sorted(cat_aggs.values(), key=lambda x: x["count"], reverse=True):
        v_sorted = sorted(agg["verbatim_map"].values(), key=lambda x: x["count"], reverse=True)
        sorted_cats.append({
            "category": agg["category"],
            "subtopic_hint": agg["subtopic_hint"],
            "count": agg["count"],
            "pct": round((agg["count"] / total * 100.0), 4) if total > 0 else 0.0,
            "islands": sorted(agg["islands"].items(), key=lambda x: x[1], reverse=True),
            "positions": sorted(agg["positions"].items(), key=lambda x: x[1], reverse=True),
            "verbatim_total": len(v_sorted),
            "verbatims": v_sorted[:max_verbatims_per_cat] if max_verbatims_per_cat > 0 else v_sorted,
        })

    sorted_roles = sorted(role_totals.items(), key=lambda x: x[1], reverse=True)
    sorted_islands = [
        {
            "name": isl,
            "count": cnt,
            "pct": round((cnt / total * 100.0), 2) if total > 0 else 0.0,
            "regionals": sorted(island_regionals.get(isl, {}).items(), key=lambda x: x[1], reverse=True)[:3],
        }
        for isl, cnt in sorted(island_totals.items(), key=lambda x: x[1], reverse=True)
    ]
    sorted_points = [
        {
            **info,
            "pct": round((info["count"] / total * 100.0), 2) if total > 0 else 0.0,
        }
        for pt, info in sorted(point_totals.items(), key=lambda x: x[1]["count"], reverse=True)
        if pt != "Lainnya"
    ][:10]

    return {
        "total": total,
        "account_type": norm_acc,
        "range": {"date_from": norm_from, "date_to": norm_to},
        "filter_options": {
            "pulau": sorted(pulau_set),
            "regional": sorted(regional_set),
            "area": sorted(area_set),
            "point": sorted(point_set),
            "position": sorted(position_set),
        },
        "top_category": {
            "name": sorted_cats[0]["category"],
            "count": sorted_cats[0]["count"],
            "pct": sorted_cats[0]["pct"],
        } if sorted_cats and total > 0 else None,
        "top_role": {
            "name": sorted_roles[0][0],
            "count": sorted_roles[0][1],
            "pct": round((sorted_roles[0][1] / total * 100.0), 2),
        } if sorted_roles and total > 0 else None,
        "unique_islands_count": len([k for k in island_totals if k not in ("Lainnya", "")]),
        "unique_points_count": len([k for k in point_totals if k not in ("Lainnya", "")]),
        "categories": sorted_cats,
        "islands": sorted_islands,
        "top_points": sorted_points,
    }


async def _compute_classification_data(
    *,
    date_from: str | None,
    date_to: str | None,
    account_type: str,
    pulau: str | None,
    regional: str | None,
    area: str | None,
    point: str | None,
    position: str | None,
    search: str | None,
    max_verbatims_per_cat: int = 200,
) -> Dict[str, Any]:
    norm_from, norm_to, date_where, date_params = _build_date_filter(date_from, date_to)
    norm_acc, acc_where = _account_type_clause(account_type)

    f_pulau = pulau.strip() if isinstance(pulau, str) and pulau.strip() and pulau.strip() != "ALL" else None
    f_regional = regional.strip() if isinstance(regional, str) and regional.strip() and regional.strip() != "ALL" else None
    f_area = area.strip() if isinstance(area, str) and area.strip() and area.strip() != "ALL" else None
    f_point = point.strip() if isinstance(point, str) and point.strip() and point.strip() != "ALL" else None
    f_position = position.strip() if isinstance(position, str) and position.strip() and position.strip() != "ALL" else None
    f_search = search.strip().lower() if isinstance(search, str) and search.strip() else ""

    rows_res, branch_lookup = await asyncio.gather(
        _run_one(
            f"""
            SELECT conversation_id, query, username, full_name, position, point, area, regional, pulau
            FROM agent_logs
            WHERE {_CHAT_WHERE}
              {date_where}
              {acc_where}
            """,
            date_params or None,
        ),
        _load_branch_geo_lookup(),
    )

    raw_rows = rows_res.fetchall()
    return await asyncio.to_thread(
        _aggregate_classification_rows,
        raw_rows,
        branch_lookup,
        norm_from=norm_from,
        norm_to=norm_to,
        norm_acc=norm_acc,
        f_pulau=f_pulau,
        f_regional=f_regional,
        f_area=f_area,
        f_point=f_point,
        f_position=f_position,
        f_search=f_search,
        max_verbatims_per_cat=max_verbatims_per_cat,
    )


@router.get("/logs/classification", summary="Get server-aggregated topic & geo classification")
async def get_dashboard_classification(
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    account_type: str = Query(default="REAL"),
    pulau: str | None = Query(default=None),
    regional: str | None = Query(default=None),
    area: str | None = Query(default=None),
    point: str | None = Query(default=None),
    position: str | None = Query(default=None),
    search: str | None = Query(default=None),
    refresh: bool = Query(default=False),
    _=Depends(verify_api_key),
) -> Dict[str, Any]:
    bypass_cache = refresh if isinstance(refresh, bool) else False
    sig = hashlib.sha1(
        "|".join([
            str(date_from or "all"),
            str(date_to or "all"),
            str(account_type or "REAL").upper(),
            str(pulau or "ALL"),
            str(regional or "ALL"),
            str(area or "ALL"),
            str(point or "ALL"),
            str(position or "ALL"),
            str(search or ""),
        ]).encode()
    ).hexdigest()[:16]
    cache_key = f"cag:admin:classification:v1:{sig}"
    if not bypass_cache:
        cached = await _get_cached_logs_response(cache_key)
        if cached is not None:
            return cached

    payload = await _compute_classification_data(
        date_from=date_from,
        date_to=date_to,
        account_type=account_type,
        pulau=pulau,
        regional=regional,
        area=area,
        point=point,
        position=position,
        search=search,
        max_verbatims_per_cat=200,
    )
    await _set_cached_logs_response(cache_key, payload)
    return payload


@router.get("/logs/export", summary="Stream chat logs or classification report as CSV")
async def export_dashboard_csv(
    scope: str = Query(default="logs", pattern="^(logs|classification)$"),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    intent: str | None = Query(default=None),
    search: str | None = Query(default=None),
    account_type: str = Query(default="REAL"),
    pulau: str | None = Query(default=None),
    regional: str | None = Query(default=None),
    area: str | None = Query(default=None),
    point: str | None = Query(default=None),
    position: str | None = Query(default=None),
    usd_to_idr: float = Query(default=16500.0, gt=0),
    _=Depends(verify_api_key),
):
    today_str = datetime.now(_WIB_TZ).strftime("%Y-%m-%d")

    if scope == "classification":
        data = await _compute_classification_data(
            date_from=date_from,
            date_to=date_to,
            account_type=account_type,
            pulau=pulau,
            regional=regional,
            area=area,
            point=point,
            position=position,
            search=search,
            max_verbatims_per_cat=0,
        )
        buf = io.StringIO()
        buf.write("\ufeff")
        writer = csv.writer(buf)
        writer.writerow([
            "No",
            "Classification & Field Subtopics",
            "Frequency",
            "% Total",
            "Pulau Distribution",
            "Position Distribution",
            "Field Verbatim Queries",
        ])
        for idx, cat in enumerate(data["categories"], start=1):
            isl_text = ", ".join(k for k, _ in cat["islands"])
            pos_text = ", ".join(f"{k} ({v})" for k, v in cat["positions"])
            verb_text = "\n".join(
                f"• {v['query']} ({v['count']}x)" if v["count"] > 1 else f"• {v['query']}"
                for v in cat["verbatims"]
            )
            writer.writerow([
                idx,
                cat["category"],
                cat["count"],
                f"{cat['pct']:.2f}%",
                isl_text,
                pos_text,
                verb_text,
            ])
        csv_bytes = buf.getvalue().encode("utf-8")
        return StreamingResponse(
            iter([csv_bytes]),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="klasifikasi_query_user_{today_str}.csv"'
            },
        )

    # scope == "logs": stream in 1,000-row keyset batches directly from Postgres
    _, _, date_where, date_params = _build_date_filter(date_from, date_to)
    _, _, table_filter_where, table_filter_params = _build_log_search_filter(intent, search)
    branch_lookup = await _load_branch_geo_lookup()

    async def _row_stream():
        header_buf = io.StringIO()
        header_buf.write("\ufeff")
        csv.writer(header_buf).writerow([
            "Timestamp",
            "User ID",
            "NIK / Username",
            "Full Name",
            "Position",
            "Branch Point",
            "Area",
            "Regional",
            "Pulau",
            "Intent",
            "User Query",
            "Assistant Response",
            "Latency (s)",
            "Tokens",
            "Cost (IDR)",
            "Session ID",
        ])
        yield header_buf.getvalue().encode("utf-8")

        last_ts = None
        last_id = None
        batch_size = 1000
        while True:
            cursor_sql = ""
            cursor_p: dict[str, Any] = {}
            if last_ts is not None and last_id is not None:
                cursor_sql = "AND (created_at < :cursor_ts OR (created_at = :cursor_ts AND id < :cursor_id))"
                cursor_p = {"cursor_ts": last_ts, "cursor_id": last_id}

            res = await _run_one(
                f"""
                SELECT created_at, id, intent, latency_ms, query, answer,
                       conversation_id, llm_tokens_used, or_cost,
                       username, full_name, position, point, area, regional, pulau
                FROM agent_logs
                WHERE {_CHAT_WHERE}
                  {date_where}
                  {table_filter_where}
                  {cursor_sql}
                ORDER BY created_at DESC, id DESC
                LIMIT :limit
                """,
                {"limit": batch_size, **date_params, **table_filter_params, **cursor_p},
            )
            batch = res.fetchall()
            if not batch:
                break

            chunk_buf = io.StringIO()
            writer = csv.writer(chunk_buf)
            for r in batch:
                sid = str(r[6] or "Unknown")
                uid = sid.split("_")[0] if "_" in sid else sid
                geo = _resolve_row_user_geo(sid, r[9], r[10], r[11], r[12], r[13], r[14], r[15], branch_lookup)
                lat_sec = f"{(float(r[3] or 0.0) / 1000.0):.2f}"
                cost_idr = round(float(r[8] or 0.0) * usd_to_idr)
                writer.writerow([
                    _sanitize_csv_cell(v)
                    for v in (
                        str(r[0] or ""),
                        uid,
                        geo["username"],
                        geo["full_name"],
                        geo["position"],
                        geo["point"],
                        geo["area"],
                        geo["regional"],
                        geo["pulau"],
                        str(r[2] or "UNKNOWN"),
                        str(r[4] or ""),
                        str(r[5] or ""),
                        lat_sec,
                        int(r[7] or 0),
                        cost_idr,
                        sid,
                    )
                ])
            yield chunk_buf.getvalue().encode("utf-8")

            last_ts = batch[-1][0]
            last_id = int(batch[-1][1])
            if len(batch) < batch_size:
                break

    return StreamingResponse(
        _row_stream(),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="ava_chat_logs_{today_str}.csv"'
        },
    )


_KPI_MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
_KPI_MONTH_TO_NUM = {m: i + 1 for i, m in enumerate(_KPI_MONTHS)}
_KPI_MONTH_ALIASES = {
    "jan": "JAN", "feb": "FEB", "mar": "MAR", "apr": "APR", "may": "MAY", "mei": "MAY",
    "jun": "JUN", "jul": "JUL", "aug": "AUG", "agu": "AUG", "sep": "SEP", "oct": "OCT",
    "okt": "OCT", "nov": "NOV", "dec": "DEC", "des": "DEC",
}


def _parse_kpi_score(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return None if (f != f) else f  # guard NaN
    s = str(val).strip()
    if not s or s.lower() in ("-", "n/a", "na", "none", "null", "nan", "#n/a", "#div/0!", "#value!"):
        return None
    s = s.replace("%", "").replace(",", ".").strip()
    try:
        f = float(s)
        return None if (f != f) else f
    except ValueError:
        return None


def _extract_current_kpi_score(data: dict | None) -> float | None:
    if not isinstance(data, dict):
        return None
    for key in ("Skor KPI", "skor_kpi", "score", "kpi_score", "avg_score", "AVG_SCORE"):
        if key in data:
            parsed = _parse_kpi_score(data.get(key))
            if parsed is not None:
                return parsed
    lowered = {str(k).lower().strip(): v for k, v in data.items()}
    for key in ("skor kpi", "skor_kpi", "kpi score", "kpi_score", "avg_score", "score"):
        if key in lowered:
            parsed = _parse_kpi_score(lowered.get(key))
            if parsed is not None:
                return parsed
    return None


def _month_bounds_wib(month_str: str) -> tuple[datetime, datetime] | None:
    """Return [start_wib, next_month_start_wib) for 'YYYY-MM'."""
    if not isinstance(month_str, str) or len(month_str) != 7 or month_str[4] != "-":
        return None
    try:
        y = int(month_str[:4])
        m = int(month_str[5:7])
        if not (1 <= m <= 12):
            return None
        start = datetime(y, m, 1, tzinfo=_WIB_TZ)
        next_y, next_m = (y + 1, 1) if m == 12 else (y, m + 1)
        end = datetime(next_y, next_m, 1, tzinfo=_WIB_TZ)
        return start, end
    except ValueError:
        return None


def _prev_month_str(month_str: str) -> str | None:
    if not isinstance(month_str, str) or len(month_str) != 7 or month_str[4] != "-":
        return None
    try:
        y = int(month_str[:4])
        m = int(month_str[5:7])
        if not (1 <= m <= 12):
            return None
        py, pm = (y - 1, 12) if m == 1 else (y, m - 1)
        return f"{py:04d}-{pm:02d}"
    except ValueError:
        return None


def _extract_year_digits(raw: Any) -> str:
    s = str(raw or "").strip()
    for i in range(len(s) - 3):
        chunk = s[i : i + 4]
        if chunk.isdigit() and chunk.startswith(("20", "19")):
            return chunk
    return str(datetime.now(_WIB_TZ).year)


_OFF_SCOPE_TOPIC = "Interaksi Percakapan, Sapaan & Obrolan Santai (Off-Scope)"
_NON_FO_ROLE_KEYWORDS = ("head office", "headquarters", "admin", "trainer", "developer", "hq")


def _normalize_fo_role(
    raw_role: str | None,
    session_id: str = "",
    known_fo_roles: set[str] | None = None,
) -> str | None:
    """Map role/session strings to canonical Field Office roles.

    Includes all Field Office roles (BP, BM, AM, RM, HMB, Field Collector, Field Hunter,
    and any other FO role carrying `_fo_` or `field `), merges common typos like
    `Bussines Partner` into `BP`, and excludes Head Office / Admin.
    """
    r = _clean_na(raw_role)
    rl = r.lower()
    sid_l = (session_id or "").lower()

    # Explicitly reject HO / Admin / Dev / Trainer accounts
    if any(k in rl for k in _NON_FO_ROLE_KEYWORDS) or "_ho_" in sid_l:
        return None
    if rl in ("ho", "hq", "admin", "dev", "staff", "employee", "hq operator") and "_fo_" not in sid_l:
        return None

    # Canonical FO role mapping FIRST (merges typos like "Bussines Partner" -> "BP")
    if any(k in rl for k in ("head of micro", "head hmb", "hmb")) or "_hmb" in sid_l:
        return "HMB"
    if ("regional manager" in rl) or rl == "rm" or "_regional_manager" in sid_l:
        return "RM"
    if ("area manager" in rl) or rl == "am" or "_area_manager" in sid_l:
        return "AM"
    if any(
        k in rl
        for k in ("business manager", "bussines manager", "bussiness manager", "busines manager", "branch manager")
    ) or rl == "bm" or any(k in sid_l for k in ("_business_manager", "_bussines_manager", "_bussiness_manager")):
        return "BM"
    if any(k in rl for k in ("field collector", "field collection", "collector", "collection")) or rl == "fc" or "_field_colle" in sid_l:
        return "Field Collector"
    if any(k in rl for k in ("field hunter", "hunter")) or rl == "fh" or "_field_hunter" in sid_l:
        return "Field Hunter"
    if any(
        k in rl
        for k in ("business partner", "bussines partner", "bussiness partner", "busines partner", "bisnis partner", "bp ")
    ) or rl == "bp" or any(
        k in sid_l
        for k in ("_business_partner", "_bussines_partner", "_bussiness_partner", "_busines_partner")
    ):
        return "BP"

    # Exact match against other known FO roles present in user_kpi_data
    if known_fo_roles and r:
        for kr in known_fo_roles:
            if kr.lower() == rl:
                return kr

    # Any other Field Office role (e.g. Area Portfolio Recovery, Agent Partner, FO ...)
    if "_fo_" in sid_l or rl.startswith(("fo ", "field ")) or rl in ("fo", "field officer", "field staff"):
        cleaned = r
        if cleaned.lower().startswith("fo "):
            cleaned = cleaned[3:].strip()
        if cleaned and cleaned.lower() not in ("staff", "employee", "fo"):
            return cleaned
        return "Field Officer"

    return None


def _is_kpi_achieved(status: str | None) -> bool | None:
    s = (status or "").strip().lower()
    if not s or s in ("-", "n/a", "na", "none", "null"):
        return None
    if "exceed" in s:
        return True
    if "achieve" in s and "not achieve" not in s and "unachieve" not in s and "belum" not in s:
        return True
    return False


def _extract_kpi_status(data: dict | None) -> str:
    if not isinstance(data, dict):
        return ""
    for key in ("KPI Status", "kpi_status", "Status KPI", "status_kpi"):
        v = data.get(key)
        if v not in (None, ""):
            return str(v).strip()
    return ""


def _aggregate_kpi_impact_rows(
    users_rows: list[Any],
    hist_rows: list[Any],
    log_rows: list[Any],
    branch_lookup: dict[str, dict[str, str]],
    *,
    selected_month: str,
    current_ym: str,
    role: str | None,
    topic: str | None,
    search: str | None,
    page: int,
    limit: int,
    include_all_employees: bool,
) -> Dict[str, Any]:
    # 1. Build KPI roster from Spreadsheet KPI (user_kpi_data) + monthly history (user_kpi_history)
    kpi_roster: dict[str, dict[str, Any]] = {}
    name_to_usernames: dict[str, list[str]] = {}
    known_fo_roles: set[str] = set()
    available_months_set: set[str] = set()

    for r in users_rows:
        uname = str(r[0] or "").strip()
        if not uname:
            continue
        ukey = uname.lower()
        data_dict = r[5] if isinstance(r[5], dict) else {}
        geo = _extract_geo_from_json(data_dict)
        pnorm = str(r[3] or "").strip() or geo["point"].lower().replace(" ", "").replace("_", "")
        b_geo = branch_lookup.get(pnorm) or {}
        final_point = _clean_na(geo["point"] or b_geo.get("point"))
        final_area = _clean_na(geo["area"] or b_geo.get("area"))
        final_regional = _clean_na(geo["regional"] or b_geo.get("regional"))
        final_pulau = _clean_na(geo["pulau"] or b_geo.get("pulau"))
        if not final_pulau and final_regional:
            final_pulau = infer_pulau_from_regional(final_regional)

        full_name = _clean_na(r[1]) or uname
        raw_role = _clean_na(r[2])
        norm_role = _normalize_fo_role(raw_role) or raw_role
        if norm_role and norm_role.upper() not in ("HO", "HQ", "ADMIN", "UNKNOWN"):
            known_fo_roles.add(norm_role)

        kpi_roster[ukey] = {
            "username": uname,
            "full_name": full_name,
            "role": norm_role or "BP",
            "point": final_point,
            "area": final_area,
            "regional": final_regional,
            "pulau": final_pulau,
            "current_kpi": _extract_current_kpi_score(data_dict),
            "kpi_status": _extract_kpi_status(data_dict),
            "monthly_scores": {},
            "month_labels_scores": {},
            "in_active_roster": True,
        }
        norm_name = full_name.lower().strip()
        if norm_name:
            name_to_usernames.setdefault(norm_name, []).append(ukey)

    for r in hist_rows:
        uname = str(r[0] or "").strip()
        if not uname:
            continue
        ukey = uname.lower()
        h_periode = str(r[2] or "").strip()
        h_timeframe = str(r[3] or "").strip().lower()
        h_role_raw = _clean_na(r[4])
        h_role = _normalize_fo_role(h_role_raw, known_fo_roles=known_fo_roles) or h_role_raw
        h_pnorm = str(r[5] or "").strip()
        h_data = r[6] if isinstance(r[6], dict) else {}

        emp = kpi_roster.get(ukey)
        if emp is None:
            b_geo = branch_lookup.get(h_pnorm) or {}
            reg = _clean_na(b_geo.get("regional"))
            pul = _clean_na(b_geo.get("pulau")) or (infer_pulau_from_regional(reg) if reg else "")
            full_name = _clean_na(r[1]) or uname
            emp = {
                "username": uname,
                "full_name": full_name,
                "role": h_role or "BP",
                "point": _clean_na(b_geo.get("point")),
                "area": _clean_na(b_geo.get("area")),
                "regional": reg,
                "pulau": pul,
                "current_kpi": None,
                "kpi_status": "",
                "monthly_scores": {},
                "month_labels_scores": {},
                "in_active_roster": False,
            }
            kpi_roster[ukey] = emp
            norm_name = full_name.lower().strip()
            if norm_name:
                name_to_usernames.setdefault(norm_name, []).append(ukey)
        elif (not emp["role"] or emp["role"] == "UNKNOWN") and h_role:
            emp["role"] = h_role

        scores_obj = h_data.get("scores")
        if isinstance(scores_obj, dict) and scores_obj:
            year_str = _extract_year_digits(h_periode)
            for mk, mv in scores_obj.items():
                m_norm = _KPI_MONTH_ALIASES.get(str(mk).lower().strip())
                if not m_norm:
                    continue
                val = _parse_kpi_score(mv)
                if val is not None:
                    ym = f"{year_str}-{_KPI_MONTH_TO_NUM[m_norm]:02d}"
                    emp["monthly_scores"][ym] = val
                    emp["month_labels_scores"][m_norm] = val
                    available_months_set.add(ym)
        elif h_timeframe == "monthly" and len(h_periode) == 7 and h_periode[4] == "-":
            val = _extract_current_kpi_score(h_data)
            if val is not None:
                emp["monthly_scores"][h_periode] = val
                m_idx = int(h_periode[5:7]) - 1
                if 0 <= m_idx < 12:
                    emp["month_labels_scores"][_KPI_MONTHS[m_idx]] = val
                available_months_set.add(h_periode)

    available_months_set.add(current_ym)
    available_months = sorted(available_months_set, reverse=True)

    unique_name_lookup = {k: v[0] for k, v in name_to_usernames.items() if len(set(v)) == 1}
    active_users_map: dict[str, dict[str, Any]] = {}
    matched_roster_keys: set[str] = set()

    for r in log_rows:
        sid = str(r[0] or "Unknown")
        raw_query = str(r[1] or "").strip()
        chat_day = str(r[2] or "")
        geo = _resolve_row_user_geo(sid, r[3], r[4], r[5], r[6], r[7], r[8], r[9], branch_lookup)

        raw_id = sid.split("_", 1)[0] if "_" in sid else sid
        if geo["username"]:
            user_key = f"u:{geo['username'].lower()}"
        elif raw_id.isdigit() and len(raw_id) <= 18:
            user_key = f"id:{raw_id}"
        else:
            user_key = f"s:{sid}"

        entry = active_users_map.get(user_key)
        if entry is None:
            entry = {
                "user_key": user_key,
                "session_id": sid,
                "username": geo["username"],
                "full_name": geo["full_name"] or f"User #{raw_id}",
                "role_raw": geo["position"] or "",
                "point": geo["point"],
                "area": geo["area"],
                "regional": geo["regional"],
                "pulau": geo["pulau"],
                "total_turns": 0,
                "active_days_set": set(),
                "topic_counts": {},
                "roster_key": None,
            }
            active_users_map[user_key] = entry
        else:
            if not entry["username"] and geo["username"]:
                entry["username"] = geo["username"]
            if not entry["point"] and geo["point"]:
                entry["point"] = geo["point"]
            if not entry["area"] and geo["area"]:
                entry["area"] = geo["area"]
            if not entry["regional"] and geo["regional"]:
                entry["regional"] = geo["regional"]
            if not entry["pulau"] and geo["pulau"]:
                entry["pulau"] = geo["pulau"]
            if not entry["role_raw"] and geo["position"]:
                entry["role_raw"] = geo["position"]

        entry["total_turns"] += 1
        if chat_day:
            entry["active_days_set"].add(chat_day)

        cat = classify_query(raw_query)["category"]
        entry["topic_counts"][cat] = entry["topic_counts"].get(cat, 0) + 1

        if entry["roster_key"] is None:
            uname_l = entry["username"].lower().strip()
            fname_l = entry["full_name"].lower().strip()
            if uname_l and uname_l in kpi_roster:
                entry["roster_key"] = uname_l
            elif fname_l and fname_l in unique_name_lookup:
                entry["roster_key"] = unique_name_lookup[fname_l]

    latest_history_month = next((m for m in available_months if m != current_ym), current_ym)

    def _resolve_actual_kpi(emp: dict[str, Any] | None) -> tuple[float | None, str, dict[str, float]]:
        if emp is None:
            return None, "", {}
        m_scores: dict[str, float] = emp["monthly_scores"]
        spark_scores: dict[str, float] = dict(emp.get("month_labels_scores") or {})

        if selected_month == "ALL":
            score = emp["current_kpi"]
            if score is None and m_scores:
                score = sorted(m_scores.items())[-1][1]
        else:
            score = m_scores.get(selected_month)
            if score is None and selected_month in (current_ym, latest_history_month):
                score = emp["current_kpi"]
            if score is not None:
                m_idx = int(selected_month[5:7]) - 1
                if 0 <= m_idx < 12 and _KPI_MONTHS[m_idx] not in spark_scores:
                    spark_scores[_KPI_MONTHS[m_idx]] = round(score, 2)

        return (round(score, 2) if score is not None else None), emp.get("kpi_status", ""), spark_scores

    f_role = role.strip() if isinstance(role, str) and role.strip() and role.strip().upper() != "ALL" else None
    f_topic = topic.strip() if isinstance(topic, str) and topic.strip() and topic.strip().upper() != "ALL" else None
    f_search = search.strip().lower() if isinstance(search, str) and search.strip() else ""

    role_set: set[str] = set()
    topic_set: set[str] = set()
    all_user_rows: list[dict[str, Any]] = []

    for entry in active_users_map.values():
        rkey = entry["roster_key"]
        emp = kpi_roster.get(rkey) if rkey else None

        if emp is not None:
            fo_role = _normalize_fo_role(emp["role"], entry["session_id"], known_fo_roles)
        else:
            fo_role = _normalize_fo_role(entry["role_raw"], entry["session_id"], known_fo_roles)

        if not fo_role:
            continue

        if rkey:
            matched_roster_keys.add(rkey)

        t_counts: dict[str, int] = entry["topic_counts"]
        substantive = [(t, c) for t, c in t_counts.items() if t != _OFF_SCOPE_TOPIC]
        ranked_topics = sorted(substantive or list(t_counts.items()), key=lambda x: x[1], reverse=True)

        top_topic_name = ranked_topics[0][0] if ranked_topics else _OFF_SCOPE_TOPIC
        top_topic_count = ranked_topics[0][1] if ranked_topics else 0
        second_topic_name = ranked_topics[1][0] if len(ranked_topics) > 1 else None
        second_topic_count = ranked_topics[1][1] if len(ranked_topics) > 1 else 0

        kpi_score, kpi_status, spark_scores = _resolve_actual_kpi(emp)
        final_username = (emp["username"] if emp else "") or entry["username"]
        final_name = (emp["full_name"] if emp else "") or entry["full_name"]
        final_point = (emp["point"] if emp and emp["point"] else "") or entry["point"]
        final_area = (emp["area"] if emp and emp["area"] else "") or entry["area"]
        final_regional = (emp["regional"] if emp and emp["regional"] else "") or entry["regional"]
        final_pulau = (emp["pulau"] if emp and emp["pulau"] else "") or entry["pulau"]

        role_set.add(fo_role)
        topic_set.add(top_topic_name)

        all_user_rows.append({
            "username": final_username,
            "full_name": final_name,
            "role": fo_role,
            "point": final_point,
            "area": final_area,
            "regional": final_regional,
            "pulau": final_pulau,
            "total_turns": entry["total_turns"],
            "active_days": len(entry["active_days_set"]),
            "top_topic": top_topic_name,
            "top_topic_count": top_topic_count,
            "second_topic": second_topic_name,
            "second_topic_count": second_topic_count,
            "kpi_score": kpi_score,
            "kpi_status": kpi_status,
            "scores": spark_scores,
        })

    filtered_rows = all_user_rows
    if f_role:
        filtered_rows = [r for r in filtered_rows if r["role"] == f_role]
    if f_topic:
        filtered_rows = [r for r in filtered_rows if r["top_topic"] == f_topic]
    if f_search:
        filtered_rows = [
            r for r in filtered_rows
            if (
                f_search in r["username"].lower()
                or f_search in r["full_name"].lower()
                or f_search in r["point"].lower()
                or f_search in r["area"].lower()
                or f_search in r["regional"].lower()
                or f_search in r["role"].lower()
                or f_search in r["top_topic"].lower()
            )
        ]

    filtered_rows.sort(
        key=lambda r: (
            r["total_turns"],
            r["active_days"],
            r["kpi_score"] if r["kpi_score"] is not None else -1.0,
        ),
        reverse=True,
    )

    non_user_kpis: list[float] = []
    non_user_achieved = 0
    non_user_status_total = 0
    for ukey, emp in kpi_roster.items():
        if not emp.get("in_active_roster") or ukey in matched_roster_keys:
            continue
        emp_fo = _normalize_fo_role(emp["role"], "", known_fo_roles)
        if not emp_fo:
            continue
        if f_role and emp_fo != f_role:
            continue
        score, k_status, _ = _resolve_actual_kpi(emp)
        if score is not None:
            non_user_kpis.append(score)
        ach = _is_kpi_achieved(k_status)
        if ach is not None:
            non_user_status_total += 1
            if ach:
                non_user_achieved += 1

    active_kpis = [r["kpi_score"] for r in filtered_rows if r["kpi_score"] is not None]
    active_achieved = 0
    active_status_total = 0
    for r in filtered_rows:
        ach = _is_kpi_achieved(r.get("kpi_status"))
        if ach is not None:
            active_status_total += 1
            if ach:
                active_achieved += 1

    active_avg_kpi = round(sum(active_kpis) / len(active_kpis), 2) if active_kpis else None
    non_user_avg_kpi = round(sum(non_user_kpis) / len(non_user_kpis), 2) if non_user_kpis else None
    kpi_gap = (
        round(active_avg_kpi - non_user_avg_kpi, 2)
        if (active_avg_kpi is not None and non_user_avg_kpi is not None)
        else None
    )
    active_achieved_pct = (
        round(active_achieved / active_status_total * 100.0, 1)
        if active_status_total > 0
        else None
    )
    non_user_achieved_pct = (
        round(non_user_achieved / non_user_status_total * 100.0, 1)
        if non_user_status_total > 0
        else None
    )

    topic_user_counts: dict[str, int] = {}
    for r in filtered_rows:
        topic_user_counts[r["top_topic"]] = topic_user_counts.get(r["top_topic"], 0) + 1
    top_overall = sorted(topic_user_counts.items(), key=lambda x: x[1], reverse=True)

    total_filtered = len(filtered_rows)
    if include_all_employees:
        page_rows = filtered_rows
    else:
        start_i = (page - 1) * limit
        page_rows = filtered_rows[start_i : start_i + limit]

    return {
        "selected_month": selected_month,
        "current_month": current_ym,
        "summary": {
            "total_active_users": total_filtered,
            "users_with_kpi": len(active_kpis),
            "avg_turns": round(sum(r["total_turns"] for r in filtered_rows) / total_filtered, 1) if total_filtered > 0 else 0.0,
            "active_avg_kpi": active_avg_kpi,
            "non_user_avg_kpi": non_user_avg_kpi,
            "non_user_with_kpi": len(non_user_kpis),
            "kpi_gap": kpi_gap,
            "active_achieved_pct": active_achieved_pct,
            "active_achieved_count": active_achieved,
            "active_status_total": active_status_total,
            "non_user_achieved_pct": non_user_achieved_pct,
            "non_user_achieved_count": non_user_achieved,
            "non_user_status_total": non_user_status_total,
            "top_topic": {
                "name": top_overall[0][0],
                "user_count": top_overall[0][1],
            } if top_overall else None,
        },
        "users": page_rows,
        "total_users": total_filtered,
        "page": page,
        "limit": limit,
        "filter_options": {
            "months": available_months,
            "roles": sorted(role_set),
            "topics": sorted(topic_set),
        },
    }


async def _compute_kpi_impact_data(
    *,
    month: str | None,
    role: str | None,
    topic: str | None,
    search: str | None,
    page: int = 1,
    limit: int = 25,
    include_all_employees: bool = False,
) -> Dict[str, Any]:
    current_ym = datetime.now(_WIB_TZ).strftime("%Y-%m")
    req_month = month.strip() if isinstance(month, str) and month.strip() else ""
    if not req_month or req_month.upper() in ("ALL", "LATEST", "CURRENT"):
        selected_month = "ALL"
    else:
        selected_month = req_month

    usage_date_sql = ""
    usage_params: dict[str, Any] = {}
    if selected_month != "ALL":
        bounds = _month_bounds_wib(selected_month)
        if bounds is None:
            raise HTTPException(status_code=400, detail=f"Invalid month '{selected_month}'. Use YYYY-MM or ALL.")
        usage_date_sql = "AND created_at >= :m_start AND created_at < :m_end"
        usage_params = {"m_start": bounds[0], "m_end": bounds[1]}

    # Fetch all 4 inputs concurrently (branch_lookup hits 5-min in-memory cache on warm path)
    users_res, hist_res, logs_res, branch_lookup = await asyncio.gather(
        _run_one("SELECT username, full_name, role, point_norm, periode, data FROM user_kpi_data"),
        _run_one("SELECT username, full_name, periode, timeframe, role, point_norm, data FROM user_kpi_history"),
        _run_one(
            f"""
            SELECT
                COALESCE(NULLIF(TRIM(conversation_id), ''), 'Unknown') AS sid,
                COALESCE(query, '') AS query,
                DATE(created_at AT TIME ZONE 'Asia/Jakarta') AS chat_day,
                username, full_name, position, point, area, regional, pulau
            FROM agent_logs
            WHERE {_CHAT_WHERE}
              AND ({_REAL_USER_EXPR})
              {usage_date_sql}
            ORDER BY created_at DESC, id DESC
            """,
            usage_params or None,
        ),
        _load_branch_geo_lookup(),
    )

    users_rows = users_res.fetchall()
    hist_rows = hist_res.fetchall()
    log_rows = logs_res.fetchall()

    return await asyncio.to_thread(
        _aggregate_kpi_impact_rows,
        users_rows,
        hist_rows,
        log_rows,
        branch_lookup,
        selected_month=selected_month,
        current_ym=current_ym,
        role=role,
        topic=topic,
        search=search,
        page=page,
        limit=limit,
        include_all_employees=include_all_employees,
    )


@router.get("/logs/kpi-impact", summary="List active Field Office AI Trainer users with question counts, top topic, actual KPI, and trend")
async def get_kpi_impact(
    month: str | None = Query(default="ALL", description="ALL (all active FO users + latest actual KPI) or YYYY-MM"),
    role: str | None = Query(default=None),
    topic: str | None = Query(default=None),
    search: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=25, ge=1, le=100),
    refresh: bool = Query(default=False),
    _=Depends(verify_api_key),
) -> Dict[str, Any]:
    bypass_cache = refresh if isinstance(refresh, bool) else False
    sig = hashlib.sha1(
        "|".join([
            str(month or "ALL"),
            str(role or "ALL"),
            str(topic or "ALL"),
            str(search or ""),
            str(page),
            str(limit),
        ]).encode()
    ).hexdigest()[:16]
    cache_key = f"cag:admin:kpi_impact:v5:{sig}"
    if not bypass_cache:
        cached = await _get_cached_logs_response(cache_key)
        if cached is not None:
            return cached

    payload = await _compute_kpi_impact_data(
        month=month,
        role=role,
        topic=topic,
        search=search,
        page=page,
        limit=limit,
        include_all_employees=False,
    )
    await _set_cached_logs_response(cache_key, payload)
    return payload


@router.get("/logs/kpi-impact/export", summary="Export Active Field Office Users + Top Topic + Actual KPI as CSV")
async def export_kpi_impact_csv(
    month: str | None = Query(default="ALL"),
    role: str | None = Query(default=None),
    topic: str | None = Query(default=None),
    search: str | None = Query(default=None),
    _=Depends(verify_api_key),
):
    data = await _compute_kpi_impact_data(
        month=month,
        role=role,
        topic=topic,
        search=search,
        include_all_employees=True,
    )
    today_str = datetime.now(_WIB_TZ).strftime("%Y-%m-%d")
    period_tag = str(data["selected_month"] or "current").replace("/", "-")

    buf = io.StringIO()
    buf.write("\ufeff")
    writer = csv.writer(buf)
    writer.writerow([
        "Month",
        "NIK / Username",
        "Full Name",
        "Role",
        "Branch Point",
        "Area",
        "Regional",
        "Pulau",
        "Total Tanya",
        "Active Days",
        "Topik Sering Ditanya",
        "Frekuensi Topik",
        "Skor KPI (%)",
        "KPI Status",
    ])
    for u in data["users"]:
        writer.writerow([
            _sanitize_csv_cell(v)
            for v in (
                data["selected_month"],
                u["username"],
                u["full_name"],
                u["role"],
                u["point"],
                u["area"],
                u["regional"],
                u["pulau"],
                u["total_turns"],
                u["active_days"],
                u["top_topic"],
                u["top_topic_count"],
                "" if u["kpi_score"] is None else f"{u['kpi_score']:.2f}",
                u.get("kpi_status", ""),
            )
        ])
    csv_bytes = buf.getvalue().encode("utf-8")
    return StreamingResponse(
        iter([csv_bytes]),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="kpi_impact_{period_tag}_{today_str}.csv"'
        },
    )


@router.get("/kb", summary="Get active KB text")
async def get_active_kb(
    _=Depends(verify_api_key),
) -> Dict[str, str]:
    from app.graph.pipeline import _load_active_cag_kb_text
    content = await _load_active_cag_kb_text()
    return {"content": content}


@router.get("/spreadsheet/schedule", summary="Get spreadsheet auto-sync schedule config")
async def get_spreadsheet_schedule(
    _=Depends(verify_api_key),
) -> Dict[str, Any]:
    from app.database.redis_client import get_redis_client
    import json
    redis = get_redis_client()
    raw = await redis.get("cag:spreadsheet:schedule")
    if raw:
        try:
            return json.loads(raw)
        except Exception:
            pass
    return {
        "enabled": False,
        "schedule_type": "daily",
        "hour": 2,
        "minute": 0,
        "day_of_week": 1,
        "last_run_at": None,
        "last_status": None,
        "last_result": None,
    }


@router.post("/spreadsheet/schedule", summary="Update spreadsheet auto-sync schedule config")
async def update_spreadsheet_schedule(
    payload: Dict[str, Any],
    _=Depends(verify_api_key),
) -> Dict[str, Any]:
    from app.database.redis_client import get_redis_client
    import json
    redis = get_redis_client()

    raw = await redis.get("cag:spreadsheet:schedule")
    existing = json.loads(raw) if raw else {}

    data = {
        "enabled": bool(payload.get("enabled", False)),
        "schedule_type": str(payload.get("schedule_type", "daily")),
        "hour": int(payload.get("hour", 2)),
        "minute": int(payload.get("minute", 0)),
        "day_of_week": int(payload.get("day_of_week", 1)),
        "last_run_at": payload.get("last_run_at") or existing.get("last_run_at"),
        "last_status": payload.get("last_status") or existing.get("last_status"),
        "last_result": payload.get("last_result") or existing.get("last_result"),
    }
    await redis.set("cag:spreadsheet:schedule", json.dumps(data))
    return data


@router.get("/courses/schedule", summary="Get course catalog auto-sync schedule config")
async def get_courses_schedule(
    _=Depends(verify_api_key),
) -> Dict[str, Any]:
    from app.database.redis_client import get_redis_client
    import json
    redis = get_redis_client()
    raw = await redis.get("cag:courses:schedule")
    if raw:
        try:
            return json.loads(raw)
        except Exception:
            pass
    return {
        "enabled": False,
        "schedule_type": "daily",
        "hour": 2,
        "minute": 0,
        "day_of_week": 1,
        "last_run_at": None,
        "last_status": None,
        "last_result": None,
    }


@router.post("/courses/schedule", summary="Update course catalog auto-sync schedule config")
async def update_courses_schedule(
    payload: Dict[str, Any],
    _=Depends(verify_api_key),
) -> Dict[str, Any]:
    from app.database.redis_client import get_redis_client
    import json
    redis = get_redis_client()

    raw = await redis.get("cag:courses:schedule")
    existing = json.loads(raw) if raw else {}

    data = {
        "enabled": bool(payload.get("enabled", False)),
        "schedule_type": str(payload.get("schedule_type", "daily")),
        "hour": int(payload.get("hour", 2)),
        "minute": int(payload.get("minute", 0)),
        "day_of_week": int(payload.get("day_of_week", 1)),
        "last_run_at": payload.get("last_run_at") or existing.get("last_run_at"),
        "last_status": payload.get("last_status") or existing.get("last_status"),
        "last_result": payload.get("last_result") or existing.get("last_result"),
    }
    await redis.set("cag:courses:schedule", json.dumps(data))
    return data


@router.get("/courses/summary", summary="Get course catalog summary from PostgreSQL")
async def get_courses_summary(
    _=Depends(verify_api_key),
) -> Dict[str, Any]:
    from app.database.postgres import AsyncSessionLocal
    from sqlalchemy import text
    async with AsyncSessionLocal() as session:
        res = await session.execute(
            text("SELECT count(*) as total, count(*) FILTER (WHERE status = 'Aktif') as active FROM course_catalog")
        )
        row = res.mappings().first()
        return {
            "total": row["total"] if row else 0,
            "active": row["active"] if row else 0,
        }


@router.get("/courses", summary="Get course catalog list from PostgreSQL")
@router.get("/courses/list", summary="Get course catalog list from PostgreSQL (alias)")
async def get_courses_list(
    page: int = Query(1, ge=1),
    limit: int = Query(25, ge=1, le=200),
    search: str | None = Query(None),
    category: str | None = Query(None),
    status: str | None = Query(None),
    _=Depends(verify_api_key),
) -> Dict[str, Any]:
    from app.database.postgres import AsyncSessionLocal
    from sqlalchemy import text

    offset = (page - 1) * limit
    params: dict = {"limit": limit, "offset": offset}
    where_clauses = []

    if search:
        params["search"] = f"%{search.strip()}%"
        where_clauses.append("(fullname ILIKE :search OR CAST(id AS TEXT) ILIKE :search)")

    if category and category != "ALL":
        params["category"] = category.strip()
        where_clauses.append("category = :category")

    if status and status != "ALL":
        params["status"] = status.strip()
        where_clauses.append("status = :status")

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    count_sql = f"SELECT count(*) FROM course_catalog {where_sql}"
    data_sql = f"""
        SELECT id, fullname, category, status, url, updated_at
        FROM course_catalog
        {where_sql}
        ORDER BY id ASC
        LIMIT :limit OFFSET :offset
    """
    cat_sql = "SELECT DISTINCT category FROM course_catalog WHERE category IS NOT NULL AND category != '' ORDER BY category ASC"

    async with AsyncSessionLocal() as session:
        count_res = await session.execute(text(count_sql), params)
        total = count_res.scalar() or 0

        rows_res = await session.execute(text(data_sql), params)
        rows = rows_res.mappings().all()

        cats_res = await session.execute(text(cat_sql))
        categories = [str(r[0]) for r in cats_res.fetchall() if r[0]]

    courses = [
        {
            "id": r["id"],
            "fullname": r["fullname"],
            "category": r["category"],
            "status": r["status"],
            "url": r["url"],
            "updated_at": r["updated_at"].isoformat() if r["updated_at"] else None,
        }
        for r in rows
    ]

    return {
        "page": page,
        "limit": limit,
        "total": total,
        "categories": categories,
        "courses": courses,
    }


@router.get("/history/schedule", summary="Get historical KPI auto-sync schedule config")
@router.get("/spreadsheet/history/schedule", summary="Get historical KPI auto-sync schedule config (alias)")
async def get_history_schedule(
    _=Depends(verify_api_key),
) -> Dict[str, Any]:
    from app.database.redis_client import get_redis_client

    redis = get_redis_client()
    raw = await redis.get("cag:history:schedule")
    if raw:
        try:
            return json.loads(raw)
        except Exception:
            pass
    return {
        "enabled": False,
        "schedule_type": "daily",
        "hour": 2,
        "minute": 0,
        "day_of_week": 1,
        "last_run_at": None,
        "last_status": "IDLE",
        "last_result": None,
    }


@router.post("/history/schedule", summary="Update historical KPI auto-sync schedule config")
@router.post("/spreadsheet/history/schedule", summary="Update historical KPI auto-sync schedule config (alias)")
async def update_history_schedule(
    payload: Dict[str, Any],
    _=Depends(verify_api_key),
) -> Dict[str, Any]:
    from app.database.redis_client import get_redis_client

    redis = get_redis_client()
    raw = await redis.get("cag:history:schedule")
    existing = {}
    if raw:
        try:
            existing = json.loads(raw)
        except Exception:
            existing = {}

    data = {
        "enabled": bool(payload.get("enabled", False)),
        "schedule_type": str(payload.get("schedule_type", "daily")),
        "hour": int(payload.get("hour", 2)),
        "minute": int(payload.get("minute", 0)),
        "day_of_week": int(payload.get("day_of_week", 1)),
        "last_run_at": payload.get("last_run_at") or existing.get("last_run_at"),
        "last_status": payload.get("last_status") or existing.get("last_status") or "IDLE",
        "last_result": payload.get("last_result") or existing.get("last_result"),
    }
    await redis.set("cag:history:schedule", json.dumps(data))
    return data


@router.get("/history/summary", summary="Get historical KPI records summary from PostgreSQL")
@router.get("/spreadsheet/history/summary", summary="Get historical KPI records summary from PostgreSQL (alias)")
async def get_history_summary(
    _=Depends(verify_api_key),
) -> Dict[str, Any]:
    from app.database.postgres import AsyncSessionLocal
    from sqlalchemy import text
    async with AsyncSessionLocal() as session:
        res = await session.execute(
            text("SELECT count(*) as total, count(DISTINCT username) as active FROM user_kpi_history")
        )
        row = res.mappings().first()
        return {
            "total": row["total"] if row else 0,
            "active": row["active"] if row else 0,
        }



@router.get("/spreadsheet/summary", summary="Get lightweight user & branch record counts from PostgreSQL")
async def get_spreadsheet_summary(
    _=Depends(verify_api_key),
) -> Dict[str, Any]:
    users_res, branches_res = await asyncio.gather(
        _run_one("SELECT COUNT(*) FROM user_kpi_data"),
        _run_one("SELECT COUNT(*) FROM branch_data"),
    )
    users_total = int(users_res.scalar() or 0)
    branches_total = int(branches_res.scalar() or 0)
    return {
        "total": users_total,
        "users_total": users_total,
        "branches_total": branches_total,
    }


@router.get("/spreadsheet/users", summary="Get spreadsheet user KPI records from PostgreSQL")
async def get_spreadsheet_users(
    page: int = Query(1, ge=1),
    limit: int = Query(50, ge=1, le=200),
    search: str | None = Query(None),
    role: str | None = Query(None),
    _=Depends(verify_api_key),
) -> Dict[str, Any]:
    await _sync_admin_spreadsheet_cache_version()
    offset = (page - 1) * limit
    params: dict = {"limit": limit, "offset": offset}
    where_clauses = []

    if search:
        s = f"%{search.strip()}%"
        params["search"] = s
        where_clauses.append("(username ILIKE :search OR full_name ILIKE :search OR point_norm ILIKE :search)")

    if role:
        params["role"] = role.strip()
        where_clauses.append("role = :role")

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    count_sql = f"SELECT COUNT(*) FROM user_kpi_data {where_sql}"
    data_sql = f"""
        SELECT username, full_name, periode, role, point_norm, data, updated_at
        FROM user_kpi_data
        {where_sql}
        ORDER BY updated_at DESC, username ASC
        LIMIT :limit OFFSET :offset
    """

    now_roles = time.monotonic()
    cached_role_counts = (
        _kpi_role_counts_cache["data"]
        if (_kpi_role_counts_cache["data"] and now_roles < _kpi_role_counts_cache["expires_at"])
        else None
    )

    async with engine.connect() as conn:
        total_res = await conn.execute(text(count_sql), params)
        total = total_res.scalar() or 0

        rows_res = await conn.execute(text(data_sql), params)
        rows = rows_res.mappings().all()

        if cached_role_counts is not None:
            role_counts = cached_role_counts
        else:
            roles_res = await conn.execute(
                text("SELECT COALESCE(role, 'UNKNOWN'), COUNT(*) FROM user_kpi_data GROUP BY role ORDER BY COUNT(*) DESC")
            )
            role_counts = {str(r[0]): int(r[1]) for r in roles_res.fetchall()}
            if role_counts:
                _kpi_role_counts_cache["data"] = role_counts
                _kpi_role_counts_cache["expires_at"] = now_roles + _SPREADSHEET_MEM_CACHE_TTL_SECONDS

        usernames = [r["username"] for r in rows if r.get("username")]
        history_by_user: dict[str, Any] = {}
        if usernames:
            try:
                hist_res = await conn.execute(
                    text("""
                        SELECT DISTINCT ON (username) username, data
                        FROM user_kpi_history
                        WHERE username = ANY(:unames)
                        ORDER BY username, (timeframe = 'trend') DESC, periode DESC
                    """),
                    {"unames": usernames},
                )
                for hr in hist_res.fetchall():
                    u = str(hr[0])
                    history_by_user[u] = hr[1] or {}
            except Exception:
                pass

    users = []
    for r in rows:
        d = dict(r.get("data") or {})
        u_name = r["username"]
        d["username"] = u_name
        d["full_name"] = r["full_name"]
        d["periode_kpi"] = r["periode"] or d.get("periode_kpi") or d.get("periode")
        d["role"] = r["role"] or d.get("role") or d.get("position")
        d["updated_at"] = r["updated_at"].isoformat() if r["updated_at"] else None
        h_data = history_by_user.get(u_name)
        if h_data:
            d["history"] = h_data
            if "scores" in h_data and "scores" not in d:
                d["scores"] = h_data["scores"]
        users.append(d)

    return {
        "page": page,
        "limit": limit,
        "total": total,
        "users_total": total,
        "role_counts": role_counts,
        "users": users,
    }


@router.get("/spreadsheet/branches", summary="Get branch records from PostgreSQL")
async def get_spreadsheet_branches(
    page: int = Query(1, ge=1),
    limit: int = Query(50, ge=1, le=200),
    search: str | None = Query(None),
    _=Depends(verify_api_key),
) -> Dict[str, Any]:
    offset = (page - 1) * limit
    params: dict = {"limit": limit, "offset": offset}
    where_clauses = []

    if search:
        s = f"%{search.strip()}%"
        params["search"] = s
        where_clauses.append("(point ILIKE :search OR nama_cabang ILIKE :search OR point_norm ILIKE :search)")

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    count_sql = f"SELECT COUNT(*) FROM branch_data {where_sql}"
    data_sql = f"""
        SELECT point, nama_cabang, point_norm, periode, data, updated_at
        FROM branch_data
        {where_sql}
        ORDER BY point ASC
        LIMIT :limit OFFSET :offset
    """

    async with engine.connect() as conn:
        total_res = await conn.execute(text(count_sql), params)
        total = total_res.scalar() or 0

        rows_res = await conn.execute(text(data_sql), params)
        rows = rows_res.mappings().all()

    branches = []
    for r in rows:
        d = dict(r.get("data") or {})
        d["point"] = r["point"]
        d["nama_cabang"] = r["nama_cabang"]
        d["periode"] = r["periode"] or d.get("periode")
        d["updated_at"] = r["updated_at"].isoformat() if r["updated_at"] else None
        branches.append(d)

    return {
        "page": page,
        "limit": limit,
        "total": total,
        "branches_total": total,
        "branches": branches,
    }


_history_periods_cache: dict[str, Any] = {"expires_at": 0.0, "periods": []}


@router.get("/spreadsheet/history", summary="Get historical KPI records from PostgreSQL")
async def get_spreadsheet_history(
    page: int = Query(1, ge=1),
    limit: int = Query(50, ge=1, le=200),
    search: str | None = Query(None),
    role: str | None = Query(None),
    periode: str | None = Query(None),
    timeframe: str | None = Query(None),
    _=Depends(verify_api_key),
) -> Dict[str, Any]:
    offset = (page - 1) * limit
    params: dict = {"limit": limit, "offset": offset}
    where_clauses = []

    if search:
        params["search"] = f"%{search.strip()}%"
        where_clauses.append("(username ILIKE :search OR full_name ILIKE :search OR point_norm ILIKE :search)")

    if role and role != "ALL":
        params["role"] = role.strip()
        where_clauses.append("role = :role")

    if periode:
        params["periode"] = periode.strip()
        where_clauses.append("periode = :periode")

    if timeframe and timeframe != "ALL":
        params["timeframe"] = timeframe.strip()
        where_clauses.append("timeframe = :timeframe")

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    count_sql = f"SELECT COUNT(*) FROM user_kpi_history {where_sql}"
    data_sql = f"""
        SELECT username, full_name, periode, timeframe, role, point_norm, data, created_at
        FROM user_kpi_history
        {where_sql}
        ORDER BY periode DESC, username ASC
        LIMIT :limit OFFSET :offset
    """

    async with engine.connect() as conn:
        total_res = await conn.execute(text(count_sql), params)
        total = total_res.scalar() or 0

        rows_res = await conn.execute(text(data_sql), params)
        rows = rows_res.mappings().all()

        now = time.time()
        if _history_periods_cache["expires_at"] > now and _history_periods_cache["periods"]:
            periods = _history_periods_cache["periods"]
        else:
            periods_res = await conn.execute(text("SELECT DISTINCT periode FROM user_kpi_history ORDER BY periode DESC"))
            periods = [str(r[0]) for r in periods_res.fetchall() if r[0]]
            _history_periods_cache["periods"] = periods
            _history_periods_cache["expires_at"] = now + 600.0  # 10 min TTL

    history = []
    for r in rows:
        d = dict(r.get("data") or {})
        d["username"] = r["username"]
        d["full_name"] = r["full_name"]
        d["periode"] = r["periode"]
        d["timeframe"] = r["timeframe"]
        d["role"] = r["role"]
        d["created_at"] = r["created_at"].isoformat() if r["created_at"] else None
        history.append(d)

    return {
        "page": page,
        "limit": limit,
        "total": total,
        "periods": periods,
        "records": history,
    }


@router.post("/spreadsheet/sync-history", summary="Trigger spreadsheet KPI history sync")
async def trigger_spreadsheet_history_sync(
    scope: str = Query("score_trend"),
    _=Depends(verify_api_key),
) -> Dict[str, Any]:
    from app.database.postgres import AsyncSessionLocal
    from app.knowledge.sync_spreadsheet import sync_kpi_history_from_spreadsheet

    _history_periods_cache["expires_at"] = 0.0
    async with AsyncSessionLocal() as session:
        result = await sync_kpi_history_from_spreadsheet(session, scope=scope)
    return result


@router.delete("/spreadsheet/clean", summary="Truncate all spreadsheet KPI and branch records from PostgreSQL")
@router.post("/spreadsheet/clean", summary="Truncate all spreadsheet KPI and branch records from PostgreSQL (POST alternative)")
async def clean_spreadsheet_data(
    _=Depends(verify_api_key),
) -> Dict[str, Any]:
    """Truncate user_kpi_data and branch_data in PostgreSQL matching the Proxmox admin command."""
    async with engine.begin() as conn:
        await conn.execute(text("TRUNCATE TABLE user_kpi_data, branch_data RESTART IDENTITY;"))

    from app.api.routes.chat_helpers import clear_user_context_cache
    clear_user_context_cache()
    _clear_admin_spreadsheet_caches()
    try:
        from app.database.redis_client import get_redis_client
        from app.utils.cache import flush_cache
        await get_redis_client().set("cag:spreadsheet:version", str(time.time()))
        await flush_cache()
    except Exception:
        pass

    return {
        "status": "success",
        "message": "Tables user_kpi_data and branch_data truncated successfully.",
    }


@router.delete("/spreadsheet/users", summary="Clean all user KPI records from PostgreSQL")
@router.post("/spreadsheet/users", summary="Clean all user KPI records from PostgreSQL (POST alternative)")
async def clean_spreadsheet_users(
    _=Depends(verify_api_key),
) -> Dict[str, Any]:
    return await clean_spreadsheet_data(_=_)


@router.get("/prompts", summary="Get active system prompt strings from prompts.py")
async def get_system_prompts(
    _=Depends(verify_api_key),
) -> Dict[str, Any]:
    """Return active production system prompts and modular XML blocks directly from cag-lms-agent."""
    from app.llm import prompts

    return {
        "success": True,
        "source": "backend_live",
        "prompts": {
            "conversational": prompts.CONVERSATIONAL_PROMPT,
            "socratic": prompts.SOCRATIC_PROMPT,
            "chit_chat": prompts.CHIT_CHAT_PROMPT,
            "stm_summary": prompts.STM_SUMMARY_PROMPT,
            "ltm_analyst": prompts.LTM_LEARNING_SUMMARY_PROMPT,
        },
        "blocks": {
            "role": prompts.PERSONA,
            "output_contract": prompts.OUTPUT_CONTRACT,
            "grounding": prompts.GROUNDING,
            "response_guidelines": prompts.RESPONSE_GUIDELINES,
            "mentoring_voice": prompts.MENTORING_VOICE,
            "socratic_mode": prompts.SOCRATIC_MODE,
            "disambig": prompts.DISAMBIG,
        },
    }





