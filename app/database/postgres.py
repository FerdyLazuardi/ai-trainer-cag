"""
SQLAlchemy async database engine and session management.
"""
from contextlib import asynccontextmanager
import ssl
from typing import Any, AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.config.settings import get_settings

settings = get_settings()

_connect_args: dict[str, Any] = {}
if settings.postgres_ssl:
    _connect_args["ssl"] = ssl.create_default_context()

engine = create_async_engine(
    settings.postgres_dsn,
    echo=settings.app_debug,
    pool_size=settings.postgres_pool_size,
    max_overflow=settings.postgres_max_overflow,
    pool_timeout=settings.postgres_pool_timeout,  # fail fast instead of 30s default hang
    pool_pre_ping=True,       # healthcheck before using a connection
    pool_recycle=3600,        # recycle connections after 1h
    connect_args=_connect_args,
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""
    pass


async def init_db() -> None:
    """Create all tables on startup (non-destructive)."""
    from app.database import models  # noqa: F401 – registers models
    from sqlalchemy import text

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

        # create_all only CREATEs missing tables — it never ALTERs an existing
        # one. agent_logs predates the quality-signal columns, so add them
        # idempotently here. `ADD COLUMN IF NOT EXISTS` is a no-op when present,
        # so this is safe to run on every startup (and avoids needing Alembic).
        agent_log_columns = [
            ("turn_id", "VARCHAR(64)"),
            ("endpoint", "VARCHAR(32)"),
            ("intent", "VARCHAR(32)"),
            ("needs_lookup", "DOUBLE PRECISION"),
            ("needs_reasoning", "DOUBLE PRECISION"),
            ("needs_empathy", "DOUBLE PRECISION"),
            ("max_dense_score", "DOUBLE PRECISION"),
            ("faithfulness_score", "DOUBLE PRECISION"),
            ("retrieved_context", "JSONB"),
            # Cache observability columns (Jun 2026 — written by
            # _log_cache_event in app/utils/cache.py). Populated for
            # `endpoint='cache_lookup'` rows only; NULL for chat turns.
            # cache_score: 1.0 exact, NULL miss.
            # cache_namespace: 'rag' (Ava) / 'rag_user_<id>' / 'portfolio'.
            # query_hash: sha256(query.strip().lower())[:16], same scheme as
            #   the Redis cache key (cache.py:_cache_key) so dashboard
            #   joins to live cache state don't re-hash user text.
            ("cache_score", "DOUBLE PRECISION"),
            ("cache_namespace", "VARCHAR(64)"),
            ("query_hash", "VARCHAR(64)"),
            # Semantic-gate trace columns (Jun 2026 — written by chat.py
            # via _quality_log_fields for every turn that ran the gate).
            # gate_decision: "HIT" | "MISS" | "SKIP" — what the gate did.
            # gate_intent: the centroid that won (HIT only); None otherwise.
            # gate_best_cosine / gate_second_cosine / gate_margin: raw
            # numbers behind the decision, indexed for histogram queries
            # in the Streamlit dashboard. Migrated 2026-06-17 after a
            # production error showed SQLAlchemy INSERT raised
            # UndefinedColumnError on a fresh schema.
            ("gate_decision", "VARCHAR(8)"),
            ("gate_intent", "VARCHAR(32)"),
            ("gate_best_cosine", "DOUBLE PRECISION"),
            ("gate_second_cosine", "DOUBLE PRECISION"),
            ("gate_margin", "DOUBLE PRECISION"),
            ("or_generation_id", "VARCHAR(64)"),
        ]
        for col, col_type in agent_log_columns:
            await conn.execute(
                text(f"ALTER TABLE agent_logs ADD COLUMN IF NOT EXISTS {col} {col_type}")
            )
        # Index turn_id for the async eval UPDATE lookup, intent for analytics,
        # and query_hash so the Streamlit cache-event drilldown can look up
        # "all cache events for query X" without a full table scan.
        await conn.execute(
            text("CREATE INDEX IF NOT EXISTS ix_agent_logs_turn_id ON agent_logs (turn_id)")
        )
        await conn.execute(
            text("CREATE INDEX IF NOT EXISTS ix_agent_logs_intent ON agent_logs (intent)")
        )
        await conn.execute(
            text("CREATE INDEX IF NOT EXISTS ix_agent_logs_query_hash ON agent_logs (query_hash)")
        )
        # gate_decision + gate_margin are the dashboard's primary filters
        # (HIT vs MISS counts, margin histogram for threshold tuning).
        # gate_intent supports per-intent break-downs.
        await conn.execute(
            text("CREATE INDEX IF NOT EXISTS ix_agent_logs_gate_decision ON agent_logs (gate_decision)")
        )
        await conn.execute(
            text("CREATE INDEX IF NOT EXISTS ix_agent_logs_gate_margin ON agent_logs (gate_margin)")
        )
        # Composite (endpoint, created_at DESC) for admin dashboard queries
        # that filter by endpoint (e.g. cache_lookup exclusion)
        # AND sort/limit by created_at. Single-column created_at index
        # already exists; this one covers the combined predicate without a
        # sort step.
        await conn.execute(
            text("CREATE INDEX IF NOT EXISTS ix_agent_logs_endpoint_created_at "
                 "ON agent_logs (endpoint, created_at DESC)")
        )
        # Dedicated partial index matching the dashboard's exact chat_where predicate
        # (endpoint != 'cache_lookup' OR endpoint IS NULL) for zero-sort keyset pagination
        await conn.execute(
            text("CREATE INDEX IF NOT EXISTS idx_agent_logs_dashboard_active "
                 "ON agent_logs (created_at DESC, id DESC) "
                 "WHERE (endpoint != 'cache_lookup' OR endpoint IS NULL)")
        )

        # documents.source: the ingest dedup path (moodle_sync / portfolio_sync)
        # looks documents up by `source` on every synced file. create_all won't
        # add an index to a pre-existing table, so add it idempotently here.
        await conn.execute(
            text("CREATE INDEX IF NOT EXISTS ix_documents_source ON documents (source)")
        )
        # Stale-doc cleanup filters documents by JSON metadata keys
        # (metadata->>'course_id' in moodle_sync, metadata->>'doc_type' in
        # portfolio_sync). B-tree expression indexes on the extracted text turn
        # those seq-scans into index lookups. `->>` works on the json column as
        # is, so no JSONB migration / table rewrite is needed for these
        # equality filters (GIN would only help containment/key-existence).
        await conn.execute(
            text("CREATE INDEX IF NOT EXISTS ix_documents_meta_course_id "
                 "ON documents ((metadata->>'course_id'))")
        )
        await conn.execute(
            text("CREATE INDEX IF NOT EXISTS ix_documents_meta_doc_type "
                 "ON documents ((metadata->>'doc_type'))")
        )

        # user_ltm_memories column migrations for existing instances.
        await conn.execute(
            text("ALTER TABLE user_ltm_memories ADD COLUMN IF NOT EXISTS "
                 "learning_summary TEXT")
        )

        # Spreadsheet mirror columns (Sep 2026 — paginated GAS sync, 10k rows).
        # create_all won't ALTER existing tables, so add idempotently here.
        # Dedicated columns avoid JSON->> scans on the chat hot path.
        await conn.execute(text("ALTER TABLE user_kpi_data ADD COLUMN IF NOT EXISTS periode VARCHAR(32)"))
        await conn.execute(text("ALTER TABLE user_kpi_data ADD COLUMN IF NOT EXISTS role VARCHAR(64)"))
        await conn.execute(text("ALTER TABLE user_kpi_data ADD COLUMN IF NOT EXISTS point_norm VARCHAR(64)"))
        await conn.execute(text("ALTER TABLE branch_data ADD COLUMN IF NOT EXISTS point_norm VARCHAR(64)"))
        await conn.execute(text("ALTER TABLE branch_data ADD COLUMN IF NOT EXISTS periode VARCHAR(32)"))
        await conn.execute(
            text("CREATE INDEX IF NOT EXISTS ix_user_kpi_data_periode ON user_kpi_data (periode)")
        )
        await conn.execute(
            text("CREATE INDEX IF NOT EXISTS ix_user_kpi_data_point_norm ON user_kpi_data (point_norm)")
        )
        await conn.execute(
            text("CREATE INDEX IF NOT EXISTS ix_branch_data_point_norm ON branch_data (point_norm)")
        )
        await conn.execute(
            text("CREATE INDEX IF NOT EXISTS ix_branch_data_periode ON branch_data (periode)")
        )
        
        # agent_logs predates OpenRouter token tracking. create_all won't ALTER
        # an existing table, so add the token tracking columns idempotently here.
        await conn.execute(text("ALTER TABLE agent_logs ADD COLUMN IF NOT EXISTS or_prompt_tokens INTEGER"))
        await conn.execute(text("ALTER TABLE agent_logs ADD COLUMN IF NOT EXISTS or_cached_tokens INTEGER"))
        await conn.execute(text("ALTER TABLE agent_logs ADD COLUMN IF NOT EXISTS or_completion_tokens INTEGER"))
        await conn.execute(text("ALTER TABLE agent_logs ADD COLUMN IF NOT EXISTS or_provider VARCHAR(100)"))
        await conn.execute(text("ALTER TABLE agent_logs ADD COLUMN IF NOT EXISTS or_cost DOUBLE PRECISION"))
        await conn.execute(text("ALTER TABLE agent_logs ADD COLUMN IF NOT EXISTS username VARCHAR(64)"))
        await conn.execute(text("ALTER TABLE agent_logs ADD COLUMN IF NOT EXISTS full_name VARCHAR(255)"))
        await conn.execute(text("ALTER TABLE agent_logs ADD COLUMN IF NOT EXISTS position VARCHAR(128)"))
        await conn.execute(text("ALTER TABLE agent_logs ADD COLUMN IF NOT EXISTS point VARCHAR(64)"))
        await conn.execute(text("ALTER TABLE agent_logs ADD COLUMN IF NOT EXISTS area VARCHAR(64)"))
        await conn.execute(text("ALTER TABLE agent_logs ADD COLUMN IF NOT EXISTS regional VARCHAR(64)"))
        await conn.execute(text("ALTER TABLE agent_logs ADD COLUMN IF NOT EXISTS pulau VARCHAR(64)"))
        await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_agent_logs_point ON agent_logs (point)"))
        await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_agent_logs_area ON agent_logs (area)"))
        await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_agent_logs_regional ON agent_logs (regional)"))

        # Course catalog & admin search fuzzy matching (pg_trgm)
        try:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm;"))
            await conn.execute(
                text("CREATE INDEX IF NOT EXISTS idx_course_catalog_fullname_trgm "
                     "ON course_catalog USING gin (fullname gin_trgm_ops);")
            )
            await conn.execute(
                text("CREATE INDEX IF NOT EXISTS idx_user_kpi_data_fullname_trgm "
                     "ON user_kpi_data USING gin (full_name gin_trgm_ops);")
            )
            await conn.execute(
                text("CREATE INDEX IF NOT EXISTS idx_user_kpi_data_username_trgm "
                     "ON user_kpi_data USING gin (username gin_trgm_ops);")
            )
            await conn.execute(
                text("CREATE INDEX IF NOT EXISTS idx_user_kpi_history_fullname_trgm "
                     "ON user_kpi_history USING gin (full_name gin_trgm_ops);")
            )
            await conn.execute(
                text("CREATE INDEX IF NOT EXISTS idx_agent_logs_query_trgm "
                     "ON agent_logs USING gin (query gin_trgm_ops);")
            )
            await conn.execute(
                text("CREATE INDEX IF NOT EXISTS idx_agent_logs_fullname_trgm "
                     "ON agent_logs USING gin (full_name gin_trgm_ops);")
            )
        except Exception:
            pass

        # Composite index for session thread lookups & active-user session grouping
        try:
            await conn.execute(
                text("CREATE INDEX IF NOT EXISTS idx_agent_logs_conv_created "
                     "ON agent_logs (conversation_id, created_at DESC, id DESC);")
            )
        except Exception:
            pass

        # User KPI History composite indexes
        try:
            await conn.execute(
                text("CREATE INDEX IF NOT EXISTS ix_user_kpi_history_user_periode "
                     "ON user_kpi_history (username, periode DESC);")
            )
            await conn.execute(
                text("CREATE INDEX IF NOT EXISTS ix_user_kpi_history_periode_role "
                     "ON user_kpi_history (periode, role);")
            )
        except Exception:
            pass


@asynccontextmanager
async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """Async context manager yielding a database session."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency injector for database sessions."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
