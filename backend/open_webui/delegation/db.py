"""Database engine and session handling for the delegation tables.

The delegation subsystem owns its table metadata but can be attached to the
main Open WebUI engine (see ``open_webui.main``) so production deployments
keep a single database.  Standalone/test processes call :func:`init_db` with
an explicit SQLite URL (or engine).
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterator, Optional

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

Base = declarative_base()

_engine: Optional[Engine] = None
_SessionLocal: Optional[sessionmaker[Session]] = None


def _apply_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute('PRAGMA journal_mode=WAL')
        cursor.execute('PRAGMA busy_timeout=30000')
        cursor.execute('PRAGMA synchronous=NORMAL')
    finally:
        cursor.close()


def _default_sqlite_url() -> str:
    data_dir = os.getenv('DELEGATION_DATA_DIR') or os.path.join(os.getcwd(), '.delegation_data')
    os.makedirs(data_dir, exist_ok=True)
    return f'sqlite:///{os.path.join(data_dir, "delegation.db")}'


def init_db(url: Optional[str] = None, engine: Optional[Engine] = None, create_tables: bool = True) -> Engine:
    """Initialise the delegation engine and (optionally) create its tables.

    Either *engine* (attach to an existing engine, e.g. Open WebUI's) or
    *url* is used.  Returns the active engine.
    """
    global _engine, _SessionLocal
    if engine is not None:
        _engine = engine
    else:
        db_url = url or os.getenv('DELEGATION_DATABASE_URL') or _default_sqlite_url()
        is_sqlite = db_url.startswith('sqlite')
        connect_args = {'check_same_thread': False, 'timeout': 30} if is_sqlite else {}
        _engine = create_engine(db_url, connect_args=connect_args, future=True, pool_pre_ping=True)
        if is_sqlite:
            event.listen(_engine, 'connect', _apply_sqlite_pragmas)
    _SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False, expire_on_commit=False, future=True)
    if create_tables:
        # Import models so they register on ``Base.metadata`` before create_all.
        from open_webui.delegation import models  # noqa: F401

        Base.metadata.create_all(_engine)
    return _engine


def get_engine() -> Engine:
    if _engine is None:
        init_db()
    assert _engine is not None
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    if _SessionLocal is None:
        init_db()
    assert _SessionLocal is not None
    return _SessionLocal


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional session for background workers and scripts."""
    factory = get_session_factory()
    db = factory()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def get_db() -> Iterator[Session]:
    """FastAPI dependency yielding a request-scoped session."""
    factory = get_session_factory()
    db = factory()
    try:
        yield db
    finally:
        db.close()


def reset_db_for_tests() -> None:
    """Drop the global engine (test helper)."""
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None
