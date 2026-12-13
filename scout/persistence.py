"""Checkpointer factory.

MemorySaver keeps paused runs in process memory: perfect for local use, but a second API container
could not resume a run paused on the first. Setting DATABASE_URL switches to the Postgres
checkpointer so ANY replica can resume ANY thread, which is what makes the API horizontally scalable.
"""
from __future__ import annotations

import logging

from langgraph.checkpoint.memory import MemorySaver

from .config import settings

log = logging.getLogger(__name__)


def make_checkpointer():
    if not settings.database_url:
        log.info("Using in-memory checkpointer (single process only).")
        return MemorySaver()
    try:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool
    except ImportError as exc:
        raise RuntimeError("DATABASE_URL is set but Postgres support is not installed. "
                           "Run: pip install 'langgraph-checkpoint-postgres' 'psycopg[binary,pool]'") from exc
    pool = ConnectionPool(conninfo=settings.database_url, max_size=10, open=True,
                          kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
    saver = PostgresSaver(pool)
    saver.setup()  # creates the checkpoint tables if they do not exist
    log.info("Using Postgres checkpointer.")
    return saver
