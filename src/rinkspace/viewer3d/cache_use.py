"""Coordinate open 3D players and reclamation within one mesh cache root."""
from contextlib import contextmanager
from pathlib import Path
import sqlite3


@contextmanager
def cache_use(root: Path, *, reclaim=False):
    # A rollback-journal read transaction is shared by all open players.
    # The OS releases it even on a crash. A collector never waits for a player.
    root.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(root / ".readers.sqlite", timeout=0 if reclaim else 30)
    try:
        try:
            connection.execute("BEGIN EXCLUSIVE" if reclaim else "BEGIN")
            connection.execute("SELECT count(*) FROM sqlite_master").fetchone()
        except sqlite3.OperationalError as exc:
            if reclaim and exc.sqlite_errorcode in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                yield False
                return
            raise
        yield True
    finally:
        connection.close()
