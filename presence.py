import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4


class Presence:
    """Measure absence using monotonic timestamps from accepted frames."""

    def __init__(self):
        self.armed = True
        self.absent = 0.0
        self.empty_since = None

    def pause(self, now):
        if self.empty_since is not None:
            self.absent += now - self.empty_since
            self.empty_since = None

    def observe(self, present, now):
        if not present:
            if self.empty_since is None:
                self.empty_since = now
            return False

        self.pause(now)
        trigger = self.armed or self.absent >= 10
        self.armed = False
        self.absent = 0.0
        return trigger


class EventStore:
    def __init__(self, root):
        self.root = Path(root)
        self.database = self.root / "events.db"
        (self.root / "snapshots").mkdir(exist_ok=True)
        with closing(sqlite3.connect(self.database)) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY,
                recorded_at TEXT NOT NULL,
                confidence REAL NOT NULL,
                snapshot TEXT NOT NULL UNIQUE
            )""")

    def save(self, frame, timestamp, confidence):
        import cv2

        relative = f"snapshots/{uuid4().hex}.jpg"
        path = self.root / relative
        try:
            if not cv2.imwrite(str(path), frame):
                raise OSError("Could not save snapshot")
            with closing(sqlite3.connect(self.database)) as db, db:
                db.execute(
                    "INSERT INTO events (recorded_at, confidence, snapshot) VALUES (?, ?, ?)",
                    (timestamp.isoformat(timespec="seconds"), confidence, relative),
                )
        except Exception:
            path.unlink(missing_ok=True)
            raise

    def latest(self):
        with closing(sqlite3.connect(self.database)) as db:
            db.row_factory = sqlite3.Row
            return db.execute("SELECT * FROM events ORDER BY id DESC LIMIT 10").fetchall()
