from __future__ import annotations

import csv
import sqlite3
from datetime import datetime
from pathlib import Path

from . import config
from .utils import now_local_iso, today_str


class AttendanceDB:
    def __init__(self, path: Path | str = config.DATABASE_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.path))
        connection.row_factory = sqlite3.Row
        return connection

    def init_db(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS attendance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    attendance_date TEXT NOT NULL,
                    attendance_time TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(user_id, attendance_date)
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance(attendance_date)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_attendance_user ON attendance(user_id)"
            )
            connection.commit()

    def upsert_user(self, user_id: str, display_name: str) -> None:
        timestamp = now_local_iso()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO users (user_id, display_name, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    updated_at = excluded.updated_at
                """,
                (user_id, display_name, timestamp, timestamp),
            )
            connection.commit()

    def sync_users(self, users: list[dict]) -> None:
        timestamp = now_local_iso()
        with self._connect() as connection:
            for user in users:
                connection.execute(
                    """
                    INSERT INTO users (user_id, display_name, created_at, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(user_id) DO UPDATE SET
                        display_name = excluded.display_name,
                        updated_at = excluded.updated_at
                    """,
                    (user["user_id"], user["display_name"], timestamp, timestamp),
                )
            connection.commit()

    def mark_attendance(self, user_id: str, display_name: str, timestamp: datetime | None = None) -> bool:
        timestamp = timestamp or datetime.now()
        attendance_date = timestamp.strftime("%Y-%m-%d")
        attendance_time = timestamp.strftime("%H:%M:%S")
        created_at = now_local_iso()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO attendance (
                    user_id,
                    display_name,
                    attendance_date,
                    attendance_time,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, display_name, attendance_date, attendance_time, created_at),
            )
            connection.commit()
            return cursor.rowcount > 0

    def get_history(self, attendance_date: str | None = None, user_id: str | None = None, limit: int = 500) -> list[dict]:
        query = "SELECT id, user_id, display_name, attendance_date, attendance_time, created_at FROM attendance WHERE 1=1"
        params = []
        if attendance_date:
            query += " AND attendance_date = ?"
            params.append(attendance_date)
        if user_id:
            query += " AND user_id = ?"
            params.append(user_id)
        query += " ORDER BY attendance_date DESC, attendance_time DESC LIMIT ?"
        params.append(int(limit))
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def get_registered_users(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT user_id, display_name, created_at, updated_at FROM users ORDER BY user_id ASC"
            ).fetchall()
        return [dict(row) for row in rows]

    def today_count(self) -> int:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS count_value FROM attendance WHERE attendance_date = ?",
                (today_str(),),
            ).fetchone()
        return int(row["count_value"]) if row else 0

    def export_csv(self, output_path: Path | str = config.ATTENDANCE_EXPORT_PATH) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        rows = self.get_history(limit=1000000)
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["id", "user_id", "display_name", "attendance_date", "attendance_time", "created_at"],
            )
            writer.writeheader()
            writer.writerows(rows)
        return output_path

    def clear_attendance(self) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM attendance")
            connection.commit()

    def clear_users(self) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM users")
            connection.commit()
