from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

_DEFAULT_DB_PATH = os.getenv("AUDIT_DB_PATH", "audit_log.duckdb")


class AuditLogger:
    """Thread-safe DuckDB audit logger for verification verdicts."""

    def __init__(self, db_path: str | Path = _DEFAULT_DB_PATH) -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            conn = duckdb.connect(self.db_path)
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS verify_audit (
                        request_id VARCHAR PRIMARY KEY,
                        created_at TIMESTAMPTZ NOT NULL,
                        action VARCHAR NOT NULL,
                        passed BOOLEAN NOT NULL,
                        score DOUBLE NOT NULL,
                        issue_count INTEGER NOT NULL,
                        latency_ms DOUBLE NOT NULL,
                        use_nli BOOLEAN NOT NULL,
                        violation_types VARCHAR NOT NULL,
                        issues_json VARCHAR NOT NULL,
                        answer_preview VARCHAR NOT NULL
                    )
                    """
                )
            finally:
                conn.close()

    def log(
        self,
        *,
        request_id: str,
        action: str,
        passed: bool,
        score: float,
        issue_count: int,
        latency_ms: float,
        use_nli: bool,
        violation_types: list[str],
        issues: list[dict[str, Any]],
        answer: str,
    ) -> None:
        """Append a single verification verdict row (called asynchronously post-response)."""
        now = datetime.now(timezone.utc)
        answer_preview = answer[:300]
        violation_str = ",".join(sorted(set(violation_types)))
        issues_json = json.dumps(issues, default=str)

        with self._lock:
            conn = duckdb.connect(self.db_path)
            try:
                conn.execute(
                    """
                    INSERT INTO verify_audit (
                        request_id, created_at, action, passed, score,
                        issue_count, latency_ms, use_nli, violation_types,
                        issues_json, answer_preview
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        request_id,
                        now,
                        action,
                        passed,
                        score,
                        issue_count,
                        latency_ms,
                        use_nli,
                        violation_str,
                        issues_json,
                        answer_preview,
                    ],
                )
            finally:
                conn.close()

    def fetch_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return the most recent audit log rows for quick inspection."""
        with self._lock:
            conn = duckdb.connect(self.db_path, read_only=True)
            try:
                cursor = conn.execute(
                    """
                    SELECT
                        request_id,
                        CAST(created_at AS VARCHAR) AS created_at,
                        action,
                        passed,
                        score,
                        issue_count,
                        latency_ms,
                        use_nli,
                        violation_types,
                        answer_preview
                    FROM verify_audit
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    [limit],
                )
                cols = [desc[0] for desc in cursor.description]
                return [dict(zip(cols, row, strict=True)) for row in cursor.fetchall()]
            finally:
                conn.close()