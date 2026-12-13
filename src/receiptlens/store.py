"""Save receipts in SQLite and read them back for the dashboard."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from receiptlens.schema import Receipt

SCHEMA = """
CREATE TABLE IF NOT EXISTS receipts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    method TEXT NOT NULL,
    subtotal REAL, tax REAL, service REAL, discount REAL, total REAL,
    needs_review INTEGER NOT NULL,
    problems TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    receipt_id INTEGER NOT NULL REFERENCES receipts(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    quantity REAL,
    price REAL
);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


def save_receipt(db_path: Path, file_name: str, method: str, receipt: Receipt, problems: list[str]) -> int:
    with closing(connect(db_path)) as conn, conn:
        cur = conn.execute(
            "INSERT INTO receipts (file_name, created_at, method, subtotal, tax, service, discount, total,"
            " needs_review, problems) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                file_name,
                datetime.now().isoformat(timespec="seconds"),
                method,
                receipt.subtotal,
                receipt.tax,
                receipt.service,
                receipt.discount,
                receipt.total,
                int(bool(problems)),
                json.dumps(problems),
            ),
        )
        receipt_id = cur.lastrowid
        conn.executemany(
            "INSERT INTO items (receipt_id, name, quantity, price) VALUES (?, ?, ?, ?)",
            [(receipt_id, i.name, i.quantity, i.price) for i in receipt.items],
        )
    return receipt_id


def list_receipts(db_path: Path) -> list[dict]:
    with closing(connect(db_path)) as conn:
        rows = conn.execute("SELECT * FROM receipts ORDER BY created_at DESC").fetchall()
    return [dict(r) | {"problems": json.loads(r["problems"])} for r in rows]


def list_items(db_path: Path) -> list[dict]:
    with closing(connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT items.*, receipts.created_at FROM items JOIN receipts ON receipts.id = items.receipt_id"
        ).fetchall()
    return [dict(r) for r in rows]


def delete_receipt(db_path: Path, receipt_id: int) -> None:
    with closing(connect(db_path)) as conn, conn:
        conn.execute("DELETE FROM receipts WHERE id = ?", (receipt_id,))
