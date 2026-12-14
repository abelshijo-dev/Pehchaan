import os
import sqlite3
from datetime import datetime, timezone

import numpy as np

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "missing_persons.db")


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS persons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                age INTEGER,
                gender TEXT,
                last_known_location TEXT,
                contact_info TEXT,
                description TEXT,
                embedding BLOB NOT NULL,
                registered_at TEXT NOT NULL
            )
        """)


def embedding_to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def blob_to_embedding(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def insert_person(name, age, gender, location, contact, description, vec) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            """INSERT INTO persons
               (name, age, gender, last_known_location, contact_info,
                description, embedding, registered_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (name, age, gender, location, contact, description,
             embedding_to_blob(vec), datetime.now(timezone.utc).isoformat()),
        )
        return cur.lastrowid


def person_exists(name, contact) -> bool:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT 1 FROM persons WHERE lower(name)=lower(?) AND IFNULL(contact_info,'')=IFNULL(?, '')",
            (name, contact),
        ).fetchone()
        return row is not None


def _public(row):
    d = dict(row)
    d.pop("embedding", None)  # never send biometric data to the frontend
    return d


def list_persons():
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM persons ORDER BY id").fetchall()
        return [_public(r) for r in rows]


def get_person(pid: int):
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM persons WHERE id=?", (pid,)).fetchone()
        return _public(row) if row else None


def get_all_with_embeddings():
    with get_conn() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM persons").fetchall()]