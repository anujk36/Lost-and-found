"""
db.py — Standalone database utilities.
Run directly to inspect or reset the database.

Usage:
    python db.py show        # print all items
    python db.py reset       # drop and recreate the table
    python db.py stats       # summary statistics
"""

import sqlite3
import sys
import os
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "lost_and_found.db")


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS items (
            id          TEXT PRIMARY KEY,
            type        TEXT NOT NULL,
            label       TEXT NOT NULL,
            description TEXT,
            location    TEXT,
            contact     TEXT,
            image_path  TEXT,
            confidence  REAL,
            date_posted TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()
    print("Database initialised.")


def show_all():
    conn = get_conn()
    rows = conn.execute("SELECT * FROM items ORDER BY date_posted DESC").fetchall()
    conn.close()
    if not rows:
        print("No items in database.")
        return
    for r in rows:
        print(
            f"[{r['id']}] {r['type'].upper()} | {r['label']} | "
            f"{r['location']} | {r['contact']} | {r['date_posted']}"
        )


def stats():
    conn = get_conn()
    total   = conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]
    n_lost  = conn.execute("SELECT COUNT(*) FROM items WHERE type='lost'").fetchone()[0]
    n_found = conn.execute("SELECT COUNT(*) FROM items WHERE type='found'").fetchone()[0]
    labels  = conn.execute(
        "SELECT label, COUNT(*) as c FROM items GROUP BY label ORDER BY c DESC LIMIT 5"
    ).fetchall()
    conn.close()
    print(f"Total: {total}  |  Lost: {n_lost}  |  Found: {n_found}")
    print("Top categories:", ", ".join(f"{r['label']}({r['c']})" for r in labels))


def reset():
    conn = get_conn()
    conn.execute("DROP TABLE IF EXISTS items")
    conn.commit()
    conn.close()
    init_db()
    print("Database reset.")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "show"
    init_db()
    {"show": show_all, "stats": stats, "reset": reset}.get(cmd, show_all)()