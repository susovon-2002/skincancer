"""Opt-in local prediction history. No images are stored."""
from __future__ import annotations
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

DB_PATH = Path(__file__).resolve().parents[1] / "results" / "prediction_history.sqlite3"


def connect(path: Path = DB_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE IF NOT EXISTS predictions (id INTEGER PRIMARY KEY, timestamp TEXT NOT NULL, model TEXT NOT NULL, predicted_class TEXT NOT NULL, probability REAL NOT NULL, uncertain INTEGER NOT NULL, elapsed_seconds REAL NOT NULL)")
    return db


def add_prediction(model: str, predicted_class: str, probability: float, uncertain: bool, elapsed_seconds: float, path: Path = DB_PATH) -> int:
    with connect(path) as db:
        cur = db.execute("INSERT INTO predictions(timestamp,model,predicted_class,probability,uncertain,elapsed_seconds) VALUES(?,?,?,?,?,?)",
                         (datetime.now(timezone.utc).isoformat(), model, predicted_class, probability, int(uncertain), elapsed_seconds))
        return int(cur.lastrowid)


def list_predictions(path: Path = DB_PATH):
    with connect(path) as db: return db.execute("SELECT id,timestamp,model,predicted_class,probability,uncertain,elapsed_seconds FROM predictions ORDER BY id DESC").fetchall()


def delete_prediction(row_id: int, path: Path = DB_PATH):
    with connect(path) as db: db.execute("DELETE FROM predictions WHERE id=?", (int(row_id),))


def clear_history(path: Path = DB_PATH):
    with connect(path) as db: db.execute("DELETE FROM predictions")
