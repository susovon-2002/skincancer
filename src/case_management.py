"""Consent-gated, local research case store, separate from prediction history."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import uuid

from src.config import RESULTS

DB_PATH = RESULTS / "research_cases.sqlite3"
IMAGE_DIR = RESULTS / "research_cases" / "images"


def connect(path: Path = DB_PATH) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA busy_timeout=10000")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS cases (
            case_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            history_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS lesions (
            lesion_id TEXT PRIMARY KEY,
            case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
            location TEXT NOT NULL,
            notes TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS examinations (
            examination_id TEXT PRIMARY KEY,
            case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
            lesion_id TEXT NOT NULL REFERENCES lesions(lesion_id) ON DELETE CASCADE,
            created_at TEXT NOT NULL,
            image_sha256 TEXT NOT NULL,
            image_path TEXT,
            output_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS reviewer_reviews (
            review_id TEXT PRIMARY KEY,
            examination_id TEXT NOT NULL REFERENCES examinations(examination_id) ON DELETE CASCADE,
            reviewer_id TEXT NOT NULL,
            reviewed_at TEXT NOT NULL,
            independent_observations TEXT NOT NULL,
            independent_classification TEXT NOT NULL,
            model_agreement TEXT NOT NULL,
            verified_findings TEXT NOT NULL,
            status TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_lesions_case ON lesions(case_id);
        CREATE INDEX IF NOT EXISTS idx_examinations_case ON examinations(case_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_reviews_exam ON reviewer_reviews(examination_id);
    """)
    return db


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_examination(case_id: str, lesion_id: str, location: str, history: dict,
                     output: dict, image_sha256: str, *, consent: bool,
                     image_bytes: bytes | None = None,
                     image_storage_consent: bool = False,
                     lesion_notes: str = "", path: Path = DB_PATH) -> str:
    """Store a case/exam only after explicit consent; image storage is separate opt-in."""
    if not consent:
        raise PermissionError("Explicit consent is required to store case history or examination results.")
    if image_bytes is not None and not image_storage_consent:
        image_bytes = None
    exam_id = str(output.get("examination_id") or uuid.uuid4())
    created = _now()
    stored_image = None
    created_image = False
    if image_bytes:
        digest = hashlib.sha256(image_bytes).hexdigest()
        if digest != image_sha256:
            raise ValueError("Image content does not match the examination image hash.")
        suffix = str(output.get("upload_metadata", {}).get("format", "JPEG")).lower()
        suffix = {"jpeg": ".jpg", "png": ".png", "webp": ".webp"}.get(suffix, ".jpg")
        IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        dest = IMAGE_DIR / f"{digest}{suffix}"
        if not dest.exists():
            temp = dest.with_suffix(dest.suffix + ".tmp")
            temp.write_bytes(image_bytes)
            temp.replace(dest)
            created_image = True
        stored_image = str(dest.relative_to(RESULTS))
    safe_output = {k: v for k, v in output.items() if k not in {"image_bytes", "rgb", "overlay"}}
    try:
        with connect(path) as db:
            db.execute("INSERT INTO cases(case_id,created_at,updated_at,history_json) VALUES(?,?,?,?) "
                       "ON CONFLICT(case_id) DO UPDATE SET updated_at=excluded.updated_at,history_json=excluded.history_json",
                       (case_id, created, created, json.dumps(history, ensure_ascii=False)))
            db.execute("INSERT OR IGNORE INTO lesions(lesion_id,case_id,location,notes,created_at) VALUES(?,?,?,?,?)",
                       (lesion_id, case_id, location, lesion_notes, created))
            existing = db.execute("SELECT case_id FROM lesions WHERE lesion_id=?", (lesion_id,)).fetchone()
            if not existing or existing["case_id"] != case_id:
                raise ValueError("Lesion ID already belongs to a different case.")
            db.execute("INSERT INTO examinations(examination_id,case_id,lesion_id,created_at,image_sha256,image_path,output_json) VALUES(?,?,?,?,?,?,?)",
                       (exam_id, case_id, lesion_id, created, image_sha256, stored_image,
                        json.dumps(safe_output, ensure_ascii=False, default=str)))
    except Exception:
        # If the DB write failed, remove only the image just created by this call.
        if stored_image and created_image:
            candidate = RESULTS / stored_image
            try:
                candidate.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    return exam_id


def list_cases(query: str = "", path: Path = DB_PATH) -> list[dict]:
    with connect(path) as db:
        rows = db.execute("SELECT c.case_id,c.created_at,c.updated_at,COUNT(DISTINCT l.lesion_id) lesions,"
                          "COUNT(DISTINCT e.examination_id) examinations FROM cases c "
                          "LEFT JOIN lesions l ON l.case_id=c.case_id LEFT JOIN examinations e ON e.case_id=c.case_id "
                          "WHERE c.case_id LIKE ? GROUP BY c.case_id ORDER BY c.updated_at DESC", (f"%{query}%",)).fetchall()
        return [dict(row) for row in rows]


def cases_older_than(days: int, path: Path = DB_PATH) -> list[str]:
    if int(days) <= 0: return []
    cutoff=(datetime.now(timezone.utc).timestamp()-int(days)*86400)
    with connect(path) as db:
        rows=db.execute("SELECT case_id,updated_at FROM cases").fetchall()
    found=[]
    for row in rows:
        try: age=datetime.fromisoformat(row["updated_at"]).timestamp()
        except ValueError: continue
        if age < cutoff: found.append(row["case_id"])
    return found


def get_case(case_id: str, path: Path = DB_PATH) -> dict | None:
    with connect(path) as db:
        case = db.execute("SELECT * FROM cases WHERE case_id=?", (case_id,)).fetchone()
        if not case: return None
        result = dict(case); result["history"] = json.loads(result.pop("history_json"))
        lesions = db.execute("SELECT * FROM lesions WHERE case_id=? ORDER BY created_at", (case_id,)).fetchall()
        result["lesions"] = [dict(x) for x in lesions]
        exams = db.execute("SELECT * FROM examinations WHERE case_id=? ORDER BY created_at DESC", (case_id,)).fetchall()
        result["examinations"] = []
        for row in exams:
            item = dict(row); item["output"] = json.loads(item.pop("output_json")); result["examinations"].append(item)
        reviews = db.execute("SELECT r.* FROM reviewer_reviews r JOIN examinations e USING(examination_id) WHERE e.case_id=? ORDER BY reviewed_at DESC", (case_id,)).fetchall()
        result["reviews"] = [dict(x) for x in reviews]
        return result


def add_review(examination_id: str, reviewer_id: str, observations: str,
               classification: str, agreement: str, verified_findings: str,
               status: str, path: Path = DB_PATH) -> str:
    review_id = str(uuid.uuid4())
    with connect(path) as db:
        if not db.execute("SELECT 1 FROM examinations WHERE examination_id=?", (examination_id,)).fetchone():
            raise KeyError("Examination record was not found.")
        db.execute("INSERT INTO reviewer_reviews VALUES(?,?,?,?,?,?,?,?,?)",
                   (review_id, examination_id, reviewer_id.strip() or "Anonymous reviewer", _now(),
                    observations, classification, agreement, verified_findings, status))
    return review_id


def delete_case(case_id: str, path: Path = DB_PATH) -> list[Path]:
    """Delete one confirmed case and return its stored image paths for cleanup."""
    with connect(path) as db:
        rows = db.execute("SELECT DISTINCT image_path FROM examinations WHERE case_id=? AND image_path IS NOT NULL", (case_id,)).fetchall()
        db.execute("DELETE FROM cases WHERE case_id=?", (case_id,))
        removable=[]
        for row in rows:
            still_used=db.execute("SELECT 1 FROM examinations WHERE image_path=? LIMIT 1",(row["image_path"],)).fetchone()
            if not still_used: removable.append(RESULTS / row["image_path"])
        return removable


def export_case(case_id: str, path: Path = DB_PATH) -> dict:
    case = get_case(case_id, path)
    if case is None: raise KeyError("Case record was not found.")
    return case
