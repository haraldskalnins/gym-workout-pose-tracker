"""Local SQLite history and workout storage."""
from contextlib import closing, contextmanager
import hashlib
import json
from pathlib import Path
import sqlite3
import uuid

DATABASE = Path(__file__).with_name('.gym-sessions.sqlite3')
KINDS = ('history', 'workout')


@contextmanager
def database():
    with closing(sqlite3.connect(DATABASE, timeout=10)) as db, db:
        db.execute('''CREATE TABLE IF NOT EXISTS records (
            kind TEXT NOT NULL, id TEXT NOT NULL, date TEXT NOT NULL,
            data TEXT NOT NULL, report TEXT,
            PRIMARY KEY (kind, id)
        )''')
        db.execute('CREATE INDEX IF NOT EXISTS records_date ON records(kind, date DESC)')
        yield db


def insert_record(db, kind, record, record_id, report=None):
    if kind not in KINDS or not isinstance(record, dict):
        raise ValueError('Invalid session record.')
    if not isinstance(record.get('date'), str) or not isinstance(record.get('exercise'), str):
        raise ValueError('Session date and exercise are required.')
    db.execute('''INSERT OR IGNORE INTO records (kind, id, date, data, report)
                  VALUES (?, ?, ?, ?, ?)''',
               (kind, record_id, record['date'], json.dumps(record),
                json.dumps(report) if report is not None else None))


def save(kind, record, report=None, record_id=None):
    record_id = record_id or uuid.uuid4().hex
    if not isinstance(record_id, str) or len(record_id) > 128:
        raise ValueError('Invalid session ID.')
    with database() as db:
        insert_record(db, kind, record, record_id, report)
    return record_id


def import_legacy(history, workout):
    with database() as db:
        for kind, records in (('history', history), ('workout', workout)):
            if not isinstance(records, list):
                raise ValueError('Invalid legacy session list.')
            counts = {}
            for record in records:
                digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
                counts[digest] = counts.get(digest, 0) + 1
                insert_record(db, kind, record, f'legacy-{digest}-{counts[digest]}')


def list_records(kind):
    if kind not in KINDS:
        raise ValueError('Unknown storage type.')
    with database() as db:
        return [dict(json.loads(data), id=record_id, has_report=bool(has_report))
                for record_id, data, has_report in db.execute(
                    'SELECT id, data, report IS NOT NULL FROM records WHERE kind=? ORDER BY date DESC, rowid DESC',
                    (kind,))]


def load_report(record_id):
    with database() as db:
        row = db.execute('SELECT report FROM records WHERE kind=? AND id=?', ('history', record_id)).fetchone()
    return json.loads(row[0]) if row and row[0] else None


def clear_history():
    with database() as db:
        db.execute('DELETE FROM records WHERE kind=?', ('history',))
