import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import session_store


class SessionStoreTest(unittest.TestCase):
    def test_import_retry_and_report_persistence(self):
        record = {'date': '2026-12-19T10:00:00Z', 'exercise': 'squat', 'reps': 5}
        report = {'exercise': 'squat', 'pose_track': [[0, {'leftHip': [0.2, 0.5]}]]}
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                session_store, 'DATABASE', Path(tmp) / 'sessions.sqlite3'):
            session_store.import_legacy([record, record], [record])
            session_store.import_legacy([record, record], [record])
            self.assertEqual(len(session_store.list_records('history')), 2)
            self.assertEqual(len(session_store.list_records('workout')), 1)
            session_store.save('history', record, report, 'new-session')
            session_store.save('history', record, report, 'new-session')
            self.assertEqual(len(session_store.list_records('history')), 3)
            self.assertEqual(session_store.load_report('new-session'), report)
            session_store.clear_history()
            self.assertEqual(session_store.list_records('history'), [])
            self.assertEqual(len(session_store.list_records('workout')), 1)
