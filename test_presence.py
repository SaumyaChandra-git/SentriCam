import unittest
from datetime import datetime, timezone
from tempfile import TemporaryDirectory

import numpy as np

from presence import EventStore, Presence


class PresenceTests(unittest.TestCase):
    def test_continuous_presence_and_threshold(self):
        p = Presence()
        self.assertTrue(p.observe(True, 0))
        self.assertFalse(p.observe(True, 100))
        self.assertFalse(p.observe(False, 101))
        self.assertFalse(p.observe(True, 110.9))
        p.observe(False, 111)
        p.observe(False, 119)
        self.assertTrue(p.observe(True, 121))
        self.assertFalse(p.observe(True, 122))

    def test_disabled_time_does_not_count(self):
        p = Presence()
        p.observe(True, 0)
        p.pause(1)
        self.assertFalse(p.observe(True, 90))
        p.observe(False, 91)
        p.pause(96)
        self.assertFalse(p.observe(True, 200))
        p.observe(False, 201)
        p.pause(206)
        p.observe(False, 500)
        self.assertTrue(p.observe(True, 505))

    def test_latest_ten_and_snapshot_paths(self):
        with TemporaryDirectory() as root:
            store = EventStore(root)
            for _ in range(12):
                store.save(np.zeros((16, 16, 3), dtype=np.uint8), datetime.now(timezone.utc), .8)
            rows = EventStore(root).latest()
            self.assertEqual([row["id"] for row in rows], list(range(12, 2, -1)))
            for row in rows:
                self.assertTrue((store.root / row["snapshot"]).is_file())
                self.assertEqual(row["confidence"], .8)
