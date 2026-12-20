import asyncio
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from datetime import timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analytics as a


class AnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old = a.CACHE_DIR, a.ANALYTICS_DB
        a.CACHE_DIR = self.temp.name
        a.ANALYTICS_DB = os.path.join(self.temp.name, "analytics.db")
        a.init_db()
        self.meta = {"anon_user_id": "visitor-123", "session_id": "session-123"}

    def tearDown(self):
        a.CACHE_DIR, a.ANALYTICS_DB = self.old
        self.temp.cleanup()

    def event(self, name, eid, props=None, **overrides):
        d = dict(v=2,event=name,event_id=eid,props=props or {},**self.meta)
        d.update(overrides)
        self.assertTrue(a.save_event(a.EventIn(**d)))

    def generate(self, result, date="2002-07-01", meta=None):
        @a.observe_operation("generation")
        def handler(req):
            if isinstance(result, Exception):
                raise result
            return {"tracks": result}
        return handler(SimpleNamespace(analytics=self.meta if meta is None else meta,
                                       date=date,genre="Alternative",hours=1.0))

    def test_legacy_migration_and_public_privacy(self):
        private = "a-private-exact-date-or-token"
        now = a._stamp(a.utcnow()-timedelta(days=1))
        with sqlite3.connect(a.ANALYTICS_DB) as c:
            c.execute("INSERT INTO events(ts,event,anon_user_id,session_id,props_json) VALUES(?,?,?,?,?)",
                (now,"search_results","legacy-private-user","legacy-private-session",
                 json.dumps({"query":"2002-07-01 - Alternative","result_count":17,"token":private})))
            c.execute("INSERT INTO events(ts,event,anon_user_id,session_id,props_json) VALUES(?,?,?,?,?)",
                (now,"search_zero_results","legacy-private-user","legacy-private-session","{}"))
        a.init_db()
        self.event("page_view","event-111",{"page":"home","device":"mobile","channel":"search","token":private})
        self.event("page_view","event-111",{"page":"home"})
        self.generate([{}])
        d = a.get_dashboard("all")
        self.assertEqual(d["overview"]["generated"],2)
        self.assertEqual(d["overview"]["generation_requests"],3)
        self.assertEqual(d["overview"]["visitors"],1)
        self.assertEqual(d["services"]["generation"]["completed"],1)
        self.assertEqual(d["decades"],[{"decade":"2000s","count":2}])
        self.assertEqual(d["heatmap"],[])
        self.assertEqual(a.get_recent_activity(),[])
        public=json.dumps(d)
        for secret in (private,"2002-07-01","legacy-private-user","visitor-123","session-123"):
            self.assertNotIn(secret,public)
        with sqlite3.connect(a.ANALYTICS_DB) as c:
            self.assertEqual(c.execute("SELECT COUNT(*) FROM events").fetchone()[0],2)
            self.assertNotIn(private,"".join(x[0] for x in c.execute("SELECT props_json FROM analytics_v2")))

    def test_outcomes_and_test_opt_out(self):
        self.generate([{}])
        self.generate([])
        with self.assertRaises(RuntimeError):
            self.generate(RuntimeError("private error"))
        self.generate([{}],meta={"opt_out":True})
        self.generate([{}],meta={"test":True})
        self.event("page_view","event-test",test=True)
        self.event("search_results","event-old",v=1,props={"query":"secret"})
        d=a.get_dashboard("today")
        self.assertEqual(d["overview"]["visitors"],0)
        self.assertEqual(d["overview"]["generated"],1)
        self.assertEqual(d["services"]["generation"]["empty"],1)
        self.assertEqual(d["services"]["generation"]["error"],1)
        self.assertEqual(d["services"]["generation"]["success_rate"],33.3)

    def test_ordered_sessions_and_provider_coverage(self):
        self.event("page_view","event-111",{"page":"home","channel":"search","device":"desktop"})
        self.generate([{},{}])
        @a.observe_operation("youtube_resolve")
        def youtube(req):
            return {"ids":["id1"]}
        youtube(SimpleNamespace(analytics=self.meta,tracks=[{},{}]))
        self.event("youtube_playback","event-222")
        @a.observe_operation("apple_export")
        def apple(req):
            return {"added_count":1,"total_tracks":2}
        apple(SimpleNamespace(analytics=self.meta,tracks=[{},{}]))
        @a.observe_operation("spotify_export")
        async def spotify(req):
            return {"added_count":2,"add_success":False}
        asyncio.run(spotify(SimpleNamespace(analytics=self.meta,tracks=[{},{}])))
        self.event("page_view","event-333",session_id="session-456")
        d=a.get_dashboard("30d")
        self.assertEqual(d["overview"]["returning_visitors"],1)
        self.assertEqual([r["sessions"] for r in d["funnel"]],[2,1,1,1])
        self.assertEqual(d["services"]["youtube"]["coverage_rate"],50)
        self.assertEqual(d["services"]["apple"]["coverage_rate"],50)
        self.assertEqual(d["services"]["spotify"]["empty"],1)
        self.assertEqual(d["overview"]["spotify_exports"],0)
        self.assertEqual(len(d["series"]),30)

    def test_mixed_legacy_time_formats(self):
        now = a.utcnow() - timedelta(days=1)
        aware = now.replace(tzinfo=timezone.utc)
        offset = aware.astimezone(timezone(-timedelta(hours=5)))
        legacy = [now.isoformat(), aware.isoformat() + "Z",
                  now.isoformat() + "Z", offset.isoformat(), "invalid timestamp"]
        with sqlite3.connect(a.ANALYTICS_DB) as c:
            for ts in legacy:
                c.execute("INSERT INTO events(ts,event,anon_user_id,session_id,props_json) VALUES(?,?,?,?,?)",
                    (ts, "search_results", "old-browser", "old-session",
                     json.dumps({"query": "2002-07-01 - Alternative", "result_count": 17})))
        for period in ("7d", "30d", "90d", "all"):
            d = a.get_dashboard(period)
            self.assertEqual(d["overview"]["generated"], 4)
            self.assertEqual(sum(r["generated"] for r in d["series"]), 4)
            self.assertEqual(d["decades"], [{"decade": "2000s", "count": 4}])
        with sqlite3.connect(a.ANALYTICS_DB) as c:
            self.assertEqual(c.execute("SELECT COUNT(*) FROM events").fetchone()[0], 5)

    def test_empty_and_range(self):
        d=a.get_dashboard("30d")
        self.assertIsNone(d["overview"]["generation_success_rate"])
        self.assertIsNone(d["client_tracking_since"])
        self.assertEqual(len(d["series"]),30)
        with self.assertRaises(ValueError):a.get_dashboard("nonsense")


if __name__ == "__main__":
    unittest.main()
