import json
import os
import sqlite3
import tempfile
import time
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from chart_catalog import ChartSelectionError, parse_selection, public_catalog, resolve_chart
from playlist_creator import ChartEntry, ChartResult, title_matches_slug
import youtube_resolver as yt

def track(artist="Puddle of Mudd",title="Drift & Die"):
    return SimpleNamespace(artist=artist,title=title)

def candidate(vid="AAAAAAAAAAA",score=90,verified=True):
    return yt.Candidate(vid,"Puddle of Mudd - Drift & Die",score,oembed_verified=verified)

RELEASE={
    "artists":[{"name":"Puddle Of Mudd"}],
    "tracklist":[{"title":"Drift & Die","duration":"3:35"}],
    "videos":[
        {"uri":"https://www.youtube.com/watch?v=WRONGSONG01","title":"Puddle Of Mudd - Control","duration":280,"embed":True},
        {"uri":"https://www.youtube.com/watch?v=AAAAAAAAAAA","title":"Puddle Of Mudd - Drift and Die (Official Music Video)","duration":214,"embed":True},
        {"uri":"https://youtu.be/BBBBBBBBBBB","title":"Drift & Die (Official Audio)","duration":215,"embed":True},
        {"uri":"https://youtu.be/CCCCCCCCCCC","title":"Puddle of Mudd - Drift & Die (Cover)","duration":214,"embed":True},
        {"uri":"https://youtu.be/DDDDDDDDDDD","title":"Puddle of Mudd - Drift & Die","duration":214,"embed":False},
    ]
}

class ChartRulesTests(unittest.TestCase):
    def test_exact_boundaries(self):
        today=date(2026,12,21)
        for g in public_catalog(today)["genres"]:
            c=resolve_chart(None,g["genre"])
            first=date.fromisoformat(c.start)
            self.assertEqual(parse_selection(c.start,c,today),first)
            with self.assertRaises(ChartSelectionError):
                parse_selection(date.fromordinal(first.toordinal()-1).isoformat(),c,today)
        self.assertEqual(len(public_catalog(today)["genres"]),7)

    def test_pre_alternative_rock_and_pop_are_rejected(self):
        for name in ("Rock","Alternative","Pop","Dance/Electronic"):
            with self.subTest(name=name), self.assertRaises(ChartSelectionError):
                parse_selection("1967-07-01",resolve_chart(None,name))
        self.assertEqual(parse_selection("1967-07-01",resolve_chart(None,"Hot-100")),date(1967,7,1))

    def test_no_genre_substitution(self):
        self.assertEqual(resolve_chart(None,"R&B/Hip-Hop").slugs,("r-b-hip-hop-songs",))
        self.assertEqual(resolve_chart(None,"Dance/Electronic").slugs,("dance-electronic-songs",))
        self.assertNotIn("hot-100",resolve_chart(None,"Pop").slugs)
        self.assertNotIn("hot-100",resolve_chart(None,"Rock").slugs)
        self.assertEqual(resolve_chart("97X Tampa",None).genre,"Alternative")
        self.assertEqual(resolve_chart(None,"hot100").genre,"Hot-100")
        with self.assertRaises(ChartSelectionError):
            resolve_chart(None,"unknown")

    def test_rnb_gap_and_future(self):
        chart=resolve_chart(None,"R&B/Hip-Hop")
        for d in ("1963-11-24","1964-07-01","1965-01-23"):
            with self.subTest(d=d), self.assertRaises(ChartSelectionError):
                parse_selection(d,chart)
        self.assertEqual(parse_selection("1965-01-30",chart),date(1965,1,30))
        with self.assertRaises(ChartSelectionError):
            parse_selection("2026-12-22",chart,date(2026,12,21))
        for invalid in ("2002-02-29","2002-7-01","not date"):
            with self.assertRaises(ChartSelectionError):
                parse_selection(invalid,chart)

    def test_reject_cross_genre_redirect(self):
        self.assertFalse(title_matches_slug("alternative-airplay","Billboard Hot 100 Chart"))
        self.assertTrue(title_matches_slug("alternative-airplay","Alternative Airplay Chart"))

class MatchTests(unittest.TestCase):
    def test_wrong_song_and_junk_are_rejected(self):
        matches=yt.candidates_from_release(RELEASE,"Puddle of Mudd","Drift & Die")
        self.assertEqual([c.id for c in matches],["AAAAAAAAAAA","BBBBBBBBBBB"])
        for v in ("Puddle of Mudd - Control","Puddle of Mudd - Drift & Die REACTION",
                  "Puddle of Mudd - Drift & Die karaoke","Puddle of Mudd - Drift & Die / Control",
                  "Puddle of Mudd - Drift & Die slowed down","Somebody Else Drift & Die"):
            self.assertIsNone(yt.match_score("Puddle of Mudd","Drift & Die",v,release_confirmed=True),v)

    def test_title_only_requires_identity_and_official_metadata(self):
        self.assertIsNone(yt.match_score("Puddle of Mudd","Drift & Die","Drift and Die"))
        self.assertIsNotNone(yt.match_score("Puddle of Mudd","Drift & Die","Drift and Die","Puddle of Mudd - Topic"))
        self.assertIsNotNone(yt.match_score("Wings","Live and Let Die","Wings - Live and Let Die"))
        self.assertIsNotNone(yt.match_score("Beyoncé Featuring Jay-Z","Déjà Vu","Beyonce featuring Jay-Z - Deja Vu (Official Video)"))

    def test_duration_and_url_validation(self):
        self.assertIsNone(yt.match_score("Puddle of Mudd","Drift & Die","Puddle of Mudd - Drift & Die",duration=16))
        self.assertIsNone(yt.match_score("Puddle of Mudd","Drift & Die","Puddle of Mudd - Drift & Die",duration=900,expected_duration=214))
        self.assertIsNone(yt.youtube_id("https://example.com/watch?v=AAAAAAAAAAA"))
        self.assertIsNone(yt.youtube_id("https://youtube.com.bad.example/watch?v=AAAAAAAAAAA"))
        self.assertIsNone(yt.release_path({"resource_url":"https://evil.example/releases/1"}))
        self.assertEqual(yt.youtube_id("https://youtu.be/AAAAAAAAAAA"),"AAAAAAAAAAA")

    def test_oembed_mismatch_or_deleted(self):
        response=Mock(status_code=200)
        response.json.return_value={"type":"video","title":"Puddle of Mudd - Control","author_name":"Puddle of Mudd"}
        with patch.object(yt,"_oembed_blocked",0),patch.object(yt.requests,"get",return_value=response):
            self.assertIsNone(yt.validate_oembed(candidate(),"Puddle of Mudd","Drift & Die",time.monotonic()+5))
            response.json.return_value={"type":"video","title":"Drift & Die","author_name":"Puddle of Mudd - Topic"}
            self.assertTrue(yt.validate_oembed(candidate(),"Puddle of Mudd","Drift & Die",time.monotonic()+5).oembed_verified)
            response.status_code=404
            self.assertIsNone(yt.validate_oembed(candidate(),"Puddle of Mudd","Drift & Die",time.monotonic()+5))

    def test_transient_oembed_is_not_mistaken_for_invalid_video(self):
        response=Mock(status_code=429)
        with patch.object(yt,"_oembed_blocked",0),patch.object(yt.requests,"get",return_value=response):
            c=yt.Candidate("AAAAAAAAAAA","Drift & Die",90)
            self.assertFalse(yt.validate_oembed(c,"Puddle of Mudd","Drift & Die",time.monotonic()+5).oembed_verified)

    def test_discovery_tries_next_release_and_avoids_bad_urls(self):
        results={"results":[{"resource_url":"https://evil.example/releases/1"},
                             {"resource_url":"https://api.discogs.com/releases/12"},
                             {"resource_url":"https://api.discogs.com/releases/13"}]}
        with patch.object(yt,"discogs_get",side_effect=[results,{"videos":[RELEASE["videos"][0]]},RELEASE]) as req,patch.object(yt,"validate_oembed",side_effect=lambda c,*args:c):
            matches,temporary=yt.discover("Puddle of Mudd","Drift & Die","secret",time.monotonic()+10)
            self.assertFalse(temporary)
            self.assertEqual([c.id for c in matches],["AAAAAAAAAAA","BBBBBBBBBBB"])
            self.assertEqual(req.call_count,3)

    def test_discovery_continues_after_oembed_rejects_first_release(self):
        results={"results":[{"resource_url":"https://api.discogs.com/releases/12"},
                            {"resource_url":"https://api.discogs.com/releases/13"}]}
        first=dict(RELEASE,videos=[RELEASE["videos"][1]])
        second=dict(RELEASE,videos=[RELEASE["videos"][2]])
        with patch.object(yt,"discogs_get",side_effect=[results,first,second,{"results":[]}]),patch.object(yt,"validate_oembed",side_effect=lambda c,*args:None if c.id=="AAAAAAAAAAA" else c):
            matches,temporary=yt.discover("Puddle of Mudd","Drift & Die","secret",time.monotonic()+10)
            self.assertFalse(temporary)
            self.assertEqual([c.id for c in matches],["BBBBBBBBBBB"])

class CacheQueueTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def test_legacy_cache_is_ignored_and_new_cache_reused(self):
        old=Path(self.temp.name)/"yt_cache.sqlite"
        with sqlite3.connect(old) as c:
            c.execute("CREATE TABLE cache (k TEXT,video_id TEXT,ts INTEGER)")
            c.execute("INSERT INTO cache VALUES (?,?,?)",("puddle of mudd :: drift die","WRONGSONG01",1))
        with patch.object(yt,"discover",return_value=([candidate(),candidate("BBBBBBBBBBB",80)],False)) as discover:
            first=yt.resolve_tracks([track(),track()],50,self.temp.name,"token")
            second=yt.resolve_tracks([track()],50,self.temp.name,"token")
        self.assertEqual(discover.call_count,1)
        self.assertEqual(first["ids"],["AAAAAAAAAAA"])
        self.assertEqual(first["matched_count"],2)
        self.assertEqual(first["matches"][1]["alternates"],["BBBBBBBBBBB"])
        self.assertEqual(second["ids"],first["ids"])
        with sqlite3.connect(old) as c:
            self.assertEqual(c.execute("SELECT video_id FROM cache").fetchone()[0],"WRONGSONG01")

    def test_expiring_miss_and_transient(self):
        with patch.object(yt,"discover",return_value=([],True)) as discover:
            r=yt.resolve_tracks([track()],50,self.temp.name,"token")
            self.assertEqual(r["deferred_count"],1)
            yt.resolve_tracks([track()],50,self.temp.name,"token")
            self.assertEqual(discover.call_count,2)
        with patch.object(yt,"discover",return_value=([],False)) as discover:
            yt.resolve_tracks([track()],50,self.temp.name,"token")
            yt.resolve_tracks([track()],50,self.temp.name,"token")
            self.assertEqual(discover.call_count,1)
        cache=yt.VideoCache(self.temp.name)
        cache.put(yt.key_for(track().artist,track().title),["AAAAAAAAAAA"],-1)
        self.assertIsNone(cache.get(yt.key_for(track().artist,track().title)))
        cache.close()

    def test_feedback_does_not_poison_global_cache(self):
        key=yt.key_for(track().artist,track().title)
        cache=yt.VideoCache(self.temp.name)
        cache.put(key,["AAAAAAAAAAA"],60)
        self.assertFalse(cache.report(key,"BBBBBBBBBBB"))
        self.assertTrue(cache.report(key,"AAAAAAAAAAA"))
        self.assertTrue(cache.report(key,"AAAAAAAAAAA"))
        self.assertEqual(cache.conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0],1)
        self.assertEqual(cache.get(key),["AAAAAAAAAAA"])
        cache.close()

    def test_queue_budget_cap_and_unique_video_for_different_songs(self):
        with patch.object(yt,"discover",return_value=([candidate()],False)) as discover:
            r=yt.resolve_tracks([track(),track(title="Other")]+[track()]*60,100,self.temp.name,"token")
        self.assertEqual(r["considered_count"],50)
        self.assertEqual(r["matched_count"],49)
        self.assertEqual(r["ids"],["AAAAAAAAAAA"])
        self.assertEqual(discover.call_count,2)

    def test_endpoint_contract_and_gating_without_upstream(self):
        import main
        from fastapi.testclient import TestClient
        client=TestClient(main.app)
        with patch.object(main,"fetch_chart_entries_strict") as fetch:
            bad=client.post("/v1/simulate",json={"date":"1967-07-01","genre":"Alternative","analytics":{"opt_out":True}})
            self.assertEqual(bad.status_code,422)
            self.assertIn("1988",bad.json()["detail"])
            fetch.assert_not_called()
            fetch.return_value=ChartResult([ChartEntry(i,f"Artist {i}",f"Track {i}") for i in range(1,40)],"r-b-hip-hop-songs","2002-07-06")
            good=client.post("/v1/simulate",json={"date":"2002-07-01","genre":"R&B/Hip-Hop","hours":1,"analytics":{"opt_out":True}})
            self.assertEqual(good.status_code,200,good.text)
            self.assertEqual(good.json()["chart"]["name"],"Hot R&B/Hip-Hop Songs")
            self.assertEqual(fetch.call_args.args[0],["r-b-hip-hop-songs"])
        self.assertEqual(client.get("/v1/charts/availability").status_code,200)
        with patch.object(main,"YT_VERIFIED_CACHE_DIR",self.temp.name),patch.object(main,"DISCOGS_TOKEN","mock"),patch.object(yt,"discover",return_value=([candidate()],False)):
            response=client.post("/v1/yt/resolve",json={"tracks":[vars(track())],"analytics":{"opt_out":True}})
            self.assertEqual(response.status_code,200,response.text)
            self.assertEqual(response.json()["ids"],["AAAAAAAAAAA"])
            self.assertEqual(response.json()["matched_count"],1)
            self.assertTrue(client.post("/v1/yt/report",json={**vars(track()),"video_id":"AAAAAAAAAAA"}).json()["recorded"])

if __name__=="__main__":unittest.main()
