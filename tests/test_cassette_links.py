import io
import json
import tempfile
import unittest
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
from unittest.mock import patch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
import cassette_links as links

SAMPLE = {"date":"2002-07-01","genre":"Alternative","hours":1,"repeat_gap_min":90,
          "seed":"97","label":"Summer of 2002","count":17,"tracks":[
              {"title":"Drift & Die","artist":"Puddle of Mudd"},
              {"title":"Get Free","artist":"The Vines"},
              {"title":"Sweetness","artist":"Jimmy Eat World"}]}

class CassetteLinkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        app = FastAPI()
        app.include_router(links.create_router(self.temp.name))
        self.client = TestClient(app)
    def tearDown(self):
        self.temp.cleanup()
    def create(self, data=SAMPLE):
        r=self.client.post("/v1/cassette/share",json=data)
        self.assertEqual(r.status_code,201,r.text)
        return r.json()
    def test_dedup_and_public_page(self):
        created=self.create()
        self.assertEqual(created,self.create())
        self.assertRegex(created["url"],r"^https://timedeck-api\.onrender\.com/s/[0-9a-f]{24}$")
        path=urlsplit(created["url"]).path
        page=self.client.get(path)
        self.assertEqual(page.status_code,200)
        self.assertIn('property="og:image" content="'+created["preview_url"]+'"',page.text)
        self.assertIn('property="og:title" content="Summer of 2002 — TapeDeck Time Machine"',page.text)
        self.assertIn("RECREATE THIS PLAYLIST",page.text)
        self.assertIn("noindex",page.headers["x-robots-tag"])
        self.assertEqual(self.client.head(path).status_code,200)
        self.assertEqual(self.client.get(path+"0").status_code,404)
    def test_preview_and_qr_are_png(self):
        made=self.create()
        for field,dimensions in (("preview_url",(1200,630)),("qr_url",None)):
            r=self.client.get(urlsplit(made[field]).path)
            self.assertEqual(r.status_code,200)
            self.assertEqual(r.headers["content-type"],"image/png")
            with Image.open(io.BytesIO(r.content)) as im:
                im.verify()
            with Image.open(io.BytesIO(r.content)) as im:
                if dimensions:self.assertEqual(im.size,dimensions)
                else:self.assertTrue(im.width==im.height and im.width>100)
    def test_playlist_roundtrip(self):
        item=links.normalize_payload({**SAMPLE,"genre":"R&B/Hip-Hop","hours":.5,"repeat_gap_min":0,"seed":"-12_345"})
        url=urlsplit(links.playlist_url(item))
        self.assertEqual(url.netloc,"tapedecktimemachine.com")
        self.assertEqual(parse_qs(url.query)["utm_campaign"],["cassette"])
        self.assertEqual(parse_qs(url.fragment),{"cassette":["1"],"date":[item["date"]],"genre":[item["genre"]],"hours":["0.5"],"gap":["0"],"seed":[item["seed"]]})
    def test_rejects_invalid_and_extra_fields(self):
        for patchvalue in [{"date":"2002-02-29"},{"genre":"Other"},{"hours":True},{"hours":0},{"repeat_gap_min":-1},{"seed":"hi"},{"count":3,"tracks":[]},{"analytics":{"secret":"token"}}]:
            with self.subTest(patch=patchvalue):
                self.assertEqual(self.client.post("/v1/cassette/share",json={**SAMPLE,**patchvalue}).status_code,422)
        self.assertEqual(self.client.post("/v1/cassette/share",content=b'x'*4097).status_code,413)
        self.assertEqual(self.client.post("/v1/cassette/share",content=b'['*1000+b']'*1000).status_code,422)
    def test_label_is_escaped_and_bounded(self):
        created=self.create({**SAMPLE,"label":'<script>alert("x")</script>'})
        page=self.client.get(urlsplit(created["url"]).path).text
        self.assertNotIn("<script>",page)
        self.assertIn("&lt;script&gt;",page)
        self.assertLessEqual(len(links.normalize_payload({**SAMPLE,"label":"a"*200})["label"]),48)
    def test_persistence_and_distinct_title(self):
        first=self.create()
        second=self.create({**SAMPLE,"label":"Another title"})
        self.assertNotEqual(first["url"],second["url"])
        new_app=FastAPI();new_app.include_router(links.create_router(self.temp.name))
        self.assertEqual(TestClient(new_app).get(urlsplit(first["url"]).path).status_code,200)
    def test_bounded_storage_and_rate_limit(self):
        first=self.create()
        with patch.object(links,"MAX_PER_MINUTE",1):
            self.assertEqual(self.client.post("/v1/cassette/share",json={**SAMPLE,"label":"rate"}).status_code,429)
            self.assertEqual(first,self.create())
        with patch.object(links,"MAX_RECORDS",1):
            self.assertEqual(self.client.post("/v1/cassette/share",json={**SAMPLE,"label":"cap"}).status_code,503)
            self.assertEqual(first,self.create())
    def test_all_genres_and_unicode_render(self):
        for genre in links.PALETTES:
            c=links.normalize_payload({**SAMPLE,"genre":genre,"label":"Été — 夏のミックス"})
            self.assertTrue(links.preview_png(c).startswith(b"\x89PNG"))
    def test_qr_is_made_from_exact_smart_url(self):
        from reportlab.graphics.barcode import qrencoder
        made=self.create()
        q=qrencoder.QRCode(None,qrencoder.QRErrorCorrectLevel.M)
        q.addData(made["url"]);q.make()
        with Image.open(io.BytesIO(links.qr_png(made["url"]))) as im:
            self.assertEqual(im.width,(q.getModuleCount()+8)*6)
            self.assertEqual(im.getpixel((0,0)),(255,255,255))
            for y,row in enumerate(q.modules):
                for x,dark in enumerate(row):
                    self.assertEqual(im.getpixel(((x+4)*6+3,(y+4)*6+3)),(0,0,0) if dark else (255,255,255))
if __name__=="__main__":
    unittest.main()
