"""Immutable, public cassette landing pages and social previews.
Only explicit share creation writes to a small separate database on CACHE_DIR.
"""
import hashlib
import html
import io
import json
import re
import sqlite3
import time
from datetime import date
from pathlib import Path
from urllib.parse import urlencode
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from starlette.concurrency import run_in_threadpool

PUBLIC_ORIGIN = "https://timedeck-api.onrender.com"
FRONTEND = "https://tapedecktimemachine.com/app.html"
MAX_BODY = 4096
MAX_RECORDS = 20000
MAX_PER_MINUTE = 60
ID_RE = re.compile(r"^[a-f0-9]{24}$")
SEED_RE = re.compile(r"^[+-]?[0-9](?:_?[0-9])*$")
PALETTES = {
    "Alternative": ("#b8572b", "#e99552", "#f0c079", "#eee5cb"),
    "Hot-100": ("#a63b39", "#e36a65", "#f0b3a0", "#f0e4cf"),
    "Pop": ("#a34977", "#e68bb3", "#edc5d8", "#f2e5d9"),
    "Rock": ("#a54432", "#dc7550", "#e3b082", "#eae2cf"),
    "Country": ("#7a592a", "#c9a25d", "#e6cf90", "#f1e4c5"),
    "R&B/Hip-Hop": ("#68518f", "#a08bc8", "#c0b4e5", "#ebe6df"),
    "Dance/Electronic": ("#237d7f", "#5fb9b2", "#b1dcd1", "#e2e9dd"),
}
HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Robots-Tag": "noindex, nofollow",
    "Cache-Control": "public, max-age=86400",
}


def normalize_text(value, max_length, fallback=""):
    if not isinstance(value, str):
        raise ValueError("Invalid cassette text")
    # Strip control characters and line breaks. Preserve printable Unicode.
    value = " ".join("".join(ch if ch.isprintable() else " " for ch in value).split())
    return value[:max_length] or fallback


def normalize_payload(value):
    """Accept only the explicitly public, bounded cassette fields."""
    if not isinstance(value, dict) or set(value) != {"date", "genre", "hours", "repeat_gap_min", "seed", "label", "count", "tracks"}:
        raise ValueError("Invalid cassette fields")
    ds, genre, hours, gap, seed, count = (value[k] for k in ("date", "genre", "hours", "repeat_gap_min", "seed", "count"))
    if not isinstance(ds, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", ds):
        raise ValueError("Invalid date")
    d = date.fromisoformat(ds)
    if d.year < 1900 or not isinstance(genre, str) or genre not in PALETTES:
        raise ValueError("Invalid date or genre")
    if type(hours) not in (int, float) or hours not in (0.5, 1, 2, 3):
        raise ValueError("Invalid duration")
    if type(gap) is not int or not 0 <= gap <= 9007199254740991:
        raise ValueError("Invalid repeat gap")
    if not isinstance(seed, str) or not 1 <= len(seed) <= 128 or not SEED_RE.fullmatch(seed):
        raise ValueError("Invalid seed")
    tracks = value["tracks"]
    if type(count) is not int or not 1 <= count <= 500 or not isinstance(tracks, list) or len(tracks) != min(3, count):
        raise ValueError("Invalid tracks")
    clean_tracks = []
    for track in tracks:
        if not isinstance(track, dict) or set(track) != {"title", "artist"}:
            raise ValueError("Invalid track")
        clean_tracks.append({"title": normalize_text(track["title"], 80, "Untitled track"),
                             "artist": normalize_text(track["artist"], 80, "Unknown artist")})
    return {"date": ds, "genre": genre, "hours": int(hours) if hours != 0.5 else 0.5,
            "repeat_gap_min": gap, "seed": seed,
            "label": normalize_text(value["label"], 48, d.strftime("%B %Y")),
            "count": count, "tracks": clean_tracks}


def _connect(path):
    db = sqlite3.connect(path, timeout=5)
    db.execute("""CREATE TABLE IF NOT EXISTS shared_cassettes
        (id TEXT PRIMARY KEY, payload TEXT NOT NULL, created_at INTEGER NOT NULL)""")
    db.execute("CREATE INDEX IF NOT EXISTS ix_cassette_created ON shared_cassettes(created_at)")
    return db


def save_cassette(path, value):
    value = normalize_payload(value)
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    key = hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:24]
    db = _connect(path)
    try:
        db.execute("BEGIN IMMEDIATE")
        existing = db.execute("SELECT payload FROM shared_cassettes WHERE id=?", (key,)).fetchone()
        if existing:
            if existing[0] != encoded:
                raise HTTPException(409, "Cassette ID collision")
            db.commit()
            return key
        if db.execute("SELECT COUNT(*) FROM shared_cassettes WHERE created_at>=?", (int(time.time()) - 60,)).fetchone()[0] >= MAX_PER_MINUTE:
            raise HTTPException(429, "Too many new cassette links. Try again shortly.")
        if db.execute("SELECT COUNT(*) FROM shared_cassettes").fetchone()[0] >= MAX_RECORDS:
            raise HTTPException(503, "Cassette link storage is full. Continue using the standard playlist link.")
        db.execute("INSERT INTO shared_cassettes VALUES (?, ?, ?)", (key, encoded, int(time.time())))
        db.commit()
        return key
    finally:
        db.close()


def get_cassette(path, key):
    if not ID_RE.fullmatch(key) or not Path(path).is_file():
        raise HTTPException(404, "Cassette not found")
    db = sqlite3.connect(path, timeout=5)
    try:
        row = db.execute("SELECT payload FROM shared_cassettes WHERE id=?", (key,)).fetchone()
    finally:
        db.close()
    if not row:
        raise HTTPException(404, "Cassette not found")
    return json.loads(row[0])


def urls(key):
    url = f"{PUBLIC_ORIGIN}/s/{key}"
    return {"url": url, "preview_url": url + "/preview.png", "qr_url": url + "/qr.png"}


def playlist_url(c):
    query = urlencode({"utm_source": "tapedeck_share", "utm_medium": "referral", "utm_campaign": "cassette"})
    fragment = urlencode({"cassette": "1", "date": c["date"], "genre": c["genre"], "hours": c["hours"],
                          "gap": c["repeat_gap_min"], "seed": c["seed"]})
    return FRONTEND + "?" + query + "#" + fragment


def pretty_date(c):
    d = date.fromisoformat(c["date"])
    return f"{d.strftime('%B')} {d.day}, {d.year}"


def _font(size, bold=False, mono=False):
    from PIL import ImageFont
    names = ["DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"] if mono else ["DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def _fit(draw, value, x, y, width, size, color, bold=False, mono=False, minimum=14, anchor="la"):
    value = str(value)
    font = _font(size, bold, mono)
    while size > minimum and draw.textlength(value, font=font) > width:
        size -= 1
        font = _font(size, bold, mono)
    if draw.textlength(value, font=font) > width:
        while value and draw.textlength(value + "…", font=font) > width:
            value = value[:-1]
        value += "…"
    draw.text((x, y), value, font=font, fill=color, anchor=anchor)


def preview_png(c):
    """A landscape Open Graph card, designed to avoid cropping the portrait PNG."""
    from PIL import Image, ImageDraw
    ink, accent, stripe, paper = PALETTES[c["genre"]]
    image = Image.new("RGB", (1200, 630), "#10171a")
    d = ImageDraw.Draw(image)
    for y in range(0, 630, 5):
        d.line((0, y, 1200, y), fill="#18201f")
    d.rounded_rectangle((18, 18, 1182, 612), 21, outline="#536158", width=2)
    d.rounded_rectangle((44, 42, 94, 92), 7, fill="#102219", outline="#80bd89", width=2)
    _fit(d, "TD", 69, 54, 40, 24, "#98efa6", True, True, anchor="ma")
    _fit(d, "TAPEDECK TIME MACHINE", 110, 42, 1020, 26, "#f3e9d1", True, True)
    _fit(d, "HISTORICAL RADIO ROTATIONS", 111, 74, 1020, 16, "#aebcb2", mono=True)
    d.line((44, 107, 1155, 107), fill="#526158", width=2)
    _fit(d, c["label"], 44, 127, 1110, 50, "#f6ede0", True, minimum=25)
    _fit(d, pretty_date(c).upper() + "  /  " + c["genre"].upper(), 44, 191, 1110, 22, stripe, True, True)

    # Original analog cassette, same colors and visual identity as the portrait artwork.
    x, y, w, h = 44, 248, 658, 304
    d.rounded_rectangle((x, y, x+w, y+h), 22, fill="#b9b3a1", outline="#e7dfc9", width=3)
    d.rounded_rectangle((x+12,y+12,x+w-12,y+h-12),17, fill="#a9a28f", outline="#e6ddc9", width=2)
    d.rounded_rectangle((x+27,y+27,x+w-27,y+h-53),12, fill=paper, outline="#847d6b", width=2)
    d.rounded_rectangle((x+27,y+27,x+w-27,y+68),10,fill=ink)
    d.rectangle((x+27,y+50,x+w-27,y+68),fill=ink)
    _fit(d,"SIDE A",x+42,y+36,140,20,"#fff5dc",True,True)
    _fit(d,c["genre"].upper(),x+w//2,y+36,340,19,"#fff5dc",True,True,anchor="ma")
    _fit(d,f'{int(c["hours"]*60)} MIN',x+w-42,y+36,120,20,"#fff5dc",True,True,anchor="ra")
    d.rectangle((x+27,y+68,x+w-27,y+78), fill=accent)
    d.rectangle((x+27,y+78,x+w-27,y+84), fill=stripe)
    _fit(d,c["label"],x+w//2,y+91,w-84,26,"#302e25",True,True,anchor="ma")
    d.rounded_rectangle((x+68,y+130,x+w-68,y+218),43, fill="#242a26", outline="#625c4c",width=3)
    d.rounded_rectangle((x+235,y+142,x+w-235,y+206),12,fill="#39382d",outline="#94866b",width=2)
    d.line((x+246,y+185,x+w-246,y+185),fill="#9d8055",width=7)
    for cx in (x+147,x+w-147):
        cy=y+174
        d.ellipse((cx-39,cy-39,cx+39,cy+39),fill="#262925",outline="#777162",width=2)
        for r in range(35,20,-4):
            d.ellipse((cx-r,cy-r,cx+r,cy+r),outline="#6a6050")
        d.ellipse((cx-23,cy-23,cx+23,cy+23),fill="#e1daca",outline="#332f26",width=2)
        d.ellipse((cx-14,cy-14,cx+14,cy+14),fill="#383a32")
        for dx,dy in ((0,-13),(11,-7),(11,7),(0,13),(-11,7),(-11,-7)):
            d.ellipse((cx+dx-3,cy+dy-3,cx+dx+3,cy+dy+3),fill="#e7dfc9")
    _fit(d,"CHART-DRIVEN RADIO",x+40,y+229,370,16,"#534c3f",True,True)
    _fit(d,f'{c["count"]} TRACK'+("S" if c["count"]!=1 else ""),x+w-40,y+229,170,17,"#534c3f",True,True,anchor="ra")
    d.polygon([(x+180,y+h-12),(x+207,y+h-49),(x+w-207,y+h-49),(x+w-180,y+h-12)], fill="#8e8775",outline="#615c50")
    d.rounded_rectangle((x+259,y+h-34,x+w-259,y+h-20),5,fill="#272824",outline="#d0c4a7")
    for cx in (x+16,x+w-16):
        for cy in (y+16,y+h-16):
            d.ellipse((cx-5,cy-5,cx+5,cy+5),fill="#cfc9b8",outline="#514c40")
            d.line((cx-3,cy+3,cx+3,cy-3),fill="#514c40",width=2)

    _fit(d,"ON THE TAPE",730,248,410,23,stripe,True,True)
    d.line((730,282,1155,282),fill="#526158",width=2)
    for i,t in enumerate(c["tracks"]):
        yy=294+i*82
        _fit(d,f"{i+1:02}",731,yy,38,21,accent,True,True)
        _fit(d,t["title"],775,yy,380,23,"#f4eee0",True,minimum=14)
        _fit(d,t["artist"],775,yy+31,380,17,"#aebbb2",minimum=13)
        d.line((730,yy+59,1155,yy+59),fill="#38443e")
    d.line((44,570,1155,570),fill="#67746a",width=2)
    _fit(d,"tapedecktimemachine.com",44,583,1100,23,"#9decab",True,True)
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def qr_png(url):
    from PIL import Image, ImageDraw
    from reportlab.graphics.barcode import qrencoder
    qr = qrencoder.QRCode(None, qrencoder.QRErrorCorrectLevel.M)
    qr.addData(url)
    qr.make()
    n, scale, border = qr.getModuleCount(), 6, 4
    im = Image.new("RGB", ((n+2*border)*scale,)*2, "white")
    d = ImageDraw.Draw(im)
    for y,row in enumerate(qr.modules):
        for x, dark in enumerate(row):
            if dark:
                xx, yy = (x+border)*scale, (y+border)*scale
                d.rectangle((xx,yy,xx+scale-1,yy+scale-1), fill="black")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def landing_html(c, key):
    e = html.escape
    u = urls(key)
    title = c["label"] + " — TapeDeck Time Machine"
    desc = f'{pretty_date(c)} · {c["genre"]} · {int(c["hours"]*60)} min · {c["count"]} tracks. Recreate this historical radio rotation.'
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(title)}</title><meta name="description" content="{e(desc)}">
<meta property="og:type" content="website"><meta property="og:site_name" content="TapeDeck Time Machine">
<meta property="og:title" content="{e(title)}"><meta property="og:description" content="{e(desc)}">
<meta property="og:url" content="{e(u['url'])}"><link rel="canonical" href="{e(u['url'])}">
<meta property="og:image" content="{e(u['preview_url'])}"><meta property="og:image:type" content="image/png">
<meta property="og:image:width" content="1200"><meta property="og:image:height" content="630">
<meta property="og:image:alt" content="{e(title)} cassette artwork">
<meta name="twitter:card" content="summary_large_image"><meta name="twitter:title" content="{e(title)}">
<meta name="twitter:description" content="{e(desc)}"><meta name="twitter:image" content="{e(u['preview_url'])}">
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#11191b;color:#f6ede0;font-family:system-ui,sans-serif}}
main{{max-width:780px;margin:0 auto;padding:24px 16px 40px}} img{{display:block;width:100%;height:auto;border:1px solid #47554d}}
h1{{font-size:clamp(1.5rem,5vw,2.4rem);margin:0 0 8px;overflow-wrap:anywhere}} p{{color:#b9c9bd;line-height:1.5}}
a{{display:inline-block;text-decoration:none;color:#a3f0a6}} .go{{display:block;text-align:center;background:#a3f0a6;color:#102217;font-weight:800;padding:15px;margin:16px 0;border-radius:5px}}
a:focus-visible{{outline:3px solid #fff;outline-offset:4px}} .brand{{font-family:monospace;font-weight:bold;letter-spacing:.1em}}
</style></head><body><main><a class="brand" href="https://tapedecktimemachine.com/">TAPEDECK TIME MACHINE</a>
<h1>{e(c['label'])}</h1><p>{e(desc)}</p>
<img alt="{e(title)} cassette artwork" src="{e(u['preview_url'])}" width="1200" height="630">
<a class="go" href="{e(playlist_url(c))}">RECREATE THIS PLAYLIST</a>
<p>Choose your own date or recreate this rotation on TapeDeck Time Machine.</p></main></body></html>"""


def create_router(cache_dir):
    router = APIRouter()
    path = str(Path(cache_dir) / "cassette_links.sqlite")

    @router.post("/v1/cassette/share", status_code=201)
    async def create_share(request: Request):
        # Bound input even if Content-Length is missing (chunked request).
        body = bytearray()
        async for chunk in request.stream():
            if len(body)+len(chunk)>MAX_BODY:
                raise HTTPException(413, "Cassette payload too large")
            body.extend(chunk)
        try:
            value = json.loads(body)
            key = await run_in_threadpool(save_cassette, path, value)
        except (ValueError, UnicodeError, RecursionError):
            raise HTTPException(422, "Invalid cassette payload")
        except sqlite3.Error:
            raise HTTPException(503, "Smart links temporarily unavailable")
        return urls(key)

    @router.api_route("/s/{key}", methods=["GET", "HEAD"], response_class=HTMLResponse)
    def shared_page(key: str):
        c = get_cassette(path, key)
        return HTMLResponse(landing_html(c, key), headers={**HEADERS, "Content-Security-Policy": "default-src 'none'; img-src 'self'; style-src 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'"})

    @router.api_route("/s/{key}/preview.png", methods=["GET","HEAD"])
    def shared_preview(key: str):
        c = get_cassette(path, key)
        return Response(preview_png(c), media_type="image/png", headers=HEADERS)

    @router.api_route("/s/{key}/qr.png", methods=["GET","HEAD"])
    def shared_qr(key: str):
        get_cassette(path, key)
        return Response(qr_png(urls(key)["url"]), media_type="image/png", headers=HEADERS)

    return router
