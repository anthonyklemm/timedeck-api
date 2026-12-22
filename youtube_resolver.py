"""Conservative Discogs -> YouTube matching (no YouTube API key required).

Old unverified video IDs are intentionally not imported. Candidates must match
the song and artist; oEmbed confirms live public metadata when reachable.
Embedding availability can still vary by region/client, so return alternates.
"""
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import json
import logging
import re
import sqlite3
import threading
import time
import unicodedata

import requests

log = logging.getLogger("timedeck-api")
VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
DISCOGS_HOST = "https://api.discogs.com"
USER_AGENT = "TapeDeckTimeMachine/2.0 (+https://tapedecktimemachine.com)"
MAX_CANDIDATES = 3
MAX_QUEUE = 50
REQUEST_BUDGET = 75
POSITIVE_TTL = 7 * 86400
DISCOGS_ONLY_TTL = 86400
MISS_TTL = 15 * 60
MAX_CACHE_ROWS = 25000

_lock = threading.Lock()
_next_discogs = 0.0
_discogs_blocked = 0.0
_oembed_blocked = 0.0
# Recognized additions to a music video title, not words in the song itself.
_FORMAT = re.compile(
    r"\b(?:official(?: music)? video|official audio|official lyric(?:s)? video|"
    r"official visualizer|music video|lyric(?:s)? video|lyrics|audio only|"
    r"provided to youtube|album version|radio edit|original version|"
    r"remaster(?:ed)?(?: \d{4})?|hd|hq|4k|1080p|official)\b"
)
_BAD = re.compile(
    r"\b(?:cover(?:ed)?|reaction|reacts|tutorial|karaoke|instrumental|"
    r"remix(?:ed)?|mashup|sped up|slowed(?: down)?|nightcore|"
    r"live(?: at| in| from| version| performance)?|concert|acoustic|"
    r"full album|compilation|medley|tribute|ai cover|shorts)\b"
)


def norm(value) -> str:
    value = unicodedata.normalize("NFKD", str(value or "").casefold())
    value = "".join(c for c in value if not unicodedata.combining(c))
    value = value.replace("&", " and ").replace("’", "'").replace("'", "")
    value = re.sub(r"[^\w]+", " ", value, flags=re.UNICODE).strip()
    return re.sub(r"\b(?:feat|ft)\b", "featuring", value)


def main_artist(artist) -> str:
    return norm(artist).split(" featuring ",1)[0]


def key_for(artist: str, title: str) -> str:
    # JSON encoding avoids delimiter collisions; do not collapse featured credits.
    return json.dumps([norm(artist), norm(title)], ensure_ascii=False, separators=(",", ":"))


def phrase(haystack: str, needle: str) -> bool:
    return bool(needle) and f" {needle} " in f" {haystack} "


def remove_phrase(text: str, target: str) -> str:
    if not target:
        return text
    return re.sub(r"(?<!\w)" + re.escape(target) + r"(?!\w)", " ", text, count=1)


def tidy(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def youtube_id(uri: str) -> str | None:
    try:
        u = urlparse(uri)
        if u.scheme not in ("https", "http"):
            return None
        if u.hostname in ("www.youtube.com", "youtube.com", "m.youtube.com", "music.youtube.com"):
            if u.path == "/watch":
                v = parse_qs(u.query).get("v", [""])[0]
            elif u.path.startswith(("/embed/", "/v/")):
                v = u.path.split("/")[2]
            else:
                return None
        elif u.hostname == "youtu.be":
            v = u.path.strip("/")
        else:
            return None
        return v if VIDEO_ID.fullmatch(v) else None
    except (TypeError, ValueError, IndexError):
        return None


def duration_seconds(raw) -> int | None:
    try:
        if type(raw) is int:
            return raw if raw > 0 else None
        if isinstance(raw, str) and re.fullmatch(r"\d{1,3}:\d{2}", raw):
            m, s = map(int, raw.split(":"))
            return 60*m+s if s < 60 else None
    except (TypeError, ValueError):
        pass
    return None


def match_score(artist: str, title: str, video_title: str, author: str = "",
                release_confirmed: bool = False, duration=None, expected_duration=None) -> int | None:
    """Require exact title after removing known format labels and performer credit.

    Artist-only matches and substring-only title matches are never accepted.
    A title-only video is eligible only with a confirmed release or artist uploader.
    """
    song, performer, full_artist = norm(title), main_artist(artist), norm(artist)
    candidate, uploader = norm(video_title), norm(author)
    if not song or not performer or not candidate or not phrase(candidate, song):
        return None
    # Remove the actual song before examining modifiers so 'Live and Let Die'
    # or 'Cover Me' are not mistaken for unwanted versions.
    remainder = remove_phrase(candidate, song)
    explicit_artist = phrase(tidy(remainder), performer)
    # Full artist credit (including featuring) takes precedence when present.
    if phrase(tidy(remainder), full_artist):
        remainder = remove_phrase(remainder, full_artist)
    else:
        remainder = remove_phrase(remainder, performer)
        if " featuring " in full_artist:
            # A requested featured credit may follow the song instead of the artist.
            remainder = remove_phrase(remainder, "featuring "+full_artist.split(" featuring ",1)[1])
    compact_uploader = uploader.replace(" ","")
    compact_performer = performer.replace(" ","")
    artist_uploader = phrase(uploader, performer) or any(
        compact_uploader == compact_performer+suffix for suffix in ("vevo","topic","official")
    )
    if not (explicit_artist or artist_uploader or release_confirmed):
        return None
    if _BAD.search(remainder):
        return None
    # Do not match the first line of a multi-song title; unknown content is
    # deliberately rejected. A featured credit is accepted only if requested.
    remainder = tidy(_FORMAT.sub(" ", remainder))
    if remainder:
        return None
    dur, expected = duration_seconds(duration), duration_seconds(expected_duration)
    if dur is not None:
        if expected and abs(dur-expected) > max(75, expected*0.35):
            return None
        if not expected and not 50 <= dur <= 900:
            return None
    score = 60 + (18 if explicit_artist else 0) + (12 if artist_uploader else 0) + (8 if release_confirmed else 0)
    if artist_uploader and ("topic" in uploader or "vevo" in uploader or "official" in uploader):
        score += 6
    if "official" in candidate:
        score += 4
    if dur is not None:
        score += 4
    return score


def release_artist_matches(artists, performer: str) -> bool:
    if not isinstance(artists, list):
        return False
    # Discogs names can include a disambiguation suffix, e.g. Artist (2).
    return any(norm(re.sub(r"\s*\(\d+\)$", "", str(a.get("name", "")))) == performer
               for a in artists if isinstance(a, dict))


def release_track(release: dict, artist: str, title: str) -> tuple[bool, int | None]:
    performer, song = main_artist(artist), norm(title)
    release_artist = release_artist_matches(release.get("artists"), performer)
    tracks=release.get("tracklist")
    for track in tracks if isinstance(tracks,list) else []:
        if not isinstance(track, dict) or norm(track.get("title")) != song:
            continue
        track_artists = track.get("artists") or []
        if release_artist_matches(track_artists, performer) or (not track_artists and release_artist):
            return True, duration_seconds(track.get("duration"))
    return False, None


@dataclass(frozen=True)
class Candidate:
    id: str
    title: str
    score: int
    duration: int | None = None
    expected_duration: int | None = None
    release_confirmed: bool = False
    oembed_verified: bool = False


def candidates_from_release(release: dict, artist: str, title: str) -> list[Candidate]:
    confirmed, expected = release_track(release, artist, title)
    out = []
    videos=release.get("videos")
    for v in (videos if isinstance(videos,list) else [])[:40]:
        if not isinstance(v, dict) or v.get("embed") is False:
            continue
        vid = youtube_id(v.get("uri", ""))
        vt = str(v.get("title") or "")
        dur = duration_seconds(v.get("duration"))
        score = match_score(artist,title,vt,release_confirmed=confirmed,duration=dur,expected_duration=expected)
        if vid and score is not None:
            out.append(Candidate(vid, vt, score, dur, expected, confirmed))
    return sorted(out, key=lambda c: (-c.score, c.id))


class Deferred(Exception):
    """Transient upstream or deadline failures; never write a negative cache."""


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds < 1:
        raise Deferred()
    return seconds


def discogs_get(path: str, token: str, deadline: float, params: dict | None = None) -> dict:
    global _next_discogs, _discogs_blocked
    # Global pace between concurrent requests in this process, not a sleep for
    # each track. Never hold the lock during network I/O.
    with _lock:
        now = time.monotonic()
        if now < _discogs_blocked:
            raise Deferred()
        slot = max(now, _next_discogs)
        if slot + 1 >= deadline:
            raise Deferred()
        _next_discogs = slot + 1.1
    time.sleep(max(0.0, slot-time.monotonic()))
    with _lock:
        if time.monotonic() < _discogs_blocked:
            raise Deferred()
    try:
        r = requests.get(DISCOGS_HOST+path, params=params,
            headers={"User-Agent": USER_AGENT, "Authorization": f"Discogs token={token}"},
            timeout=min(6.0, remaining(deadline)), allow_redirects=False)
        if r.status_code == 429:
            try:
                delay=max(5,min(120,int(r.headers.get("Retry-After","60"))))
            except ValueError:
                delay=60
            with _lock:
                _discogs_blocked=max(_discogs_blocked,time.monotonic()+delay)
            raise Deferred()
        if r.status_code == 404:
            return {}
        if r.status_code != 200:
            raise Deferred()
        value=r.json()
        if not isinstance(value,dict):
            raise Deferred()
        return value
    except (requests.RequestException, ValueError):
        raise Deferred() from None


def release_path(result: dict) -> str | None:
    # Never follow arbitrary URLs supplied by third-party metadata.
    url = result.get("resource_url")
    if isinstance(url, str):
        m = re.fullmatch(r"https://api\.discogs\.com(/(?:releases|masters)/\d+)", url)
        if m:
            return m.group(1)
    return None


def validate_oembed(c: Candidate, artist: str, title: str, deadline: float) -> Candidate | None:
    """Public oEmbed can corroborate title/uploader but cannot guarantee playback.
    On temporary errors retain the strict Discogs match with a shorter TTL.
    """
    global _oembed_blocked
    if time.monotonic() < _oembed_blocked:
        return c
    try:
        r=requests.get("https://www.youtube.com/oembed",
            params={"url":"https://www.youtube.com/watch?v="+c.id,"format":"json"},
            headers={"User-Agent": USER_AGENT},timeout=min(3.0, remaining(deadline)),allow_redirects=False)
        if r.status_code in (401, 404, 410):
            return None
        if r.status_code != 200:
            # Avoid hammering a provider blocking requests from this host.
            _oembed_blocked=time.monotonic()+300
            return c
        meta=r.json()
        if not isinstance(meta,dict) or meta.get("type")!="video":
            return None
        # Once live metadata is available require independent artist identity,
        # not merely the release association supplied by Discogs.
        score=match_score(artist,title,meta.get("title",""),meta.get("author_name",""),
            release_confirmed=False,duration=c.duration,expected_duration=c.expected_duration)
        if score is None:
            return None
        return Candidate(c.id,c.title,score+10+(8 if c.release_confirmed else 0),c.duration,c.expected_duration,c.release_confirmed,True)
    except (requests.RequestException, ValueError, Deferred):
        _oembed_blocked=time.monotonic()+300
        return c


def discover(artist: str, title: str, token: str, deadline: float) -> tuple[list[Candidate], bool]:
    """Bounded search: structured release lookup, then free text if needed.
    Return a flag indicating incomplete upstream work, so misses aren't cached.
    """
    if not token:
        return [], True
    found, paths, tried, transient = {}, set(), set(), False
    for params in (
        {"artist":artist,"track":title,"type":"release","per_page":5,"page":1},
        {"q":f"{artist} - {title}","type":"release","per_page":5,"page":1},
    ):
        if len(paths)>=3:
            break
        try:
            result=discogs_get("/database/search",token,deadline,params)
            rows=result.get("results")
            if not isinstance(rows,list):
                raise Deferred()
            for row in rows[:5]:
                if not isinstance(row,dict):
                    continue
                path=release_path(row)
                if not path or path in paths:
                    continue
                if len(paths)>=3:
                    break
                paths.add(path)
                release=discogs_get(path,token,deadline)
                for c in candidates_from_release(release,artist,title):
                    if c.id in tried or len(tried)>=MAX_CANDIDATES+1:
                        continue
                    tried.add(c.id)
                    vetted=validate_oembed(c,artist,title,deadline)
                    if vetted:
                        found[c.id]=vetted
                    if len(found)>=MAX_CANDIDATES:
                        break
                # A credible release often contains all versions. Avoid three
                # extra calls per popular track; only probe more when necessary.
                if any(c.release_confirmed and c.score>=82 for c in found.values()):
                    break
            if found:
                break
        except Deferred:
            transient=True
            break
    return sorted(found.values(),key=lambda c:(-c.score,c.id))[:MAX_CANDIDATES],transient


class VideoCache:
    """Separate schema, no reads/writes to the formerly unverified yt_cache.sqlite."""
    def __init__(self, directory: str):
        Path(directory).mkdir(parents=True,exist_ok=True)
        self.conn=sqlite3.connect(str(Path(directory)/"yt_verified_v2.sqlite"),timeout=3)
        self.conn.execute("PRAGMA busy_timeout=3000")
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("CREATE TABLE IF NOT EXISTS matches (k TEXT PRIMARY KEY, ids TEXT NOT NULL, expires INTEGER NOT NULL)")
        self.conn.execute("CREATE TABLE IF NOT EXISTS feedback (k TEXT NOT NULL, video TEXT NOT NULL, day INTEGER NOT NULL, PRIMARY KEY(k,video,day))")
        self.conn.commit()

    def close(self):
        self.conn.close()

    def get(self,key):
        row=self.conn.execute("SELECT ids FROM matches WHERE k=? AND expires>?",(key,int(time.time()))).fetchone()
        if row is None:
            return None
        try:
            ids=json.loads(row[0])
            if isinstance(ids,list) and len(ids)<=MAX_CANDIDATES and all(isinstance(x,str) and VIDEO_ID.fullmatch(x) for x in ids):
                return ids
        except (TypeError,ValueError):
            pass
        return None

    def put(self,key,ids,ttl):
        now=int(time.time())
        with self.conn:
            self.conn.execute("DELETE FROM matches WHERE expires<=?",(now,))
            self.conn.execute("INSERT OR REPLACE INTO matches VALUES (?,?,?)",(key,json.dumps(ids),now+ttl))
            # Bound storage even for a public unauthenticated endpoint.
            self.conn.execute("DELETE FROM matches WHERE k IN (SELECT k FROM matches ORDER BY expires DESC LIMIT -1 OFFSET ?)",(MAX_CACHE_ROWS,))

    def report(self,key,vid):
        # A client may flag a cached candidate only. Feedback is deduplicated
        # daily; it cannot invalidate other listeners' cache or expose user IDs.
        ids=self.get(key)
        if ids is None or vid not in ids:
            return False
        day=int(time.time())//86400
        with self.conn:
            self.conn.execute("DELETE FROM feedback WHERE day<?",(day-30,))
            self.conn.execute("INSERT OR IGNORE INTO feedback VALUES (?,?,?)",(key,vid,day))
            self.conn.execute("DELETE FROM feedback WHERE rowid IN (SELECT rowid FROM feedback ORDER BY day DESC LIMIT -1 OFFSET ?)",(MAX_CACHE_ROWS,))
        return True


def resolve_tracks(tracks, limit: int, directory: str, token: str, budget: float = REQUEST_BUDGET) -> dict:
    deadline=time.monotonic()+budget
    limit=max(1,min(MAX_QUEUE,int(limit or MAX_QUEUE)))
    # Legacy response stays a deduplicated list of video IDs; the web can
    # preserve intentional radio repeats using indexed matches.
    considered=min(len(tracks),limit)
    matches, ids, seen, memo, assigned = [], [], set(), {}, {}
    deferred=0
    cache=None
    try:
        try:
            cache=VideoCache(directory)
        except sqlite3.Error:
            log.warning("Verified YouTube cache unavailable; resolving without cache")
        for index,t in enumerate(tracks[:considered]):
            artist,title=t.artist.strip(),t.title.strip()
            if not artist or not title or len(artist)>240 or len(title)>240:
                continue
            key=key_for(artist,title)
            if key not in memo:
                try:
                    cached=cache.get(key) if cache else None
                except sqlite3.Error:
                    cached=None
                if cached is not None:
                    memo[key]=(cached,False)
                elif time.monotonic()+1>=deadline:
                    memo[key]=([],True)
                else:
                    cs,temporary=discover(artist,title,token,deadline)
                    videos=[c.id for c in cs]
                    memo[key]=(videos,temporary)
                    if cache and (videos or not temporary):
                        try:
                            ttl=(POSITIVE_TTL if all(c.oembed_verified for c in cs) else DISCOGS_ONLY_TTL) if videos else MISS_TTL
                            cache.put(key,videos,ttl)
                        except sqlite3.Error:
                            log.warning("Could not update verified YouTube cache")
            videos,temporary=memo[key]
            usable=[v for v in videos if assigned.get(v,key)==key]
            if not usable:
                deferred+=int(temporary)
                continue
            chosen=usable[0]
            assigned[chosen]=key
            # Reserve alternate IDs for this song too, preventing cross-song contamination.
            for vid in usable:
                assigned[vid]=key
            matches.append({"index":index,"id":chosen,"alternates":usable[1:]})
            if chosen not in seen:
                seen.add(chosen);ids.append(chosen)
        return {"ids":ids,"matches":matches,"requested_count":len(tracks),"considered_count":considered,
                "matched_count":len(matches),"deferred_count":deferred}
    finally:
        if cache:
            cache.close()
