"""TapeDeck analytics: versioned, privacy-minimized collection and public aggregates."""
import functools
import inspect
import json
import logging
import math
import os
import re
import sqlite3
import statistics
import time
import uuid
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field

log = logging.getLogger("timedeck-api")
CACHE_DIR = os.getenv("CACHE_DIR", "/data")
ANALYTICS_DB = os.path.join(CACHE_DIR, "analytics.db")
GENRES = {
    "alternative": "Alternative", "rock": "Rock", "pop": "Pop",
    "hot-100": "Hot-100", "country": "Country", "r&b/hip-hop": "R&B/Hip-Hop",
    "dance/electronic": "Dance/Electronic", "hip-hop/r&b": "R&B/Hip-Hop",
    "top 40": "Hot-100",
}
PROVIDERS = {"youtube", "apple", "spotify"}
CLIENT_EVENTS = {"page_view", "service_selected", "youtube_playback", "youtube_open",
                 "youtube_share", "auth_start", "auth_success", "auth_error",
                 "youtube_player_error"}
RANGES = {"today": 1, "7d": 7, "30d": 30, "90d": 90, "all": None}
ID_RE = re.compile(r"^[a-zA-Z0-9_-]{8,80}$")
YEAR_RE = re.compile(r"^(\d{4})(?:-\d{2}-\d{2})?")


class EventIn(BaseModel):
    v: int = Field(1, ge=1, le=2)
    event: str = Field(max_length=64)
    ts: Optional[datetime] = None  # Keep accepting old clients; trust server time instead.
    anon_user_id: str = Field(default="", max_length=128)
    session_id: str = Field(default="", max_length=128)
    props: Dict[str, Any] = Field(default_factory=dict)
    event_id: Optional[str] = Field(default=None, max_length=80)
    test: bool = False


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _stamp(dt):
    return dt.isoformat(timespec="microseconds")


def _legacy_timestamp(raw):
    """Normalize old naive, UTC-offset and redundant-offset-Z timestamps to UTC."""
    if not isinstance(raw, str):
        return None
    value = raw.strip()
    # Earlier clients stored strings such as 2025-11-11T16:51:01.250000+00:00Z.
    if re.search(r"[+-]\d{2}:\d{2}Z$", value):
        value = value[:-1]
    try:
        dt = datetime.fromisoformat(value)
        return dt.astimezone(timezone.utc).replace(tzinfo=None) if dt.tzinfo else dt
    except (ValueError, OverflowError, TypeError):
        return None


def _conn():
    os.makedirs(CACHE_DIR, exist_ok=True)
    conn = sqlite3.connect(ANALYTICS_DB, timeout=1.0)
    conn.execute("PRAGMA busy_timeout=1000")
    return conn


@contextmanager
def _connection():
    conn = _conn()
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db():
    """No destructive migration: preserve the legacy table, add v2 separately."""
    with _connection() as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("""CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, event TEXT NOT NULL,
            anon_user_id TEXT NOT NULL, session_id TEXT NOT NULL, props_json TEXT NOT NULL)""")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts)")
        conn.execute("""CREATE TABLE IF NOT EXISTS analytics_v2 (
            event_id TEXT PRIMARY KEY, ts TEXT NOT NULL, event TEXT NOT NULL,
            anon_user_id TEXT NOT NULL, session_id TEXT NOT NULL,
            props_json TEXT NOT NULL, source TEXT NOT NULL, is_test INTEGER NOT NULL DEFAULT 0)""")
        conn.execute("CREATE INDEX IF NOT EXISTS v2_ts ON analytics_v2(ts)")
        conn.execute("CREATE INDEX IF NOT EXISTS v2_event_ts ON analytics_v2(event,ts)")
        conn.execute("CREATE INDEX IF NOT EXISTS v2_user_event ON analytics_v2(anon_user_id,event,ts)")
        conn.execute("CREATE TABLE IF NOT EXISTS analytics_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute("INSERT OR IGNORE INTO analytics_meta VALUES ('v2_started_at', ?)", (_stamp(utcnow()),))
    log.info("Analytics schema ready (legacy events preserved)")


def _identifier(value):
    return value if isinstance(value, str) and ID_RE.fullmatch(value) else ""


def _choice(value, choices, default="unknown"):
    return value if isinstance(value, str) and value in choices else default


def _genre(value):
    return GENRES.get(value.strip().lower(), "Unknown") if isinstance(value, str) else "Unknown"


def _year(value):
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        return None
    m = YEAR_RE.match(str(value))
    if m and 1900 <= int(m.group(1)) <= utcnow().year + 1:
        return int(m.group(1))
    return None


def _number(value, maximum=1000000):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return max(0, min(int(value), maximum))
    return None


def _hours(value):
    return {0.5: "0.5", 1: "1", 2: "2", 3: "3"}.get(value, "Other") if isinstance(value, (int, float)) else "Unknown"


def _safe_insert(event, props, uid="", sid="", source="server", test=False, event_id=None):
    """Analytics must never break the music product or leak secret exception messages."""
    try:
        with _connection() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO analytics_v2 VALUES (?,?,?,?,?,?,?,?)",
                (event_id or str(uuid.uuid4()), _stamp(utcnow()), event, uid, sid,
                 json.dumps(props, separators=(",", ":")), source, int(test)),
            )
        return True
    except Exception:
        log.warning("Analytics event could not be stored")
        return False


def save_event(e: EventIn):
    """Legacy clients can still POST; operational metrics now come from the API."""
    if e.v != 2 or e.event not in CLIENT_EVENTS:
        return True
    uid, sid, eid = _identifier(e.anon_user_id), _identifier(e.session_id), _identifier(e.event_id)
    if not uid or not sid or not eid:
        return True
    # All fields are allowlisted. No arbitrary query text, timestamps, referrer URLs,
    # credentials, raw error text, playlist IDs or precise search dates are stored.
    props = {"platform": "web"}
    if e.event == "page_view":
        props.update(
            page=_choice(e.props.get("page"), {"home", "app"}),
            device=_choice(e.props.get("device"), {"mobile", "desktop"}),
            channel=_choice(e.props.get("channel"), {"direct", "search", "social", "referral", "campaign"}),
        )
    elif e.event in {"service_selected", "auth_start", "auth_success", "auth_error"}:
        props["provider"] = _choice(e.props.get("provider"), PROVIDERS)
    return _safe_insert(e.event, props, uid, sid, "client", e.test, eid)


def _observe(kind, req, result, error, elapsed):
    meta = getattr(req, "analytics", None)
    meta = meta if isinstance(meta, dict) else {}
    if meta.get("opt_out") is True:
        return
    uid, sid = _identifier(meta.get("anon_user_id")), _identifier(meta.get("session_id"))
    if not uid or not sid:
        uid = sid = ""
    props = {"platform": "web" if uid and sid else "legacy",
             "outcome": "error" if error else "success", "took_ms": _number(elapsed)}
    if kind == "generation":
        props.update(year=_year(getattr(req, "date", "")), genre=_genre(getattr(req, "genre", None)),
                     hours=_hours(getattr(req, "hours", None)))
        if not error:
            count = len(result.get("tracks", [])) if isinstance(result, dict) else 0
            props["result_count"] = count
            if count == 0:
                props["outcome"] = "empty"
    elif kind == "youtube_resolve":
        props["provider"] = "youtube"
        props["requested_count"] = len(getattr(req, "tracks", []))
        if not error:
            count = len(result.get("ids", [])) if isinstance(result, dict) else 0
            props["resolved_count"] = count
            if count == 0:
                props["outcome"] = "empty"
    else:
        props["provider"] = "apple" if kind == "apple_export" else "spotify"
        props["requested_count"] = len(getattr(req, "tracks", []))
        if not error:
            added = _number(result.get("added_count")) if isinstance(result, dict) else 0
            # Spotify's existing response can report matched URIs even when add failed.
            if isinstance(result, dict) and result.get("add_success") is False:
                added = 0
            props["added_count"] = added or 0
            if not added:
                props["outcome"] = "empty"
    if error:
        code = getattr(error, "status_code", None)
        props["status_class"] = "4xx" if isinstance(code, int) and 400 <= code < 500 else "5xx"
    _safe_insert(kind, props, uid, sid, "server", meta.get("test") is True)


def observe_operation(kind):
    """Record one authoritative completed request, including exceptions, unchanged response."""
    def decorate(fn):
        def finish(req, result, error, start):
            try:
                _observe(kind, req, result, error, (time.perf_counter() - start) * 1000)
            except Exception:
                log.warning("Analytics instrumentation failed")
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def wrapped(req, *args, **kwargs):
                start = time.perf_counter()
                result = None
                error = None
                try:
                    result = await fn(req, *args, **kwargs)
                    return result
                except Exception as exc:
                    error = exc
                    raise
                finally:
                    finish(req, result, error, start)
        else:
            @functools.wraps(fn)
            def wrapped(req, *args, **kwargs):
                start = time.perf_counter()
                result = None
                error = None
                try:
                    result = fn(req, *args, **kwargs)
                    return result
                except Exception as exc:
                    error = exc
                    raise
                finally:
                    finish(req, result, error, start)
        return wrapped
    return decorate


def _props(raw):
    try:
        p = json.loads(raw)
        return p if isinstance(p, dict) else {}
    except (ValueError, TypeError):
        return {}


def _legacy_record(row):
    ts, event, _, _, raw = row
    p = _props(raw)
    if event in {"search_results", "search_zero_results"} or (event == "error_client" and p.get("name") == "search_error"):
        if event == "search_zero_results" or (event == "search_results" and p.get("result_count") == 0):
            outcome = "empty"
        elif event == "error_client":
            outcome = "error"
        else:
            outcome = "success"  # Historical event semantics, not a server-verified result.
        query = p.get("query") if isinstance(p.get("query"), str) else ""
        parts = query.split(" - ", 1)
        return (ts, "generation", "", "", {"platform": "historical", "outcome": outcome,
                "year": _year(p.get("year_or_range")) or _year(parts[0]),
                "genre": _genre(p.get("genre") or (parts[1] if len(parts) == 2 else None)),
                "hours": "Unknown", "took_ms": _number(p.get("took_ms"))})
    if event in {"export_success", "export_error"}:
        provider = _choice(p.get("provider"), {"apple", "spotify"})
        if provider == "unknown":
            return None
        count = _number(p.get("num_tracks"))
        outcome = "error" if event == "export_error" else ("empty" if count == 0 else "success")
        return (ts, provider+"_export", "", "", {"platform": "historical",
                "provider": provider, "outcome": outcome, "added_count": count,
                "took_ms": _number(p.get("took_ms"))})
    return None


def _legacy_records(conn, cutoff):
    """Read the frozen legacy events once and normalize timestamps without mutating history."""
    records = []
    cutoff_dt = datetime.fromisoformat(cutoff)
    for row in conn.execute("SELECT ts,event,'','',props_json FROM events WHERE event IN ('search_results','search_zero_results','error_client','export_success','export_error')"):
        dt = _legacy_timestamp(row[0])
        if dt is None or dt >= cutoff_dt:
            continue
        normalized = _legacy_record((_stamp(dt), *row[1:]))
        if normalized:
            records.append(normalized)
    return records


def _read_range(conn, start, end, legacy):
    start_s, end_s = _stamp(start), _stamp(end)
    result = [r for r in legacy if start_s <= r[0] < end_s]
    for ts,event,uid,sid,raw in conn.execute(
        "SELECT ts,event,anon_user_id,session_id,props_json FROM analytics_v2 WHERE ts>=? AND ts<? AND is_test=0 ORDER BY ts", (start_s,end_s)
    ):
        result.append((ts,event,uid,sid,_props(raw)))
    return result


def _pct(a, b):
    return round(a * 100 / b, 1) if b else None


def _operation(records, name):
    matched = [p for _,e,_,_,p in records if e == name]
    outcomes = Counter(p.get("outcome") for p in matched)
    timings = sorted(p["took_ms"] for p in matched if isinstance(p.get("took_ms"), (int,float)))
    return {"completed": len(matched), "success": outcomes["success"], "empty": outcomes["empty"],
            "error": outcomes["error"], "success_rate": _pct(outcomes["success"],len(matched)),
            "median_ms": round(statistics.median(timings)) if timings else None,
            "p95_ms": timings[math.ceil(.95*len(timings))-1] if timings else None}


def _overview(records):
    page = [(uid,sid,p) for _,e,uid,sid,p in records if e == "page_view"]
    gen = _operation(records,"generation")
    apple, spotify = _operation(records,"apple_export"), _operation(records,"spotify_export")
    plays = sum(e == "youtube_playback" for _,e,_,_,_ in records)
    opens = sum(e == "youtube_open" for _,e,_,_,_ in records)
    return {"visitors": len({uid for uid,_,_ in page if uid}),
            "sessions": len({sid for _,sid,_ in page if sid}),
            "page_views": len(page), "generated": gen["success"],
            "generation_requests": gen["completed"], "generation_success_rate": gen["success_rate"],
            "apple_exports": apple["success"], "spotify_exports": spotify["success"],
            "youtube_playbacks": plays, "youtube_opens": opens}


def _ordered_funnel(records):
    # All stages count distinct observed web sessions, in chronological order.
    states = {}
    for _,e,_,sid,p in sorted(records, key=lambda r:r[0]):
        if not sid:
            continue
        state = states.get(sid,0)
        if e == "page_view" and state == 0:
            states[sid] = 1
        elif e == "generation" and state >= 1:
            states[sid] = max(state, 3 if p.get("outcome") == "success" else 2)
        elif state >= 3 and (e in {"youtube_playback","youtube_open"} or (e in {"apple_export","spotify_export"} and p.get("outcome") == "success")):
            states[sid] = 4
    return [{"stage":label,"sessions":sum(s>=i for s in states.values())} for i,label in enumerate(
        ["Visited","Generation completed","Playlist generated","Played, opened or saved"],1)]


def _count_list(counter, key="name"):
    return [{key:k,"count":v} for k,v in sorted(counter.items(), key=lambda kv:(-kv[1],str(kv[0])))]


def get_dashboard(range_key="30d"):
    if range_key not in RANGES:
        raise ValueError("Invalid range")
    now = utcnow()
    midnight = now.replace(hour=0,minute=0,second=0,microsecond=0)
    days = RANGES[range_key]
    with _connection() as conn:
        cutoff = conn.execute("SELECT value FROM analytics_meta WHERE key='v2_started_at'").fetchone()[0]
        legacy = _legacy_records(conn, cutoff)
        if days is None:
            candidates = [x for x in (
                min((r[0] for r in legacy), default=None),
                conn.execute("SELECT MIN(ts) FROM analytics_v2 WHERE is_test=0").fetchone()[0],
                cutoff,
            ) if x]
            start = datetime.fromisoformat(min(candidates)).replace(hour=0,minute=0,second=0,microsecond=0)
        else:
            start = midnight - timedelta(days=days-1)
        # Half-open windows; compare complete preceding period at equivalent time of day.
        end = now
        records = _read_range(conn,start,end,legacy)
        previous = _overview(_read_range(conn,start-timedelta(days=days),end-timedelta(days=days),legacy)) if days else None
        client_since = conn.execute("SELECT MIN(ts) FROM analytics_v2 WHERE event='page_view' AND is_test=0").fetchone()[0]
        visitor_ids = {uid for _,event,uid,_,_ in records if event=="page_view" and uid}
        returning = 0
        if visitor_ids:
            # No user IDs are returned. One scan handles large groups without SQL variable limits.
            returning = sum(uid in visitor_ids for (uid,) in conn.execute(
                "SELECT anon_user_id FROM analytics_v2 WHERE event='page_view' AND is_test=0 AND ts<? GROUP BY anon_user_id HAVING COUNT(DISTINCT session_id)>=2",
                (_stamp(end),)))
    overview = _overview(records)
    overview["returning_visitors"] = returning
    overview["returning_rate"] = _pct(returning,overview["visitors"])
    # Latest data is source-verified; historic counts are explicitly marked.
    verified = [r for r in records if r[4].get("platform") != "historical"]
    generation = _operation(verified,"generation")
    youtube = _operation(verified,"youtube_resolve")
    apple = _operation(verified,"apple_export")
    spotify = _operation(verified,"spotify_export")
    resolved_records = [p for _,e,_,_,p in records if e=="youtube_resolve" and p.get("outcome") in {"success","empty"}]
    requested = sum(p.get("requested_count") or 0 for p in resolved_records)
    resolved = sum(p.get("resolved_count") or 0 for p in resolved_records)
    youtube.update(requested_tracks=requested,resolved_videos=resolved,coverage_rate=_pct(resolved,requested))
    for provider,data in (("apple",apple),("spotify",spotify)):
        ex = [p for _,e,_,_,p in records if e==provider+"_export" and p.get("platform")!="historical" and p.get("outcome") in {"success","empty"}]
        total = sum(p.get("requested_count") or 0 for p in ex)
        added = sum(p.get("added_count") or 0 for p in ex)
        data.update(requested_tracks=total,added_tracks=added,coverage_rate=_pct(added,total))
    success = [p for _,e,_,_,p in records if e=="generation" and p.get("outcome")=="success"]
    genres = Counter(p.get("genre") or "Unknown" for p in success)
    decades = Counter(f"{p['year']//10*10}s" if isinstance(p.get("year"),int) else "Unknown" for p in success)
    durations = Counter(p.get("hours") or "Unknown" for p in success)
    heatmap = Counter((f"{p['year']//10*10}s",p["genre"]) for p in success if isinstance(p.get("year"),int) and p.get("genre") not in {None,"Unknown"})
    # Public cross-tab suppresses very small groups; no exact historical date displayed.
    cells = [{"decade":d,"genre":g,"count":n} for (d,g),n in sorted(heatmap.items()) if n>=3]
    devices, channels, seen_sessions = Counter(), Counter(), set()
    for _,e,_,sid,p in sorted(records,key=lambda r:r[0]):
        if e=="page_view" and sid and sid not in seen_sessions:
            seen_sessions.add(sid)
            devices[p.get("device","unknown")] += 1
            channels[p.get("channel","unknown")] += 1
    monthly = (end-start).days>90
    def bucket(dt):
        return dt.strftime("%Y-%m" if monthly else "%Y-%m-%d")
    buckets = defaultdict(list)
    for row in records:
        try:
            buckets[bucket(datetime.fromisoformat(row[0]))].append(row)
        except (TypeError,ValueError):
            pass
    series=[]
    day=start
    while day <= end:
        key=bucket(day)
        d=_overview(buckets.get(key,[]))
        series.append({"date":key,"visitors":d["visitors"],"generated":d["generated"],
                       "music_actions":d["apple_exports"]+d["spotify_exports"]+d["youtube_playbacks"]})
        day=(day.replace(day=28)+timedelta(days=4)).replace(day=1) if monthly else day+timedelta(days=1)
    return {
        "version":2,"range":range_key,"start":_stamp(start)+"Z","end":_stamp(end)+"Z","timezone":"UTC",
        "server_tracking_since":cutoff+"Z","client_tracking_since":client_since+"Z" if client_since else None,"historical_included":any(p.get("platform")=="historical" for _,_,_,_,p in records),
        "overview":overview,"previous":previous,"series":series,"series_interval":"month" if monthly else "day",
        "funnel":_ordered_funnel(records),"genres":_count_list(genres,"genre"),
        "decades":_count_list(decades,"decade"),"durations":_count_list(durations,"hours"),
        "heatmap":cells,"devices":_count_list(devices),"channels":_count_list(channels),
        "services":{"generation":generation,"youtube":youtube,"apple":apple,"spotify":spotify},
        "youtube_player_errors":sum(e=="youtube_player_error" for _,e,_,_,_ in records),
    }


# Keep existing public routes functional during the staggered backend/frontend rollout.
# Exact searches and recent individual event properties are intentionally no longer public.
def get_today_stats():
    d=get_dashboard("today")["overview"]
    return {"searches":d["generated"],"exports":d["apple_exports"]+d["spotify_exports"],"active_users":d["visitors"]}

def get_top_searches(limit=10):
    cells=get_dashboard("all")["heatmap"]
    return [{"query":f"{c['decade']} - {c['genre']}","count":c["count"]} for c in sorted(cells,key=lambda x:-x["count"])[:limit]]

def get_genre_breakdown(limit=20):
    return get_dashboard("all")["genres"][:limit]

def get_year_breakdown(limit=20):
    return [{"year":x["decade"],"count":x["count"]} for x in get_dashboard("all")["decades"][:limit]]

def get_export_split():
    d=get_dashboard("all")["overview"]
    return {"apple":d["apple_exports"],"spotify":d["spotify_exports"]}

def get_zero_result_rate():
    d=get_dashboard("all")["overview"]
    # Retain legacy response shape but include failures so its derived success is accurate.
    misses=d["generation_requests"]-d["generated"]
    return {"pct":_pct(misses,d["generation_requests"]) or 0,"zero_count":misses,"total":d["generation_requests"]}

def get_recent_activity(limit=20):
    return []  # Retired: no raw individual activity is returned from a public endpoint.
