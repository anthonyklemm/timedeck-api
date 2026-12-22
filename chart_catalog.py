"""Chart-series availability, shared by the simulator and web controls.

Dates are documented series debuts, not a guarantee that the upstream site
will serve every historical issue. Earlier predecessor charts are deliberately
not substituted. All gaps are inclusive issue dates.
"""
from dataclasses import dataclass
from datetime import date, datetime, timezone
import re


@dataclass(frozen=True)
class Chart:
    genre: str
    name: str
    start: str
    slugs: tuple[str, ...]
    aliases: tuple[str, ...] = ()
    gaps: tuple[tuple[str, str], ...] = ()
    visible: bool = True


CHARTS = (
    Chart("Alternative", "Alternative Airplay", "1988-09-10", ("alternative-airplay",), ("alt", "modern-rock", "modern rock")),
    Chart("Hot-100", "Billboard Hot 100", "1958-08-04", ("hot-100",), ("hot100", "hot 100", "top 40 hits")),
    Chart("Pop", "Pop Airplay", "1992-10-03", ("pop-songs", "pop-airplay"), ("top40", "top 40", "chr", "pop songs")),
    Chart("Rock", "Mainstream Rock Airplay", "1981-03-21", ("hot-mainstream-rock-tracks", "mainstream-rock"), ("mainstream-rock", "mainstream rock")),
    Chart("Country", "Hot Country Songs", "1958-10-20", ("country-songs", "hot-country-songs")),
    Chart("R&B/Hip-Hop", "Hot R&B/Hip-Hop Songs", "1958-10-20", ("r-b-hip-hop-songs",), ("hiphop", "hip hop", "hip-hop", "rnb", "r&b", "hip-hop/r&b", "r&b/hip hop"),
          (("1963-11-30", "1965-01-23"),)),
    Chart("Dance/Electronic", "Hot Dance/Electronic Songs", "2013-01-26", ("dance-electronic-songs",), ("dance", "electronic", "edm", "dance electronic")),
    # Retained for older station/genre API callers, not new website options.
    Chart("Adult Alternative", "Adult Alternative Airplay", "1996-01-20", ("adult-alternative-songs", "triple-a"), ("aaa", "adult-alternative"), visible=False),
    Chart("Latin", "Hot Latin Songs", "1986-09-06", ("latin-songs",), (), visible=False),
)
ALIASES = {name.casefold(): chart for chart in CHARTS for name in (chart.genre, *chart.aliases)}
STATIONS = {"kroq": "Alternative", "kiis": "Pop", "z100": "Pop", "wxrt": "Adult Alternative", "q101": "Alternative", "97x": "Alternative"}


class ChartSelectionError(ValueError):
    """A user selection that cannot map to a historical chart."""


def utc_today() -> date:
    return datetime.now(timezone.utc).date()


def resolve_chart(station: str | None, genre: str | None) -> Chart:
    if station:
        key = re.sub(r"[^a-z0-9]", "", station.casefold())
        for needle, label in STATIONS.items():
            if needle in key:
                return ALIASES[label.casefold()]
    if genre and genre.strip():
        chart = ALIASES.get(genre.strip().casefold())
        if not chart:
            raise ChartSelectionError("Unknown genre. Choose a supported TapeDeck genre.")
        return chart
    if station and station.strip():
        raise ChartSelectionError("Unknown station. Choose a supported genre instead.")
    return ALIASES["hot-100"]


def parse_selection(raw_date: str, chart: Chart, today: date | None = None) -> date:
    try:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw_date):
            raise ValueError()
        selected = date.fromisoformat(raw_date)
    except (ValueError, TypeError):
        raise ChartSelectionError("Choose a valid date in YYYY-MM-DD format.") from None
    if selected > (today or utc_today()):
        raise ChartSelectionError("Choose today or an earlier historical date.")
    if raw_date < chart.start:
        raise ChartSelectionError(f"{chart.name} starts on {chart.start}. Choose a later date or a different genre.")
    # Corresponding next-Saturday issue must also be inside the supported window.
    from datetime import timedelta
    issue = (selected + timedelta(days=(5 - selected.weekday()) % 7)).isoformat()
    if any(start <= raw_date <= end or start <= issue <= end for start, end in chart.gaps):
        raise ChartSelectionError(f"{chart.name} was not published during this period. Choose another date or genre.")
    return selected


def public_catalog(today: date | None = None) -> dict:
    return {
        "min_date": min(c.start for c in CHARTS if c.visible),
        "max_date": (today or utc_today()).isoformat(),
        "genres": [
            {"genre": c.genre, "chart": c.name, "start": c.start,
             "gaps": [{"start": a, "end": b} for a, b in c.gaps]}
            for c in CHARTS if c.visible
        ]
    }


def title_matches_slug(slug: str, title: str) -> bool:
    """Reject a clearly different known chart, even with a plausible issue date."""
    names = {
        "alternative": ("alternative airplay", "alternative songs", "modern rock tracks", "top modern rock tracks"),
        "hot-100": ("hot 100", "billboard hot 100"),
        "pop": ("pop airplay", "pop songs", "mainstream top 40"),
        "rock": ("mainstream rock airplay", "mainstream rock tracks", "album rock tracks", "top tracks"),
        "country": ("hot country songs", "hot country singles", "hot c w sides", "country songs"),
        "r&b/hip-hop": ("hot r b hip hop songs", "hot r b songs", "hot rhythm blues singles", "hot r b sides"),
        "dance/electronic": ("hot dance electronic songs", "dance electronic songs"),
        "adult alternative": ("adult alternative airplay", "adult alternative songs", "triple a songs"),
        "latin": ("hot latin songs", "hot latin tracks", "hot latin 50"),
    }
    clean = re.sub(r"[^a-z0-9]+", " ", title.casefold()).strip()
    clean = re.sub(r"^billboard | chart$", "", clean).strip()
    expected = next((c.genre.casefold() for c in CHARTS if slug in c.slugs), None)
    if not clean or not expected:
        return True
    known = {kind for kind, values in names.items() if clean in values}
    return not known or expected in known
