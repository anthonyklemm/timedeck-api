"""Offline regression tests for the chart retrieval path used by /v1/simulate."""
import unittest
from datetime import datetime
from unittest.mock import Mock, patch

import billboard
import requests

from playlist_creator import (
    fetch_chart_entries_strict,
    nearest_billboard_chart_date,
    resolve_candidate_slugs,
    simulate_rotations,
)


WEEK = "2002-07-06"


def chart_html(count=40, date=WEEK, malformed_stat=True, missing_artist=False):
    """Synthetic weekly HTML matching the selectors in billboard.py 7.1.0."""
    date_element = f'<div id="chart-date-picker" data-date="{date}"></div>' if date else ""
    rows = []
    for rank in range(1, count + 1):
        last = "Last Week: 2" if malformed_stat and rank == 2 else "2"
        artist = f'<span class="c-label">Artist {rank}</span>' if not (missing_artist and rank == 2) else ""
        rows.append(f'''<ul class="o-chart-results-list-row">
            <li><span class="c-label">{rank}</span></li>
            <li></li><li></li>
            <li><ul>
                <li><h3 id="title-of-a-story">Track {rank}</h3>{artist}</li>
                <li></li><li></li><li>{last}</li><li>1</li><li>12</li>
            </ul></li>
        </ul>''')
    return '<html><head><meta property="og:title" content="Alternative Airplay Chart"></head><body>' + date_element + '<div class="o-chart-results-list-header__item"><span>Award</span></div>' + ''.join(rows) + '</body></html>'


def response(html, status=200):
    result = requests.Response()
    result.status_code = status
    result._content = html.encode("utf-8")
    result.encoding = "utf-8"
    result.url = f"https://www.billboard.com/charts/alternative-airplay/{WEEK}/"
    return result


class BillboardCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.session = Mock()
        patcher = patch("billboard._get_session_with_retries", return_value=self.session)
        patcher.start()
        self.addCleanup(patcher.stop)

    def fetch(self, html, status=200, limit=40):
        self.session.get.return_value = response(html, status)
        return fetch_chart_entries_strict(["alternative-airplay"], WEEK, limit=limit)

    def test_original_library_reproduces_render_error_then_patch_recovers(self):
        self.session.get.return_value = response(chart_html())
        with self.assertRaisesRegex(billboard.BillboardParseException, "Failed to parse metadata value: last"):
            billboard.ChartData("alternative-airplay", date=WEEK)
        entries = self.fetch(chart_html())
        self.assertEqual(len(entries), 40)
        self.assertEqual([(e.rank, e.title, e.artist) for e in entries[:2]], [
            (1, "Track 1", "Artist 1"), (2, "Track 2", "Artist 2")])
        self.assertEqual(len({e.rank for e in entries}), 40)
        # The fallback reparses the same response, not another HTTP request.
        self.assertEqual(self.session.get.call_count, 2)

    def test_valid_metadata_still_uses_normal_parser_and_limit(self):
        entries = self.fetch(chart_html(malformed_stat=False), limit=12)
        self.assertEqual([e.rank for e in entries], list(range(1, 13)))

    def test_incomplete_preview_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "Incomplete chart response"):
            self.fetch(chart_html(count=2))

    def test_empty_chart_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "Incomplete chart response"):
            self.fetch(chart_html(count=0))

    def test_missing_actual_issue_date_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "missing its actual issue date"):
            self.fetch(chart_html(date=None))

    def test_redirect_to_current_chart_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "No historical chart matched"):
            self.fetch(chart_html(date="2026-12-19"))

    def test_missing_required_artist_rejected_in_compatibility_parser(self):
        with self.assertRaisesRegex(RuntimeError, "missing rank, title or artist"):
            self.fetch(chart_html(missing_artist=True))

    def test_access_denied_is_not_a_parse_retry(self):
        with self.assertRaisesRegex(RuntimeError, "403"):
            self.fetch(chart_html(), status=403)
        self.session.get.assert_called_once()

    def test_alternative_uses_canonical_slug_and_simulates_one_hour(self):
        requested = datetime(2002, 7, 1)
        self.assertEqual(nearest_billboard_chart_date(requested), WEEK)
        self.assertEqual(resolve_candidate_slugs(None, "Alternative"), ["alternative-airplay"])
        entries = self.fetch(chart_html())
        spins = simulate_rotations(entries, requested.replace(hour=6), 1, 3.5, 90, 97)
        self.assertEqual(len(spins), 17)
        self.assertEqual(spins[0].timestamp, requested.replace(hour=6))
        self.assertTrue(all(s.artist and s.title and s.source_rank > 0 for s in spins))


if __name__ == "__main__":
    unittest.main()
