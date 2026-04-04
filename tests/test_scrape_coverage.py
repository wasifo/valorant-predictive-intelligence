import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.scrape_audit import build_upcoming_scrape_report, infer_event_metadata
from src.scraper import VLRScraper


SCHEDULE_PAGE_1 = """
<html>
  <head>
    <link rel="next" href="/matches/?page=2">
  </head>
  <body>
    <div class="col mod-1">
      <div class="wf-label mod-large">Sat, April 4, 2026 <span class="wf-tag">Today</span></div>
      <div class="wf-card">
        <a class="wf-module-item match-item" href="/1001/team-secret-vs-drx">
          <div class="match-item-time">3:00 AM</div>
          <div class="match-item-vs">
            <div class="match-item-vs-team">
              <div class="match-item-vs-team-name"><div class="text-of">Team Secret</div></div>
              <div class="match-item-vs-team-score mod-upcoming">–</div>
            </div>
            <div class="match-item-vs-team">
              <div class="match-item-vs-team-name"><div class="text-of">DRX</div></div>
              <div class="match-item-vs-team-score mod-upcoming">–</div>
            </div>
          </div>
          <div class="match-item-eta"><div class="ml"><div class="ml-status">Upcoming</div><div class="ml-eta">2h 00m</div></div></div>
          <div class="match-item-event text-of">
            <div class="match-item-event-series text-of">Group Stage–Week 1</div>
            VCT 2026: Pacific Stage 1
          </div>
        </a>
      </div>
      <div class="action-container-pages">
        <span class="btn mod-page mod-active">1</span>
        <a href="/matches/?page=2" class="btn mod-page">2</a>
      </div>
    </div>
  </body>
</html>
"""


SCHEDULE_PAGE_2 = """
<html>
  <body>
    <div class="col mod-1">
      <div class="wf-label mod-large">Thu, April 16, 2026</div>
      <div class="wf-card">
        <a class="wf-module-item match-item" href="/2001/eternal-fire-vs-vitality">
          <div class="match-item-time">10:00 AM</div>
          <div class="match-item-vs">
            <div class="match-item-vs-team">
              <div class="match-item-vs-team-name"><div class="text-of">Eternal Fire</div></div>
              <div class="match-item-vs-team-score mod-upcoming">–</div>
            </div>
            <div class="match-item-vs-team">
              <div class="match-item-vs-team-name"><div class="text-of">Team Vitality</div></div>
              <div class="match-item-vs-team-score mod-upcoming">–</div>
            </div>
          </div>
          <div class="match-item-eta"><div class="ml"><div class="ml-status">Upcoming</div><div class="ml-eta">1w 4d</div></div></div>
          <div class="match-item-event text-of">
            <div class="match-item-event-series text-of">Group Stage–Week 3</div>
            VCT 2026: EMEA Stage 1
          </div>
        </a>
        <a class="wf-module-item match-item" href="/2002/cloud9-vs-leviatan">
          <div class="match-item-time">4:00 PM</div>
          <div class="match-item-vs">
            <div class="match-item-vs-team">
              <div class="match-item-vs-team-name"><div class="text-of">Cloud9</div></div>
              <div class="match-item-vs-team-score mod-upcoming">–</div>
            </div>
            <div class="match-item-vs-team">
              <div class="match-item-vs-team-name"><div class="text-of">LEVIATÁN</div></div>
              <div class="match-item-vs-team-score mod-upcoming">–</div>
            </div>
          </div>
          <div class="match-item-eta"><div class="ml"><div class="ml-status">Upcoming</div><div class="ml-eta">1w 5d</div></div></div>
          <div class="match-item-event text-of">
            <div class="match-item-event-series text-of">Group Stage–Week 1</div>
            VCT 2026: Americas Stage 1
          </div>
        </a>
      </div>
    </div>
  </body>
</html>
"""


EVENTS_PAGE = """
<html>
  <body>
    <div class="events-container">
      <div class="events-container-col">
        <div class="wf-label mod-large mod-upcoming">upcoming events</div>
        <a class="wf-card mod-flex event-item" href="/event/2863/vct-2026-emea-stage-1">
          <div class="event-item-title">VCT 2026: EMEA Stage 1</div>
          <div class="event-item-desc-item"><span class="event-item-desc-item-status mod-ongoing">ongoing</span></div>
          <div class="event-item-desc-item mod-dates">Apr 1—May 17</div>
          <div class="event-item-desc-item mod-location"><i class="flag mod-de"></i></div>
        </a>
        <a class="wf-card mod-flex event-item" href="/event/2775/vct-2026-pacific-stage-1">
          <div class="event-item-title">VCT 2026: Pacific Stage 1</div>
          <div class="event-item-desc-item"><span class="event-item-desc-item-status mod-ongoing">ongoing</span></div>
          <div class="event-item-desc-item mod-dates">Apr 2—May 17</div>
          <div class="event-item-desc-item mod-location"><i class="flag mod-vn"></i></div>
        </a>
        <a class="wf-card mod-flex event-item" href="/event/2999/vct-2026-americas-stage-1">
          <div class="event-item-title">VCT 2026: Americas Stage 1</div>
          <div class="event-item-desc-item"><span class="event-item-desc-item-status mod-upcoming">upcoming</span></div>
          <div class="event-item-desc-item mod-dates">Apr 10—May 25</div>
          <div class="event-item-desc-item mod-location"><i class="flag mod-us"></i></div>
        </a>
      </div>
    </div>
  </body>
</html>
"""


class ScrapeCoverageTests(unittest.TestCase):
    def test_auto_pagination_pulls_later_major_vct_pages(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            report_path = Path(tmpdir) / "upcoming_scrape_report.json"

            def fake_fetch(self, url, bust_cache=False):
                self._record_fetch(url, Path(tmpdir) / "mock.html", source="network", bust_cache=bust_cache)
                mapping = {
                    "https://www.vlr.gg/matches": SCHEDULE_PAGE_1,
                    "https://www.vlr.gg/matches/?page=2": SCHEDULE_PAGE_2,
                    "https://www.vlr.gg/events": EVENTS_PAGE,
                }
                if url not in mapping:
                    raise AssertionError(url)
                return mapping[url]

            scraper = VLRScraper(use_cache=False)
            with patch.object(VLRScraper, "UPCOMING_REPORT_PATH", report_path):
                with patch.object(VLRScraper, "_fetch", autospec=True, side_effect=fake_fetch):
                    stubs = scraper.get_upcoming_match_stubs(pages=None, bust_cache=True, max_pages=5)

            events = {stub["event"] for stub in stubs}
            self.assertIn("VCT 2026: Pacific Stage 1", events)
            self.assertIn("VCT 2026: EMEA Stage 1", events)
            self.assertIn("VCT 2026: Americas Stage 1", events)

            pacific = next(stub for stub in stubs if stub["event"] == "VCT 2026: Pacific Stage 1")
            self.assertEqual(pacific["match_date"], "2026-04-04")
            self.assertEqual(pacific["match_datetime"], "2026-04-04 03:00:00")

            report = scraper.get_last_upcoming_report()
            self.assertEqual(len(report["schedule_pages"]), 2)
            self.assertFalse(report["missing_major_regions"])
            self.assertFalse(report["missing_major_vct_events"])
            self.assertTrue(report_path.exists())

    def test_audit_warns_when_major_schedule_region_is_missing(self):
        stubs = [
            {"match_id": "1001", "event": "VCT 2026: Pacific Stage 1", "match_time": "3:00 AM", "match_datetime": "2026-04-04 03:00:00", "match_date": "2026-04-04"},
        ]
        event_catalog = [
            {
                "name": "VCT 2026: Pacific Stage 1",
                "event_tier": "VCT",
                "event_region": "Pacific",
                "event_status": "ongoing",
                "event_start_date": "2026-04-02",
            },
            {
                "name": "VCT 2026: EMEA Stage 1",
                "event_tier": "VCT",
                "event_region": "EMEA",
                "event_status": "ongoing",
                "event_start_date": "2026-04-01",
            },
        ]

        report = build_upcoming_scrape_report(
            stubs,
            schedule_pages=[{"page": 1, "url": "https://www.vlr.gg/matches"}],
            fetch_log=[],
            event_catalog=event_catalog,
            previous_report={},
        )

        self.assertIn("EMEA", report["missing_major_regions"])
        self.assertIn("VCT 2026: EMEA Stage 1", report["missing_major_vct_events"])
        self.assertTrue(any("Missing expected major VCT regions" in warning for warning in report["warnings"]))

    def test_infer_event_metadata_classifies_major_vct_regions(self):
        self.assertEqual(
            infer_event_metadata("VCT 2026: EMEA Stage 1"),
            {"event_tier": "VCT", "event_region": "EMEA"},
        )


if __name__ == "__main__":
    unittest.main()
