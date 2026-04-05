import unittest
from unittest.mock import patch

from bs4 import BeautifulSoup

from src.match_metadata import _event_region_from_event_soup, normalize_match_metadata, region_from_flag_code
from src.scraper import VLRScraper


MATCH_DETAIL_HTML = """
<html>
  <body>
    <div class="match-header">
      <div class="match-header-super">
        <div>
          <a href="/event/2999/vct-2026-americas-stage-1/group-stage" class="match-header-event">
            <div>
              <div style="font-weight: 700;">VCT 2026: Americas Stage 1</div>
              <div class="match-header-event-series">Group Stage: Week 5</div>
            </div>
          </a>
        </div>
      </div>
      <div class="match-header-vs">
        <a class="match-header-link"><span class="match-header-link-name"><span class="wf-title-med">Sentinels</span></span></a>
        <div class="match-header-vs-score"><span class="js-spoiler">2:1</span></div>
        <a class="match-header-link"><span class="match-header-link-name"><span class="wf-title-med">NRG</span></span></a>
      </div>
      <div class="match-header-date">
        <div class="moment-tz-convert" data-utc-ts="2026-05-10 20:00:00"></div>
      </div>
    </div>
  </body>
</html>
"""

EVENT_PAGE_HTML = """
<html>
  <body>
    <div class="event-header">
      <div class="event-desc">
        <h1 class="wf-title">YFP Lockdown Arena #5</h1>
        <div class="event-desc-items">
          <div class="event-desc-item mod-last">
            <div class="event-desc-item-label">Region</div>
            <div class="event-desc-item-value">
              <i class="flag mod-us"></i>
            </div>
          </div>
        </div>
      </div>
    </div>
  </body>
</html>
"""


class MatchMetadataTests(unittest.TestCase):
    def test_normalize_match_metadata_recovers_real_event_fields(self):
        meta = normalize_match_metadata(
            event="Group Stage: \n Week 5",
            stage="VCT 2026: Americas Stage 1Group Stage: \n Week 5",
            vlr_url="https://www.vlr.gg/645503/sentinels-vs-nrg-vct-2026-americas-stage-1-w5",
        )

        self.assertEqual(meta["event_name"], "VCT 2026: Americas Stage 1")
        self.assertEqual(meta["stage_name"], "Group Stage: Week 5")
        self.assertEqual(meta["event_tier"], "VCT")
        self.assertEqual(meta["event_region"], "Americas")

    def test_match_detail_parser_extracts_event_stage_and_event_id(self):
        def fake_fetch(self, url, bust_cache=False):
            return MATCH_DETAIL_HTML

        scraper = VLRScraper(use_cache=False)
        with patch.object(VLRScraper, "_fetch", autospec=True, side_effect=fake_fetch):
            detail = scraper.get_match_detail(
                "645503",
                url="https://www.vlr.gg/645503/sentinels-vs-nrg-vct-2026-americas-stage-1-w5",
            )

        self.assertIsNotNone(detail)
        self.assertEqual(detail["event"], "VCT 2026: Americas Stage 1")
        self.assertEqual(detail["stage"], "Group Stage: Week 5")
        self.assertEqual(detail["event_id"], "2999")

    def test_event_region_parser_recovers_flag_backed_region(self):
        soup = BeautifulSoup(EVENT_PAGE_HTML, "lxml")

        self.assertEqual(region_from_flag_code("us"), "United States")
        self.assertEqual(_event_region_from_event_soup(soup), "United States")


if __name__ == "__main__":
    unittest.main()
