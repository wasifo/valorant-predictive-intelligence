import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.predict import _is_usable_upcoming_match, predict_upcoming
from src.scraper import VLRScraper


SAMPLE_MATCHES_HTML = """
<html>
  <body>
    <div>
      <div class="col mod-1">
        <div class="wf-label mod-large">Mon, March 30, 2026</div>
        <div class="wf-card">
          <a class="wf-module-item match-item mod-color mod-bg-after-green" href="/642899/revenant-xspark-vs-xcrew">
            <div class="match-item-time">4:30 AM</div>
            <div class="match-item-vs">
              <div class="match-item-vs-team">
                <div class="match-item-vs-team-name"><div class="text-of">Revenant XSpark</div></div>
                <div class="match-item-vs-team-score mod-upcoming js-spoiler">–</div>
              </div>
              <div class="match-item-vs-team">
                <div class="match-item-vs-team-name"><div class="text-of">xCrew</div></div>
                <div class="match-item-vs-team-score mod-upcoming js-spoiler">–</div>
              </div>
            </div>
            <div class="match-item-eta">
              <div class="ml">
                <div class="ml-status">Upcoming</div>
                <div class="ml-eta">6h 20m</div>
              </div>
            </div>
            <div class="match-item-event text-of">
              <div class="match-item-event-series text-of">Group Stage–Week 2</div>
              Challengers 2026: South Asia Split 1
            </div>
          </a>
          <a class="wf-module-item match-item mod-color mod-bg-after-orange" href="/628329/tbd-round">
            <div class="match-item-time">3:00 PM</div>
            <div class="match-item-vs">
              <div class="match-item-vs-team">
                <div class="match-item-vs-team-name"><div class="text-of">TBD</div></div>
                <div class="match-item-vs-team-score mod-upcoming">–</div>
              </div>
              <div class="match-item-vs-team">
                <div class="match-item-vs-team-name"><div class="text-of">TBD</div></div>
                <div class="match-item-vs-team-score mod-upcoming">–</div>
              </div>
            </div>
            <div class="match-item-eta">
              <div class="ml">
                <div class="ml-status">Upcoming</div>
              </div>
            </div>
            <div class="match-item-event text-of">
              <div class="match-item-event-series text-of">Swiss Phase–Round 3</div>
              Game Changers 2026: Brazil Stage 1
            </div>
          </a>
          <a class="wf-module-item match-item mod-color" href="/600000/completed-match">
            <div class="match-item-time">1:00 PM</div>
            <div class="match-item-vs">
              <div class="match-item-vs-team">
                <div class="match-item-vs-team-name"><div class="text-of">Team One</div></div>
                <div class="match-item-vs-team-score js-spoiler">2</div>
              </div>
              <div class="match-item-vs-team">
                <div class="match-item-vs-team-name"><div class="text-of">Team Two</div></div>
                <div class="match-item-vs-team-score js-spoiler">0</div>
              </div>
            </div>
            <div class="match-item-eta">
              <div class="ml">
                <div class="ml-status">Completed</div>
              </div>
            </div>
            <div class="match-item-event text-of">
              <div class="match-item-event-series text-of">Playoffs</div>
              VCT 2026: EMEA Stage 1
            </div>
          </a>
        </div>
      </div>
    </div>
  </body>
</html>
"""


class UpcomingParserTests(unittest.TestCase):
    def test_get_upcoming_match_stubs_parses_live_card_shape(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            scraper = VLRScraper(use_cache=False)
            with patch.object(VLRScraper, "UPCOMING_REPORT_PATH", Path(tmpdir) / "upcoming_scrape_report.json"):
                with patch.object(VLRScraper, "_fetch", return_value=SAMPLE_MATCHES_HTML):
                    stubs = scraper.get_upcoming_match_stubs()

        self.assertEqual(len(stubs), 2)

        first = stubs[0]
        self.assertEqual(first["match_id"], "642899")
        self.assertEqual(first["match_url"], "https://www.vlr.gg/642899/revenant-xspark-vs-xcrew")
        self.assertEqual(first["team_a"], "Revenant XSpark")
        self.assertEqual(first["team_b"], "xCrew")
        self.assertEqual(first["match_date"], "2026-03-30")
        self.assertEqual(first["match_time"], "4:30 AM")
        self.assertEqual(first["match_datetime"], "2026-03-30 04:30:00")
        self.assertEqual(first["event"], "Challengers 2026: South Asia Split 1")
        self.assertEqual(first["event_series"], "Group Stage–Week 2")
        self.assertEqual(first["stage"], "Group Stage–Week 2")

        self.assertFalse(_is_usable_upcoming_match(stubs[1]))

    @patch("src.predict.predict_match")
    def test_predict_upcoming_preserves_schedule_metadata(self, mock_predict_match):
        mock_predict_match.return_value = {
            "team_a": "Revenant XSpark",
            "team_b": "xCrew",
            "model_used": "logistic",
            "elo_a": 1500.0,
            "elo_b": 1500.0,
            "elo_diff": 0.0,
            "team_a_win_prob": 0.6,
            "team_b_win_prob": 0.4,
            "key_features": {},
        }

        df = predict_upcoming([
            {
                "team_a": "Revenant XSpark",
                "team_b": "xCrew",
                "match_id": "642899",
                "match_url": "https://www.vlr.gg/642899/revenant-xspark-vs-xcrew",
                "match_date": "2026-03-30",
                "match_time": "4:30 AM",
                "match_datetime": "2026-03-30 04:30:00",
                "event": "Challengers 2026: South Asia Split 1",
                "event_series": "Group Stage–Week 2",
                "stage": "Group Stage–Week 2",
                "status": "upcoming",
            }
        ], verbose=False)

        self.assertEqual(len(df), 1)
        self.assertEqual(df.loc[0, "match_id"], "642899")
        self.assertEqual(df.loc[0, "match_time"], "4:30 AM")
        self.assertEqual(df.loc[0, "event"], "Challengers 2026: South Asia Split 1")
        self.assertEqual(df.loc[0, "stage"], "Group Stage–Week 2")


if __name__ == "__main__":
    unittest.main()
