import unittest
from datetime import datetime, timezone, timedelta
import pandas as pd

from src.stats_profiles import _freshness_metadata, build_player_profile


class ProfileFreshnessTests(unittest.TestCase):
    def test_freshness_metadata_empty_df(self):
        df = pd.DataFrame()
        meta = _freshness_metadata(df)
        self.assertIsNone(meta.get("latest_match_date"))
        self.assertIsNone(meta.get("oldest_match_date"))
        self.assertEqual(meta.get("data_span_days"), 0)
        self.assertIsNone(meta.get("staleness_days"))
        self.assertEqual(meta.get("total_maps"), 0)
        self.assertEqual(meta.get("total_matches"), 0)

    def test_freshness_metadata_no_dates(self):
        df = pd.DataFrame({"player_id": ["aspas"], "map_id": ["m1"]})
        meta = _freshness_metadata(df)
        self.assertIsNone(meta.get("latest_match_date"))
        self.assertEqual(meta.get("total_maps"), 1)
        # Should gracefully handle no date column

    def test_freshness_metadata_with_valid_dates(self):
        now = pd.Timestamp.now()
        yesterday = now - pd.Timedelta(days=1)
        two_weeks_ago = now - pd.Timedelta(days=14)

        df = pd.DataFrame({
            "match_id": ["match1", "match2", "match2"],
            "date": [two_weeks_ago, yesterday, yesterday],
            "player_id": ["abc"] * 3
        })

        meta = _freshness_metadata(df)
        self.assertEqual(meta.get("total_maps"), 3)
        self.assertEqual(meta.get("total_matches"), 2)
        
        # Latest should be yesterday, oldest two_weeks_ago
        self.assertEqual(meta.get("latest_match_date"), yesterday)
        self.assertEqual(meta.get("oldest_match_date"), two_weeks_ago)
        
        # Span is ~13 days
        self.assertEqual(meta.get("data_span_days"), 13)
        
        # Staleness is 1 day (yesterday vs now)
        self.assertIn(meta.get("staleness_days"), [0, 1])

    def test_player_profile_includes_freshness(self):
        facts = {
            "player_facts": pd.DataFrame({
                "player_id": ["aspas", "aspas"],
                "player_name": ["aspas", "aspas"],
                "team_name": ["LEV", "LEV"],
                "date": [pd.Timestamp("2024-08-01"), pd.Timestamp("2024-08-24")],
                "match_id": ["m1", "m2"],
                "map_id": ["map1", "map2"],
                "map_number": [1, 1],
                "team_id": ["leviatan", "leviatan"],
                "map_winner_id": ["leviatan", "leviatan"],
                "team_a_rounds": [13, 10],
                "team_b_rounds": [11, 13],
                "headshot_pct": [30.0, 31.0],
                "kills": [20, 22],
                "deaths": [15, 12],
                "assists": [5, 4],
                "first_kills": [4, 5],
                "first_deaths": [2, 1],
                "rating": [1.1, 1.2],
                "acs": [220, 250],
                "adr": [140, 150],
                "kast": [70.0, 75.0],
                "plus_minus": [5, 10],
                "event_region": ["Americas", "Americas"],
                "player_country": ["BR", "BR"],
                "event_name": ["Event 1", "Event 2"],
                "stage_name": ["Stage 1", "Stage 2"],
                "rounds_played": [24, 23],
                "map_name": ["Ascent", "Bind"],
            })
        }
        profile = build_player_profile(facts, "aspas")
        self.assertIn("freshness", profile)
        fresh = profile["freshness"]
        
        self.assertEqual(fresh["total_maps"], 2)
        self.assertEqual(fresh["data_span_days"], 23)  # Aug 24 - Aug 1
        
        # It's an old date, staleness should be large (greater than 90)
        self.assertGreater(fresh["staleness_days"], 90)


if __name__ == "__main__":
    unittest.main()
