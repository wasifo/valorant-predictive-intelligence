import unittest

import pandas as pd

from src.stats_profiles import build_team_reliance_summary, stage_bucket


class StatsProfilesTests(unittest.TestCase):
    def test_stage_bucket_classifies_common_labels(self):
        self.assertEqual(stage_bucket("Grand Final"), "Playoffs")
        self.assertEqual(stage_bucket("Group Stage: Group A"), "Group / Regular")
        self.assertEqual(stage_bucket("Regular Season:"), "Group / Regular")
        self.assertEqual(stage_bucket("Unknown Stage"), "Unknown Stage")

    def test_team_reliance_summary_returns_top_player_shares(self):
        player_df = pd.DataFrame(
            [
                {
                    "team_id": "t1",
                    "team_name": "Alpha",
                    "player_id": "p1",
                    "player_name": "Ace",
                    "event_region": "Americas",
                    "date": pd.Timestamp("2026-01-01"),
                    "map_id": 1,
                    "match_id": "m1",
                    "kills": 20,
                    "first_kills": 5,
                    "rating": 1.2,
                    "acs": 250,
                },
                {
                    "team_id": "t1",
                    "team_name": "Alpha",
                    "player_id": "p2",
                    "player_name": "Flex",
                    "event_region": "Americas",
                    "date": pd.Timestamp("2026-01-01"),
                    "map_id": 2,
                    "match_id": "m1",
                    "kills": 10,
                    "first_kills": 1,
                    "rating": 0.9,
                    "acs": 180,
                },
                {
                    "team_id": "t2",
                    "team_name": "Beta",
                    "player_id": "p3",
                    "player_name": "Core",
                    "event_region": "EMEA",
                    "date": pd.Timestamp("2026-01-01"),
                    "map_id": 3,
                    "match_id": "m2",
                    "kills": 14,
                    "first_kills": 2,
                    "rating": 1.0,
                    "acs": 210,
                },
            ]
        )

        summary = build_team_reliance_summary(player_df, min_maps=1)

        self.assertEqual(len(summary), 2)
        alpha = summary[summary["team"] == "Alpha"].iloc[0]
        self.assertAlmostEqual(float(alpha["top_player_kill_share"]), 20 / 30, places=4)
        self.assertEqual(alpha["primary_player"], "Ace")


if __name__ == "__main__":
    unittest.main()
