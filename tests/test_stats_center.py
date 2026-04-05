import unittest

import numpy as np
import pandas as pd

from src.stats_center import _aggregate_agent_rows, build_agent_leaderboard


class StatsCenterAggregationTests(unittest.TestCase):
    def test_agent_leaderboard_ranks_normal_numeric_slice(self):
        player_df = pd.DataFrame(
            [
                {
                    "match_id": "m1",
                    "map_id": "map1",
                    "date": pd.Timestamp("2026-01-01"),
                    "player_id": "p1",
                    "player_name": "Player A",
                    "team_id": "t1",
                    "team_name": "Team One",
                    "event_region": "Americas",
                    "agent": "Jett",
                    "map_win": 1,
                    "acs": 260.0,
                    "adr": 165.0,
                    "kast": 78.0,
                    "kills": 22,
                    "deaths": 12,
                    "headshot_pct": 31.0,
                    "rounds_played": 24,
                    "first_kills": 5,
                    "first_deaths": 2,
                },
                {
                    "match_id": "m2",
                    "map_id": "map2",
                    "date": pd.Timestamp("2026-01-02"),
                    "player_id": "p2",
                    "player_name": "Player B",
                    "team_id": "t2",
                    "team_name": "Team Two",
                    "event_region": "EMEA",
                    "agent": "Sova",
                    "map_win": 0,
                    "acs": 210.0,
                    "adr": 135.0,
                    "kast": 70.0,
                    "kills": 14,
                    "deaths": 16,
                    "headshot_pct": 22.0,
                    "rounds_played": 24,
                    "first_kills": 1,
                    "first_deaths": 3,
                },
            ]
        )

        leaderboard = build_agent_leaderboard(player_df, "win_rate", min_picks=1)

        self.assertEqual(len(leaderboard), 2)
        self.assertEqual(leaderboard.iloc[0]["agent"], "Jett")
        self.assertAlmostEqual(float(leaderboard.iloc[0]["win_rate"]), 1.0)
        self.assertEqual(str(leaderboard["win_rate"].dtype), "float64")

    def test_agent_leaderboard_handles_missing_headshot_values_and_sparse_best_player_data(self):
        player_df = pd.DataFrame(
            [
                {
                    "match_id": "m1",
                    "map_id": "map1",
                    "date": pd.Timestamp("2026-01-01"),
                    "player_id": "p1",
                    "player_name": "TenZ",
                    "team_id": "t1",
                    "team_name": "Sentinels",
                    "event_region": "Americas",
                    "agent": "Jett",
                    "map_win": 1,
                    "acs": 250.0,
                    "adr": 160.0,
                    "kast": 75.0,
                    "kills": 20,
                    "deaths": 14,
                    "headshot_pct": pd.NA,
                    "rounds_played": 24,
                    "first_kills": 4,
                    "first_deaths": 2,
                }
            ]
        )

        leaderboard = build_agent_leaderboard(player_df, "win_rate", min_picks=1)

        self.assertEqual(len(leaderboard), 1)
        self.assertIn("best_player", leaderboard.columns)
        self.assertIn("best_player_team", leaderboard.columns)
        self.assertEqual(leaderboard.iloc[0]["best_player"], "—")
        self.assertEqual(leaderboard.iloc[0]["best_player_team"], "—")
        self.assertEqual(float(leaderboard.iloc[0]["headshot_pct"]), 0.0)

    def test_agent_aggregation_coerces_sparse_nullable_groups_to_numeric_nan(self):
        player_df = pd.DataFrame(
            [
                {
                    "match_id": "m1",
                    "map_id": "map1",
                    "date": pd.Timestamp("2026-01-01"),
                    "player_id": "p1",
                    "player_name": "Player A",
                    "team_id": "t1",
                    "team_name": "Team One",
                    "event_region": "Americas",
                    "agent": "Jett",
                    "map_win": 1,
                    "acs": 250.0,
                    "adr": 150.0,
                    "kast": 75.0,
                    "kills": 20,
                    "deaths": 10,
                    "headshot_pct": pd.NA,
                    "rounds_played": 24,
                    "first_kills": 4,
                    "first_deaths": 2,
                },
                {
                    "match_id": "m2",
                    "map_id": pd.NA,
                    "date": pd.Timestamp("2026-01-01"),
                    "player_id": "p2",
                    "player_name": "Player B",
                    "team_id": "t2",
                    "team_name": "Team Two",
                    "event_region": "Americas",
                    "agent": "Sova",
                    "map_win": pd.NA,
                    "acs": pd.NA,
                    "adr": pd.NA,
                    "kast": pd.NA,
                    "kills": 0,
                    "deaths": 0,
                    "headshot_pct": pd.NA,
                    "rounds_played": 0,
                    "first_kills": 0,
                    "first_deaths": 0,
                },
            ]
        )

        aggregated = _aggregate_agent_rows(player_df)
        sova_row = aggregated.loc[aggregated["agent"] == "Sova"].iloc[0]

        self.assertEqual(str(aggregated["win_rate"].dtype), "float64")
        self.assertEqual(str(aggregated["kd"].dtype), "float64")
        self.assertEqual(str(aggregated["headshot_pct"].dtype), "float64")
        self.assertTrue(np.isnan(sova_row["win_rate"]))
        self.assertTrue(np.isnan(sova_row["kd"]))
        self.assertTrue(np.isnan(sova_row["headshot_pct"]))

    def test_agent_leaderboard_handles_empty_subset(self):
        player_df = pd.DataFrame(
            columns=[
                "match_id", "map_id", "date", "player_id", "player_name", "team_id", "team_name",
                "event_region", "agent", "map_win", "acs", "adr", "kast", "kills", "deaths",
                "headshot_pct", "rounds_played", "first_kills", "first_deaths",
            ]
        )

        leaderboard = build_agent_leaderboard(player_df, "win_rate", min_picks=1)

        self.assertTrue(leaderboard.empty)


if __name__ == "__main__":
    unittest.main()
