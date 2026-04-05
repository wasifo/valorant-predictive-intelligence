import unittest
from datetime import date

from streamlit.testing.v1 import AppTest


class StatsCenterPageSmokeTests(unittest.TestCase):
    def test_stats_center_renders_default_view(self):
        at = AppTest.from_file("app/pages/4_Stats_Center.py")
        at.run(timeout=180)

        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.error), 0)
        self.assertGreaterEqual(len(at.tabs), 5)
        self.assertGreaterEqual(len(at.dataframe), 1)

    def test_stats_center_renders_filtered_and_metric_switched_view(self):
        at = AppTest.from_file("app/pages/4_Stats_Center.py")
        at.run(timeout=180)
        at.date_input[0].set_value((date(2021, 7, 25), date(2026, 3, 29)))
        at.multiselect[1].set_value(["Americas"])
        at.selectbox[0].set_value("kills")
        at.selectbox[1].set_value("map_win_pct")
        at.selectbox[2].set_value("win_rate")
        at.run(timeout=180)

        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.error), 0)
        self.assertGreaterEqual(len(at.tabs), 5)
        self.assertGreaterEqual(len(at.dataframe), 1)

    def test_stats_center_renders_sparse_empty_filter_state_without_exception(self):
        at = AppTest.from_file("app/pages/4_Stats_Center.py")
        at.run(timeout=180)
        at.date_input[0].set_value((date(2026, 3, 30), date(2026, 4, 4)))
        at.run(timeout=180)

        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.error), 0)


if __name__ == "__main__":
    unittest.main()
