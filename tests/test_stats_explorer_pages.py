import unittest

from streamlit.testing.v1 import AppTest


PAGES = [
    "app/pages/5_Player_Explorer.py",
    "app/pages/6_Team_Analytics.py",
    "app/pages/7_Map_Intelligence.py",
    "app/pages/8_Event_Explorer.py",
    "app/pages/9_Player_Profile.py",
    "app/pages/10_Team_Profile.py",
]


class StatsExplorerPageSmokeTests(unittest.TestCase):
    def test_explorer_pages_render_without_exception(self):
        for page in PAGES:
            with self.subTest(page=page):
                at = AppTest.from_file(page)
                at.run(timeout=180)
                self.assertEqual(len(at.exception), 0)
                self.assertEqual(len(at.error), 0)


if __name__ == "__main__":
    unittest.main()
