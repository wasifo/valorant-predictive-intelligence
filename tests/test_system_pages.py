import unittest

from streamlit.testing.v1 import AppTest


PAGES = [
    "app/pages/11_Pipeline_Status.py",
    "app/pages/12_Scheduler.py",
    "app/pages/13_Update_Data.py",
]


class SystemPageSmokeTests(unittest.TestCase):
    def test_system_pages_render_without_exception(self):
        for page in PAGES:
            with self.subTest(page=page):
                at = AppTest.from_file(page)
                at.run(timeout=180)
                self.assertEqual(len(at.exception), 0)
                self.assertEqual(len(at.error), 0)


if __name__ == "__main__":
    unittest.main()
