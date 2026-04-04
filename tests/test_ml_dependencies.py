import unittest
from pathlib import Path
from unittest.mock import patch

from src import ml_dependencies


class MLDependencyTests(unittest.TestCase):
    def test_xgboost_version_tuple_ignores_suffixes(self):
        self.assertEqual(ml_dependencies.xgboost_version_tuple("2.0.1"), (2, 0, 1))
        self.assertEqual(ml_dependencies.xgboost_version_tuple("3.1.0rc1"), (3, 1, 0, 1))

    def test_prepend_library_path_adds_libomp_once(self):
        lib_dir = Path("/opt/homebrew/opt/libomp/lib")
        updated = ml_dependencies.prepend_library_path(lib_dir, "/usr/lib")
        self.assertEqual(updated, f"{lib_dir}:/usr/lib")
        self.assertEqual(
            ml_dependencies.prepend_library_path(lib_dir, updated),
            updated,
        )

    def test_import_failure_message_mentions_libomp_on_macos(self):
        with patch("src.ml_dependencies.platform.system", return_value="Darwin"):
            message = ml_dependencies.build_import_failure_message(
                RuntimeError("Library not loaded: @rpath/libomp.dylib"),
                [],
            )

        self.assertIn("brew install libomp", message)
        self.assertIn("DYLD_LIBRARY_PATH", message)
