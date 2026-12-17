import tempfile
import unittest
from pathlib import Path

from Fourier_result_paths import result_directory


class TestFourierResultPaths(unittest.TestCase):
    def test_uses_new_result_directory_when_available(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            new_directory = (root / 'Smoothness_Checks' / 'results' /
                             'Baseline_Comparisons' / 'Shared' / 'Multidimensional' / 'example')
            legacy_directory = root / 'example'
            legacy_directory.mkdir()
            new_directory.mkdir(parents=True)

            self.assertEqual(result_directory(root, 'example'), new_directory)
            self.assertEqual(
                result_directory(root / 'Smoothness_Checks', 'example'),
                new_directory,
            )

    def test_preserves_legacy_result_directory_until_new_exists(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            legacy_directory = root / 'example'
            legacy_directory.mkdir()
            (root / 'Smoothness_Checks').mkdir()

            self.assertEqual(result_directory(root, 'example'), legacy_directory)

    def test_reads_previous_flat_results_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old_directory = root / 'Smoothness_Checks' / 'results' / 'example'
            old_directory.mkdir(parents=True)

            self.assertEqual(result_directory(root, 'example'), old_directory)

    def test_accepts_repository_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            repository = Path(temporary)
            review_responses = repository / 'Review_Responses'
            (review_responses / 'Smoothness_Checks').mkdir(parents=True)

            self.assertEqual(
                result_directory(repository, 'example'),
                review_responses / 'Smoothness_Checks' / 'results' / 'Baseline_Comparisons' /
                'Shared' / 'Multidimensional' / 'example',
            )


if __name__ == '__main__':
    unittest.main()
