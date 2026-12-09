"""Paths for cached Fourier experiment results."""

from pathlib import Path


SMOOTHNESS_CHECKS_ROOT = Path(__file__).resolve().parent
REVIEW_RESPONSES_ROOT = SMOOTHNESS_CHECKS_ROOT.parent

KAN_LBFGS_RESULTS = 'Fourier_KAN_lbfgs_results'
KAN_ADAM_LBFGS_RESULTS = 'Fourier_KAN_adam_lbfgs_results'
MLP_ADAM_LBFGS_RESULTS = 'Fourier_MLP_adam_lbfgs_results'
NOISY_TARGET_RESULTS = 'Fourier_noisy_target_results'


def _review_responses_root(root):
    root = Path(root).resolve()
    if (root / 'Smoothness_Checks').is_dir():
        return root
    if root.name == 'Smoothness_Checks':
        return root.parent
    nested = root / 'Review_Responses'
    if (nested / 'Smoothness_Checks').is_dir():
        return nested
    return root


def result_directory(root, name):
    source_root = _review_responses_root(root)
    directory = source_root / 'Smoothness_Checks' / 'results' / name
    legacy_directory = source_root / name
    # Older result roots remain usable with --source-dir.
    if not directory.is_dir() and legacy_directory.is_dir():
        return legacy_directory
    return directory
