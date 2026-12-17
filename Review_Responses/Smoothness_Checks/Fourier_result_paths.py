"""Paths for cached Fourier experiment results."""

from pathlib import Path


SMOOTHNESS_CHECKS_ROOT = Path(__file__).resolve().parent
REVIEW_RESPONSES_ROOT = SMOOTHNESS_CHECKS_ROOT.parent

KAN_LBFGS_RESULTS = 'Fourier_KAN_lbfgs_results'
KAN_ADAM_LBFGS_RESULTS = 'Fourier_KAN_adam_lbfgs_results'
MLP_ADAM_LBFGS_RESULTS = 'Fourier_MLP_adam_lbfgs_results'
NOISY_TARGET_RESULTS = 'Fourier_noisy_target_results'


def _experiment_group(name):
    """Return the study purpose, model family, and dimensionality."""
    if 'noise' in name.lower() or 'noisy' in name.lower():
        return 'Noise_Robustness', 'Shared', 'Multidimensional' if '5D' in name or 'ND' in name else '1D_and_ND'
    if '30k' in name.lower():
        return 'Training_Budget_Studies', 'Shared', 'Multidimensional' if 'ND' in name else '1D'
    if 'lbfgs' in name.lower() or 'optimizer' in name.lower():
        if 'MLP' in name:
            family = 'MLPs'
        elif 'KAN' in name and 'depth' not in name.lower() and 'single_hidden' not in name.lower():
            family = 'KANs'
        else:
            family = 'Shared'
        dimensionality = '1D' if '1D' in name else 'Multidimensional'
        return 'Optimizer_Comparisons', family, dimensionality
    if name == 'Fourier_1D_adam_comparison':
        return 'Baseline_Comparisons', 'Shared', '1D'
    if name.startswith(('Fourier_1D_KAN', 'Fourier_ND_KAN', 'Fourier_5D_KAN', 'Fourier_KAN')):
        dimensionality = '1D' if '1D' in name else 'Multidimensional'
        return 'Hyperparameter_Tuning', 'KANs', dimensionality
    if name.startswith(('Fourier_1D_MLP', 'Fourier_MLP')):
        dimensionality = '1D' if '1D' in name else 'Multidimensional'
        return 'Hyperparameter_Tuning', 'MLPs', dimensionality
    if name.startswith('Fourier_ND'):
        return 'Hyperparameter_Tuning', 'Shared', 'Multidimensional'
    return 'Baseline_Comparisons', 'Shared', '1D' if name.startswith('Fourier_1D') else 'Multidimensional'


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
    purpose, family, study = _experiment_group(name)
    directory = (source_root / 'Smoothness_Checks' / 'results' /
                 purpose / family / study / name)
    legacy_directories = (source_root / 'Smoothness_Checks' / 'results' / name,
                          source_root / name)
    # Older result roots remain usable with --source-dir.
    if not directory.is_dir():
        for legacy_directory in legacy_directories:
            if legacy_directory.is_dir():
                return legacy_directory
    return directory
