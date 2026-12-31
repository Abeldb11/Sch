"""Discrete Schrödinger Bridge package."""

from .feasibility import FeasibilityResult, check_feasibility
from .ipf import IPFResult, fit_joint
from .paths import sample_paths, step_probs, time_marginals
from .reference import kernel_powers, reference_joint
from .validate import validate

__all__ = [
    "FeasibilityResult",
    "IPFResult",
    "check_feasibility",
    "fit_joint",
    "kernel_powers",
    "reference_joint",
    "sample_paths",
    "step_probs",
    "time_marginals",
    "validate",
]