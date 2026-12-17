"""Statistical inference, conditional counterfactuals, and run-verified figures (`Phases E–G`)."""

from seepagerl.analysis.counterfactual import ModelRelativeExplanation, explain_morl_decision
from seepagerl.analysis.figures import generate_run_figures
from seepagerl.analysis.statistics import (
    bootstrap_ci_mean,
    holm_bonferroni,
    summarize_paired_comparison,
)

__all__ = [
    "ModelRelativeExplanation",
    "bootstrap_ci_mean",
    "explain_morl_decision",
    "generate_run_figures",
    "holm_bonferroni",
    "summarize_paired_comparison",
]
