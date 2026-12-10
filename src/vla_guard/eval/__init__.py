"""Benchmark execution runner, stress matrix, failure analyzer, GIF recorder, and HTML report."""

from vla_guard.eval.failure_analyzer import PassiveFailureAnalyzer
from vla_guard.eval.recorder import EpisodeGifRecorder, save_side_by_side_gif
from vla_guard.eval.report import render_html_report
from vla_guard.eval.runner import EvaluationRunner, aggregate_metrics
from vla_guard.eval.stress_suite import run_stress_matrix

__all__ = [
    "EpisodeGifRecorder",
    "EvaluationRunner",
    "PassiveFailureAnalyzer",
    "aggregate_metrics",
    "render_html_report",
    "run_stress_matrix",
    "save_side_by_side_gif",
]
