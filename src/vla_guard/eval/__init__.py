"""Benchmark execution runner, metrics aggregation, GIF recorder, and HTML report generator."""

from vla_guard.eval.recorder import EpisodeGifRecorder, save_side_by_side_gif
from vla_guard.eval.report import render_html_report
from vla_guard.eval.runner import EvaluationRunner, aggregate_metrics

__all__ = [
    "EpisodeGifRecorder",
    "EvaluationRunner",
    "aggregate_metrics",
    "render_html_report",
    "save_side_by_side_gif",
]
