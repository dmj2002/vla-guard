"""Benchmark execution runner, metrics aggregation, and GitHub Pages HTML report generator."""

from vla_guard.eval.report import render_html_report
from vla_guard.eval.runner import EvaluationRunner, aggregate_metrics

__all__ = ["EvaluationRunner", "aggregate_metrics", "render_html_report"]
