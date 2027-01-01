"""Report judge calibration results."""

from __future__ import annotations

import json
from dataclasses import asdict

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from evalsentry.calibration import Calibration
from evalsentry.reporting.console import usage_line


def render_calibration(result: Calibration, model: str, console: Console, *, show: int) -> None:
    graded = len(result.items) - len(result.errors)
    console.print(f"Judge [bold]{escape(model)}[/] vs {graded} human labels", highlight=False)
    agreement = result.agreement
    if agreement is None:
        console.print("[yellow]No items could be graded.[/]")
    else:
        line = f"Agreement {agreement.accuracy:.1%}"
        if agreement.kappa is not None:
            k = agreement.kappa
            line += (
                f" · Cohen's κ {k.estimate:.2f} "
                f"({k.confidence:.0%} CI {k.low:.2f} to {k.high:.2f}) · {kappa_label(k.estimate)}"
            )
        console.print(line, highlight=False)

        table = Table(show_header=True, header_style="bold", expand=False)
        table.add_column("")
        table.add_column("Human pass", justify="right")
        table.add_column("Human fail", justify="right")
        table.add_row(
            "Judge pass",
            str(agreement.both_pass),
            f"[red]{agreement.judge_only_pass}[/] (too lenient)",
        )
        table.add_row(
            "Judge fail",
            f"[red]{agreement.judge_only_fail}[/] (too strict)",
            str(agreement.both_fail),
        )
        console.print(table)

    disagreements = result.disagreements
    if disagreements and show > 0:
        table = Table(
            title=f"Disagreements ({min(show, len(disagreements))} of {len(disagreements)})",
            show_header=True,
            header_style="bold",
            expand=False,
        )
        table.add_column("Item", overflow="fold")
        table.add_column("Human")
        table.add_column("Judge")
        table.add_column("Judge reasoning", overflow="fold")
        for judged in disagreements[:show]:
            verdict = judged.verdict
            assert verdict is not None
            table.add_row(
                escape(judged.item.id),
                "pass" if judged.item.label else "fail",
                f"{'pass' if verdict.passed else 'fail'} {verdict.score}/5",
                escape(verdict.reasoning),
            )
        console.print(table)

    if result.errors:
        console.print(
            f"[yellow]{len(result.errors)} item(s) could not be graded[/], e.g. "
            f"{escape(result.errors[0].item.id)}: {escape(result.errors[0].error or '')}",
            highlight=False,
        )
    if result.usage.calls:
        console.print(usage_line(result.usage), highlight=False)


def kappa_label(kappa: float) -> str:
    """Landis & Koch (1977) descriptive bands, a common convention for kappa."""
    for threshold, label in (
        (0.8, "almost perfect"),
        (0.6, "substantial"),
        (0.4, "moderate"),
        (0.2, "fair"),
        (0.0, "slight"),
    ):
        if kappa > threshold:
            return label
    return "poor"


def calibration_to_json(result: Calibration, model: str) -> str:
    agreement = result.agreement
    return json.dumps(
        {
            "schema_version": 1,
            "model": model,
            "agreement": None
            if agreement is None
            else {
                "items": agreement.items,
                "accuracy": agreement.accuracy,
                "both_pass": agreement.both_pass,
                "both_fail": agreement.both_fail,
                "too_lenient": agreement.judge_only_pass,
                "too_strict": agreement.judge_only_fail,
                "kappa": None if agreement.kappa is None else asdict(agreement.kappa),
            },
            "usage": asdict(result.usage),
            "items": [
                {
                    "id": j.item.id,
                    "human": j.item.label,
                    "judge": j.judge_pass,
                    "score": None if j.verdict is None else j.verdict.score,
                    "reasoning": None if j.verdict is None else j.verdict.reasoning,
                    "error": j.error,
                }
                for j in result.items
            ],
        },
        indent=2,
    )
