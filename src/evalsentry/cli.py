"""Command-line interface.

Exit codes are part of the public contract so CI can act on them:
0 = success, 1 = tests failed (`run`) or regressions found (`compare`),
2 = usage, configuration or storage error.
"""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn
from rich.prompt import Prompt
from rich.table import Table

from evalsentry import __version__
from evalsentry.calibration import (
    Calibration,
    LabelItem,
    append_item,
    load_items,
    pending,
)
from evalsentry.calibration import calibrate as run_calibration
from evalsentry.ci import detect_revision, git
from evalsentry.compare import DEFAULT_ALPHA, Comparison, compare_runs
from evalsentry.config import JudgeConfig, Suite, load_suites
from evalsentry.config.json_schema import suite_json_schema_text
from evalsentry.errors import ConfigError, StorageError
from evalsentry.github import GitHubClient, GitHubError, PullRequestContext, comment_marker
from evalsentry.llm.cache import DEFAULT_CACHE_PATH, CacheMode, ResponseCache
from evalsentry.llm.metering import CostMeter
from evalsentry.models import RunResult, TestResult
from evalsentry.reporting import (
    calibration_to_json,
    comparison_to_html,
    comparison_to_json,
    comparison_to_markdown,
    missing_baseline_markdown,
    render_calibration,
    render_comparison,
    render_run,
    run_to_json,
)
from evalsentry.runner import (
    DEFAULT_CONCURRENCY,
    build_judge,
    compile_assertions,
    create_judge_client,
    run_suites,
)
from evalsentry.storage import DEFAULT_DB_PATH, RunStore

DEFAULT_BASELINE = "main"


class ExitCode(IntEnum):
    OK = 0
    TESTS_FAILED = 1
    USAGE_ERROR = 2


app = typer.Typer(
    name="evalsentry",
    help="Regression testing for LLM applications.",
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"evalsentry {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_version_callback, is_eager=True, help="Show version and exit."
        ),
    ] = False,
) -> None:
    """Regression testing for LLM applications."""


@app.command()
def run(
    path: Annotated[
        Path, typer.Argument(help="Suite file, or directory searched for *.yaml / *.yml.")
    ] = Path("evals"),
    concurrency: Annotated[
        int, typer.Option("--concurrency", "-c", min=1, help="Maximum target calls in flight.")
    ] = DEFAULT_CONCURRENCY,
    samples: Annotated[
        int | None,
        typer.Option("--samples", "-n", min=1, help="Calls per test; overrides suite settings."),
    ] = None,
    cache: Annotated[
        bool, typer.Option(help="Reuse cached judge responses from previous runs.")
    ] = True,
    refresh_cache: Annotated[
        bool, typer.Option("--refresh-cache", help="Call the judge again and update the cache.")
    ] = False,
    max_cost: Annotated[
        float | None,
        typer.Option("--max-cost", help="Stop judge calls once this many USD are spent."),
    ] = None,
    db: Annotated[
        Path,
        typer.Option(help="SQLite file where runs are recorded; the judge cache sits beside it."),
    ] = (DEFAULT_DB_PATH),
    store: Annotated[bool, typer.Option(help="Record the run in the database.")] = True,
    branch: Annotated[
        str | None,
        typer.Option(
            envvar="EVALSENTRY_BRANCH",
            help="Branch to record the run under (default: detected from CI or git).",
        ),
    ] = None,
    commit: Annotated[
        str | None,
        typer.Option(
            envvar="EVALSENTRY_COMMIT",
            help="Commit sha to record the run under (default: detected from git).",
        ),
    ] = None,
    json_out: Annotated[
        Path | None, typer.Option("--json-out", help="Also write a JSON report to this file.")
    ] = None,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="List passing tests too.")
    ] = False,
) -> None:
    """Run eval suites and report the results."""
    console = Console()
    err_console = Console(stderr=True)

    if refresh_cache and not cache:
        raise typer.BadParameter("--refresh-cache cannot be combined with --no-cache")
    if max_cost is not None and max_cost <= 0:
        raise typer.BadParameter("--max-cost must be greater than 0")

    # Resolve python targets relative to the project, like pytest's rootdir.
    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.insert(0, cwd)

    try:
        suites = load_suites(path)
        options = _RunOptions(
            concurrency=concurrency,
            samples=samples,
            cache_mode=_cache_mode(cache, refresh_cache),
            max_cost_usd=max_cost,
            cache_path=db.parent / DEFAULT_CACHE_PATH.name,
        )
        result = _run_with_progress(suites, options, console)
        if store:
            detected = detect_revision()
            with RunStore(db) as run_store:
                run_store.save_run(
                    result,
                    git_sha=commit or detected.sha,
                    git_branch=branch or detected.branch,
                )
    except (ConfigError, StorageError) as exc:
        err_console.print(f"[red]error:[/] {exc}", highlight=False)
        raise typer.Exit(ExitCode.USAGE_ERROR) from None

    render_run(result, console, verbose=verbose)
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(run_to_json(result), encoding="utf-8")

    raise typer.Exit(ExitCode.OK if result.ok else ExitCode.TESTS_FAILED)


@dataclass(frozen=True, slots=True)
class _RunOptions:
    concurrency: int
    samples: int | None
    cache_mode: CacheMode
    max_cost_usd: float | None
    cache_path: Path


def _cache_mode(cache: bool, refresh: bool) -> CacheMode:
    if not cache:
        return CacheMode.OFF
    return CacheMode.REFRESH if refresh else CacheMode.USE


def _run_with_progress(suites: list[Suite], options: _RunOptions, console: Console) -> RunResult:
    total = sum(len(suite.tests) for suite in suites)
    # The cache file is only created when a suite actually uses a judge.
    use_cache = options.cache_mode is not CacheMode.OFF and any(s.judge for s in suites)

    # A live progress bar only makes sense on an interactive terminal; CI logs get the report.
    with (
        ResponseCache(options.cache_path) if use_cache else nullcontext() as response_cache,
        Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            console=console,
            transient=True,
            disable=not console.is_terminal,
        ) as progress,
    ):
        task = progress.add_task("Running tests", total=total)

        def advance(_: TestResult) -> None:
            progress.advance(task)

        return asyncio.run(
            run_suites(
                suites,
                concurrency=options.concurrency,
                samples=options.samples,
                judge_client_factory=create_judge_client,
                cache=response_cache,
                cache_mode=options.cache_mode,
                max_cost_usd=options.max_cost_usd,
                on_result=advance,
            )
        )


@app.command()
def validate(
    path: Annotated[
        Path, typer.Argument(help="Suite file, or directory searched for *.yaml / *.yml.")
    ] = Path("evals"),
) -> None:
    """Check suites for mistakes without calling the app or any model.

    Catches YAML and schema errors, bad CSV/JSONL rows, unknown assertion
    types and params, and judge assertions without a judge. Fast enough to run
    after every edit, e.g. on suites written by an AI assistant.
    """
    try:
        suites = load_suites(path)
        for suite in suites:
            compile_assertions(suite)
    except ConfigError as exc:
        Console(stderr=True).print(f"[red]error:[/] {exc}", highlight=False)
        raise typer.Exit(ExitCode.USAGE_ERROR) from None

    tests = sum(len(suite.tests) for suite in suites)
    Console().print(
        f"[green]ok[/] {len(suites)} suite{'s' if len(suites) != 1 else ''}, "
        f"{tests} test{'s' if tests != 1 else ''}",
        highlight=False,
    )


@app.command()
def schema(
    out: Annotated[
        Path | None, typer.Option("--out", "-o", help="Write to this file instead of stdout.")
    ] = None,
) -> None:
    """Print the JSON Schema for suite files (editor autocomplete and validation)."""
    text = suite_json_schema_text()
    if out is None:
        typer.echo(text, nl=False)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")


@app.command()
def runs(
    db: Annotated[Path, typer.Option(help="SQLite file where runs are recorded.")] = (
        DEFAULT_DB_PATH
    ),
    limit: Annotated[int, typer.Option("--limit", "-l", min=1, help="Runs to show.")] = 20,
) -> None:
    """List recorded runs, newest first, to pick what to compare."""
    console = Console()
    try:
        with _open_store(db) as store:
            summaries = store.list_runs(limit)
    except StorageError as exc:
        Console(stderr=True).print(f"[red]error:[/] {exc}", highlight=False)
        raise typer.Exit(ExitCode.USAGE_ERROR) from None

    table = Table(show_header=True, header_style="bold", expand=False)
    for column in ("Run", "Started (UTC)", "Branch", "Commit"):
        table.add_column(column)
    for column in ("Passed", "Failed", "Errors", "Cost"):
        table.add_column(column, justify="right")
    for run in summaries:
        table.add_row(
            run.run_id[:8],
            run.started_at.strftime("%Y-%m-%d %H:%M"),
            escape(run.git_branch or "-"),
            (run.git_sha or "-")[:7],
            str(run.passed),
            str(run.failed),
            str(run.errored),
            f"${run.cost_usd:.4f}",
        )
    console.print(table)


class IfNoBase(StrEnum):
    ERROR = "error"  # exit 2, like any unknown reference
    SKIP = "skip"  # report that there is no baseline yet and exit 0


class FailOn(StrEnum):
    REGRESSION = "regression"  # significant or unverified regressions, or errored tests
    ANY_DROP = "any-drop"  # additionally, any lower pass rate even if not significant
    NEVER = "never"  # report only


@app.command()
def compare(
    base: Annotated[
        str, typer.Argument(help="Baseline: run id (prefix), branch, commit or git ref.")
    ] = DEFAULT_BASELINE,
    head: Annotated[str, typer.Argument(help="Run to evaluate; same forms as BASE.")] = "HEAD",
    alpha: Annotated[
        float, typer.Option(help="Significance level, between 0 and 1 (exclusive).")
    ] = DEFAULT_ALPHA,
    fail_on: Annotated[
        FailOn, typer.Option(help="What makes the command exit with code 1.")
    ] = FailOn.REGRESSION,
    db: Annotated[Path, typer.Option(help="SQLite file where runs are recorded.")] = (
        DEFAULT_DB_PATH
    ),
    json_out: Annotated[Path | None, typer.Option(help="Write a JSON report here.")] = None,
    md_out: Annotated[
        Path | None, typer.Option(help="Write a Markdown report (e.g. for a PR comment).")
    ] = None,
    html_out: Annotated[Path | None, typer.Option(help="Write an HTML report here.")] = None,
    if_no_base: Annotated[
        IfNoBase,
        typer.Option(help="What to do when BASE has no recorded run, e.g. a new repository."),
    ] = IfNoBase.ERROR,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="List unchanged tests too.")
    ] = False,
) -> None:
    """Compare two recorded runs and flag statistically significant regressions."""
    if not 0 < alpha < 1:
        raise typer.BadParameter("--alpha must be between 0 and 1 (exclusive)")

    try:
        with _open_store(db) as store:
            head_id = _resolve_ref(store, head)
            try:
                base_id = _resolve_ref(store, base)
            except StorageError:
                if if_no_base is IfNoBase.ERROR:
                    raise
                _report_missing_base(base, store.load_run(head_id), md_out, json_out)
                raise typer.Exit(ExitCode.OK) from None
            if base_id == head_id:
                raise StorageError(
                    f"{base!r} and {head!r} both resolve to run {base_id[:8]}; "
                    "record a run for each side first"
                )
            comparison = compare_runs(store.load_run(base_id), store.load_run(head_id), alpha=alpha)
    except StorageError as exc:
        Console(stderr=True).print(f"[red]error:[/] {exc}", highlight=False)
        raise typer.Exit(ExitCode.USAGE_ERROR) from None

    render_comparison(comparison, Console(), verbose=verbose)
    for path, render in (
        (json_out, comparison_to_json),
        (md_out, comparison_to_markdown),
        (html_out, comparison_to_html),
    ):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(render(comparison), encoding="utf-8")

    raise typer.Exit(_compare_exit_code(comparison, fail_on))


@app.command()
def label(
    items: Annotated[Path, typer.Argument(help="JSONL of {id, input, output, rubric} to label.")],
    out: Annotated[
        Path, typer.Option("--out", "-o", help="JSONL file labels are appended to.")
    ] = Path("labels.jsonl"),
) -> None:
    """Label outputs pass/fail by hand, to measure how far to trust the LLM judge.

    Resumable: items already in --out are skipped, and every answer is saved
    immediately. Keys: p = satisfies the rubric, f = doesn't, s = skip, q = quit.
    """
    console = Console()
    try:
        progress = pending(load_items(items), out)
    except ConfigError as exc:
        Console(stderr=True).print(f"[red]error:[/] {exc}", highlight=False)
        raise typer.Exit(ExitCode.USAGE_ERROR) from None

    total = progress.done + len(progress.todo)
    labelled = progress.done
    for item in progress.todo:
        console.rule(f"{labelled + 1}/{total} · {escape(item.id)}")
        console.print(f"[bold]Rubric[/]\n{escape(item.rubric)}\n", highlight=False)
        console.print(f"[bold]Input[/]\n{escape(_as_text(item.input))}\n", highlight=False)
        console.print(f"[bold]Output[/]\n{escape(_as_text(item.output))}\n", highlight=False)
        answer = Prompt.ask(
            "Satisfies the rubric? [p]ass / [f]ail / [s]kip / [q]uit",
            choices=["p", "f", "s", "q"],
            show_choices=False,
            console=console,
        )
        if answer == "q":
            break
        if answer == "s":
            continue
        append_item(out, item.model_copy(update={"label": answer == "p"}))
        labelled += 1
    console.print(f"{labelled}/{total} labelled; saved to {out}", highlight=False)


@app.command()
def calibrate(
    labels: Annotated[
        Path, typer.Argument(help="JSONL of labelled items from `evalsentry label`.")
    ],
    suite: Annotated[Path, typer.Option(help="Suite file whose `judge` settings are calibrated.")],
    concurrency: Annotated[int, typer.Option("--concurrency", "-c", min=1)] = DEFAULT_CONCURRENCY,
    cache: Annotated[bool, typer.Option(help="Reuse cached judge responses.")] = True,
    max_cost: Annotated[
        float | None, typer.Option("--max-cost", help="Stop judge calls after this many USD.")
    ] = None,
    min_kappa: Annotated[
        float | None,
        typer.Option(help="Exit 1 if Cohen's kappa is below this, e.g. to gate judge changes."),
    ] = None,
    show: Annotated[int, typer.Option(help="Disagreements to list.")] = 10,
    json_out: Annotated[Path | None, typer.Option(help="Write a JSON report here.")] = None,
) -> None:
    """Measure how often the suite's LLM judge agrees with human labels."""
    err_console = Console(stderr=True)
    try:
        (loaded,) = load_suites(suite)
        if loaded.judge is None:
            raise ConfigError(f"{suite}: suite has no `judge` to calibrate")
        items = load_items(labels)
        result = asyncio.run(_calibrate(items, loaded.judge, concurrency, cache, max_cost))
    except ValueError:  # more than one suite unpacked
        err_console.print("[red]error:[/] --suite must be a single suite file", highlight=False)
        raise typer.Exit(ExitCode.USAGE_ERROR) from None
    except (ConfigError, StorageError) as exc:
        err_console.print(f"[red]error:[/] {exc}", highlight=False)
        raise typer.Exit(ExitCode.USAGE_ERROR) from None

    render_calibration(result, loaded.judge.model, Console(), show=show)
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(calibration_to_json(result, loaded.judge.model), encoding="utf-8")

    kappa = result.agreement.kappa if result.agreement else None
    if min_kappa is not None and (kappa is None or kappa.estimate < min_kappa):
        raise typer.Exit(ExitCode.TESTS_FAILED)


async def _calibrate(
    items: list[LabelItem],
    judge_config: JudgeConfig,
    concurrency: int,
    use_cache: bool,
    max_cost: float | None,
) -> Calibration:
    meter = CostMeter(max_cost)
    with ResponseCache(DEFAULT_CACHE_PATH) if use_cache else nullcontext() as response_cache:
        judge = build_judge(judge_config, create_judge_client, response_cache, CacheMode.USE, meter)
        try:
            return await run_calibration(items, judge, concurrency=concurrency, meter=meter)
        finally:
            await judge.client.aclose()


def _as_text(value: object) -> str:
    return value if isinstance(value, str) else json.dumps(value, indent=2, ensure_ascii=False)


@app.command("github-comment")
def github_comment(
    report: Annotated[
        Path, typer.Argument(help="Markdown file to post, e.g. from `compare --md-out`.")
    ],
    token: Annotated[
        str | None,
        typer.Option(
            envvar="GITHUB_TOKEN", help="Token with pull-requests: write.", show_default=False
        ),
    ] = None,
    key: Annotated[
        str, typer.Option(help="Comment identity; use distinct keys for several evalsentry jobs.")
    ] = "comparison",
    best_effort: Annotated[
        bool,
        typer.Option(
            "--best-effort",
            help="Warn instead of failing when the comment can't be posted (e.g. fork PRs).",
        ),
    ] = False,
) -> None:
    """Post a report to the current pull request, updating evalsentry's earlier comment."""
    err_console = Console(stderr=True)
    try:
        if not token:
            raise GitHubError("no GitHub token; set GITHUB_TOKEN or pass --token")
        body = report.read_text(encoding="utf-8")
        pr = PullRequestContext.from_actions_env()
        client = GitHubClient(token, api_url=pr.api_url)
        try:
            action, url = client.upsert_pr_comment(pr, body, marker=comment_marker(key))
        finally:
            client.close()
    except (GitHubError, OSError) as exc:
        if best_effort:
            # GitHub Actions renders this as a warning annotation on the run.
            err_console.print(
                f"::warning title=evalsentry::comment not posted: {exc}", highlight=False
            )
            raise typer.Exit(ExitCode.OK) from None
        err_console.print(f"[red]error:[/] {exc}", highlight=False)
        raise typer.Exit(ExitCode.USAGE_ERROR) from None
    Console().print(f"{action.value} comment {url}", highlight=False)


def _report_missing_base(
    base: str, head: RunResult, md_out: Path | None, json_out: Path | None
) -> None:
    Console().print(
        f"No baseline yet: no recorded run matches {base!r}; nothing to compare with.",
        highlight=False,
    )
    report = {"schema_version": 1, "missing_base": base, "head_run_id": head.run_id}
    for path, text in (
        (md_out, missing_baseline_markdown(base, head)),
        (json_out, json.dumps(report, indent=2)),
    ):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")


def _resolve_ref(store: RunStore, ref: str) -> str:
    """Resolve via recorded runs first, then as a git ref (HEAD, HEAD~1, tags, ...)."""
    try:
        return store.resolve_run(ref)
    except StorageError:
        sha = git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
        if sha is None:
            raise
        try:
            return store.resolve_run(sha)
        except StorageError:
            raise StorageError(
                f"no recorded run for {ref!r} (commit {sha[:7]}); run `evalsentry run` there first"
            ) from None


def _compare_exit_code(comparison: Comparison, fail_on: FailOn) -> ExitCode:
    if fail_on is FailOn.NEVER:
        return ExitCode.OK
    failed = comparison.has_regressions or comparison.has_errors
    if fail_on is FailOn.ANY_DROP:
        failed = failed or comparison.has_drop
    return ExitCode.TESTS_FAILED if failed else ExitCode.OK


def _open_store(db: Path) -> RunStore:
    """Open an existing results database; reading commands never create one."""
    if not db.is_file():
        raise StorageError(f"{db}: no runs recorded yet; record one with `evalsentry run`")
    return RunStore(db)
