"""Command line interface: design, simulate-responses, fit, screen, classes, wtp, market, report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer

from . import analysis
from .attributes import Spec, load_plans, load_spec
from .design import build_design, level_frequencies
from .latentclass import LCFit
from .market import iia_check, parse_grid, plan_matrix, price_scan, shares
from .mnl import estimate, mcfadden_r2
from .panel import design_to_frame, frame_to_design
from .report import WTP_HEADERS, build_report, wtp_rows
from .simulate import simulate_survey
from .wtp import wtp_table

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)

DataOpt = Annotated[Path, typer.Option("--data", help="Directory holding the survey files.")]
ConfigOpt = Annotated[Path, typer.Option("--config", help="Attribute specification (YAML).")]
DEFAULT_DATA = Path("data")
DEFAULT_CONFIG = Path("config/broadband.yaml")
DEFAULT_MARKET = Path("config/market.yaml")
TRACE_TOLERANCE = 1e-9  # largest log-likelihood decrease treated as rounding
MODELS = ("pooled", "classes")


def _table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [
        max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)
    ]
    lines = ["  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True))]
    lines.append("  ".join("-" * w for w in widths))
    lines += ["  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)) for r in rows]
    return "\n".join(lines)


def em_note(fit: LCFit) -> str:
    """Describe the EM trace of a fit, checking it rather than assuming it is monotone."""
    drop = -float(np.diff(fit.trace).min()) if len(fit.trace) > 1 else 0.0
    if drop > TRACE_TOLERANCE:
        return f"EM log-likelihood fell by up to {drop:.2g} within {fit.iterations} iterations"
    return f"EM log-likelihood never decreased over {fit.iterations} iterations"


def _spec(config: Path) -> Spec:
    try:
        return load_spec(config)
    except (OSError, ValueError) as error:
        typer.echo(f"error: cannot load {config}: {error}", err=True)
        raise typer.Exit(2) from error


def _guard(action):
    """Turn a missing-file error into a short message."""
    try:
        return action()
    except FileNotFoundError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from error


@app.command()
def design(
    data: DataOpt = DEFAULT_DATA,
    config: ConfigOpt = DEFAULT_CONFIG,
    tasks: int = 12,
    blocks: int = 10,
    alts: int = 3,
    seed: int = 1,
    iterations: Annotated[int, typer.Option(help="Swap-search iterations.")] = 20000,
) -> None:
    """Build a level-balanced D-efficient design and compare it with random designs."""
    spec = _spec(config)
    report = build_design(spec, tasks, blocks, alts, seed, iterations=iterations)
    data.mkdir(parents=True, exist_ok=True)
    design_to_frame(spec, report.levels).to_csv(data / "design.csv", index=False)
    for stale in analysis.FROM_DESIGN:
        (data / stale).unlink(missing_ok=True)
    typer.echo(f"design: {blocks} blocks x {tasks} tasks x {alts} alternatives (+ none)")
    typer.echo(
        f"swap search: {report.search.accepted} swaps accepted, "
        f"{report.search.rejected_constraint} rejected by the duplicate/dominance rules"
    )
    typer.echo(f"D-error, starting design : {report.search.initial_d_error:.4f}")
    typer.echo(f"D-error, searched design : {report.d_error:.4f}")
    typer.echo(
        f"D-error, {len(report.random_d_errors)} random designs: best {report.random_best:.4f}, "
        f"mean {report.random_mean:.4f}"
    )
    typer.echo(f"searched / random mean   : {report.d_error / report.random_mean:.3f}")
    rows = [
        [r["attribute"], r["level"], str(r["total"]), f"{r['min_per_block']}-{r['max_per_block']}"]
        for r in level_frequencies(spec, report.levels)
    ]
    typer.echo("")
    typer.echo(_table(["attribute", "level", "total", "per block"], rows))


@app.command("simulate-responses")
def simulate_responses(
    data: DataOpt = DEFAULT_DATA,
    config: ConfigOpt = DEFAULT_CONFIG,
    seed: int = 2,
    n: Annotated[int, typer.Option(help="Respondents, inattentive ones included.")] = 630,
    classes: Annotated[int, typer.Option(help="1 (value seekers only) or 2.")] = 2,
    inattentive: Annotated[
        int | None, typer.Option(help="Inattentive respondents (default 30, or 0 for one class).")
    ] = None,
) -> None:
    """Simulate respondents answering the design; writes respondents, choices and truth."""
    spec = _spec(config)
    path = data / "design.csv"
    if not path.exists():
        typer.echo(f"error: {path} not found; run `levelworth design` first", err=True)
        raise typer.Exit(2)
    levels = frame_to_design(
        spec,
        pd.read_csv(path, dtype=str, keep_default_na=False).astype(
            {"block": int, "task": int, "alt": int}
        ),
    )
    survey = simulate_survey(
        spec, levels, seed=seed, n=n, n_classes=classes, inattentive=inattentive
    )
    survey.respondents.to_csv(data / "respondents.csv", index=False)
    survey.choices.to_csv(data / "choices.csv", index=False)
    (data / "truth.json").write_text(json.dumps(survey.truth, indent=1), encoding="utf-8")
    for stale in analysis.FROM_RESPONSES:
        (data / stale).unlink(missing_ok=True)
    chosen = survey.choices["choice"]
    typer.echo(
        f"{n} respondents, {len(survey.choices)} choices, "
        f"{len(survey.truth['inattentive_ids'])} inattentive"
    )
    typer.echo(f"share of tasks where none was chosen: {(chosen == levels.shape[2]).mean():.1%}")


@app.command()
def fit(data: DataOpt = DEFAULT_DATA, config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Pooled MNL by Newton's method with respondent-clustered standard errors."""
    spec = _spec(config)
    panel, _ = _guard(lambda: analysis.load_panel(data, spec))
    result = estimate(panel)
    typer.echo(
        f"pooled MNL: {panel.n_resp} respondents, {len(panel.y)} tasks, "
        f"log-likelihood {result.log_likelihood:.2f}, "
        f"McFadden R2 {mcfadden_r2(result, panel):.3f}, "
        f"{result.method} in {result.iterations} iterations"
    )
    se = result.se
    rows = [
        [name, f"{b:+.3f}", f"{s:.3f}", f"{b / s:+.1f}"]
        for name, b, s in zip(spec.param_names, result.beta, se, strict=True)
    ]
    typer.echo(_table(["parameter", "estimate", "cluster SE", "z"], rows))


@app.command()
def screen(
    data: DataOpt = DEFAULT_DATA,
    config: ConfigOpt = DEFAULT_CONFIG,
    classes: Annotated[int, typer.Option(help="Classes in the model that scores RLH.")] = 2,
    seed: int = 3,
    sims: int = 2000,
    quantile: Annotated[
        float, typer.Option(help="Quantile of the random-responder RLH null used as threshold.")
    ] = analysis.SCREEN_QUANTILE,
) -> None:
    """Flag respondents whose RLH is no better than random responders, refit once."""
    spec = _spec(config)
    result = _guard(lambda: analysis.run_screen(spec, data, classes, seed, sims, quantile))
    panel, _ = analysis.load_panel(data, spec)
    typer.echo(
        f"RLH of {sims} simulated random responders: mean {result.null_rlh.mean():.3f}, "
        f"{round(quantile * 100)}th percentile {result.threshold:.3f}"
    )
    typer.echo(
        f"respondents: {panel.n_resp}, flagged: {result.n_flagged} "
        f"({int(result.straight.sum())} gave the same answer position in every task)"
    )
    typer.echo(
        f"RLH, flagged respondents: mean {result.rlh[result.flagged].mean():.3f}; "
        f"kept: mean {result.rlh[~result.flagged].mean():.3f}"
    )
    truth = analysis.load_truth(data)
    if truth:
        planted = set(truth["inattentive_ids"])
        flagged = {int(i) for i in panel.ids[result.flagged]}
        typer.echo(
            f"planted inattentive flagged: {len(planted & flagged)} of {len(planted)}; "
            f"genuine flagged: {len(flagged - planted)} of {panel.n_resp - len(planted)}"
        )
    typer.echo(f"refit on {result.clean_panel.n_resp} respondents; screen.json written")


@app.command()
def classes(
    data: DataOpt = DEFAULT_DATA,
    config: ConfigOpt = DEFAULT_CONFIG,
    max_classes: Annotated[int, typer.Option("--max", help="Largest number of classes.")] = 4,
    starts: int = 10,
    seed: int = 4,
) -> None:
    """Latent-class MNL by EM for 1..max classes; BIC and CAIC; class shares and part-worths."""
    spec = _spec(config)
    panel, selection = _guard(lambda: analysis.run_classes(spec, data, max_classes, starts, seed))
    screen_info = analysis.load_screen_summary(data)
    typer.echo(f"{panel.n_resp} respondents{screen_info}")
    rows = [
        [
            str(f.n_classes),
            f"{f.log_likelihood:.1f}",
            str(f.n_params),
            f"{f.bic:.1f}",
            f"{f.caic:.1f}",
            "*" if f is selection.best else "",
        ]
        for f in selection.fits
    ]
    typer.echo(_table(["classes", "log-lik", "params", "BIC", "CAIC", "best"], rows))
    best = selection.best
    typer.echo("")
    typer.echo(f"class shares: {', '.join(f'{p:.1%}' for p in best.pi)} ({em_note(best)})")
    headers = ["parameter"] + [f"class {k + 1}" for k in range(best.n_classes)]
    prows = [
        [name] + [f"{best.beta[k, i]:+.3f}" for k in range(best.n_classes)]
        for i, name in enumerate(spec.param_names)
    ]
    typer.echo(_table(headers, prows))
    truth = analysis.load_truth(data)
    if truth and best.n_classes == len(truth["classes"]):
        typer.echo("")
        planted = ", ".join(f"{c['name']} {c['share']:.0%}" for c in truth["classes"])
        typer.echo(f"planted classes: {planted}")


@app.command()
def wtp(
    data: DataOpt = DEFAULT_DATA,
    config: ConfigOpt = DEFAULT_CONFIG,
    boot: Annotated[int, typer.Option(help="Bootstrap draws (respondents resampled).")] = 200,
    seed: int = 5,
) -> None:
    """Willingness to pay per level: pooled and per class, delta-method CIs and bootstrap SEs."""
    spec = _spec(config)
    panel, lc, _ = _guard(lambda: analysis.best_classes(spec, data))
    pooled = estimate(panel)
    rows = wtp_table(spec, panel, pooled, lc, n_boot=boot, seed=seed)
    typer.echo(_table(WTP_HEADERS, wtp_rows(rows)))


def _model_inputs(spec: Spec, data: Path, model: str):
    panel, lc, _ = analysis.best_classes(spec, data)
    if model == "pooled":
        fit_ = estimate(panel)
        return fit_.beta[None, :], np.ones(1)
    return lc.beta, lc.pi


@app.command()
def market(
    data: DataOpt = DEFAULT_DATA,
    config: ConfigOpt = DEFAULT_CONFIG,
    plans: Annotated[Path, typer.Option(help="Competing plans (YAML).")] = DEFAULT_MARKET,
    model: Annotated[str, typer.Option(help="pooled or classes.")] = "classes",
    price_scan_plan: Annotated[
        str | None, typer.Option("--price-scan", help="Name of the plan to scan.")
    ] = None,
    grid: Annotated[str, typer.Option(help="Price grid START:STOP:STEP.")] = "50:110:5",
) -> None:
    """Share of preference for a set of plans, plus an optional revenue-maximising price scan."""
    spec = _spec(config)
    if model not in MODELS:
        typer.echo("error: --model must be 'pooled' or 'classes'", err=True)
        raise typer.Exit(2)
    try:
        plan_list = load_plans(plans, spec)
        betas, weights = _guard(lambda: _model_inputs(spec, data, model))
        xs = plan_matrix(spec, plan_list)
        result = shares(spec, xs, betas, weights)
        typer.echo(f"model: {model}")
        names = [n for n, _ in plan_list] + ["none"]
        typer.echo(
            _table(
                ["option", "share"], [[n, f"{s:.1%}"] for n, s in zip(names, result, strict=True)]
            )
        )
        if len(plan_list) >= 3:
            check = iia_check(spec, plan_list, betas, weights)
            typer.echo("")
            typer.echo(
                f"IIA check: adding a copy of {plan_list[0][0]!r} moves the share ratio "
                f"{plan_list[1][0]} / {plan_list[2][0]} from {check['ratio_before']:.4f} to "
                f"{check['ratio_after']:.4f} ({check['relative_change']:+.2%})"
            )
        if price_scan_plan:
            rows, best = price_scan(
                spec, plan_list, price_scan_plan, parse_grid(grid), betas, weights
            )
            typer.echo("")
            typer.echo(f"price scan for {price_scan_plan} (revenue = share x price)")
            typer.echo(
                _table(
                    ["price", "share", "revenue"],
                    [[f"${r.price:g}", f"{r.share:.1%}", f"{r.revenue:.2f}"] for r in rows],
                )
            )
            typer.echo(f"revenue-maximising price: ${best.price:g}")
    except ValueError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from error


@app.command()
def report(
    data: DataOpt = DEFAULT_DATA,
    config: ConfigOpt = DEFAULT_CONFIG,
    out: Annotated[Path, typer.Option(help="Output directory.")] = Path("out"),
    plans: Annotated[Path, typer.Option(help="Competing plans (YAML).")] = DEFAULT_MARKET,
    boot: int = 200,
    grid: str = "50:110:5",
) -> None:
    """Write report.md and partworths.png from the survey in the data directory."""
    spec = _spec(config)
    try:
        if not (data / analysis.SCREEN_FILE).exists():
            _guard(lambda: analysis.run_screen(spec, data))
        panel, lc, table = _guard(lambda: analysis.best_classes(spec, data))
        pooled = estimate(panel)
        rows = wtp_table(spec, panel, pooled, lc, n_boot=boot)
        plan_list = load_plans(plans, spec)
        xs = plan_matrix(spec, plan_list)
        names = [n for n, _ in plan_list] + ["none"]
        result = shares(spec, xs, lc.beta, lc.pi)
        target = plan_list[0][0]
        scan, best = price_scan(spec, plan_list, target, parse_grid(grid), lc.beta, lc.pi)
        market_info = {
            "model": f"latent class ({lc.n_classes} classes)",
            "shares": list(zip(names, (float(s) for s in result), strict=True)),
            "scan": scan,
            "best": best,
            "target": target,
            "n_boot": boot,
        }
        path = build_report(spec, lc, table, rows, analysis.load_screen(data), market_info, out)
    except ValueError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from error
    typer.echo(f"wrote {path} and {path.parent / 'partworths.png'}")
