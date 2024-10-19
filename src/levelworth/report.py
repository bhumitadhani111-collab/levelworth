"""Markdown report and part-worth chart."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .attributes import Spec  # noqa: E402
from .latentclass import LCFit  # noqa: E402
from .market import ScanRow  # noqa: E402
from .wtp import WTPRow  # noqa: E402


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def partworth_rows(spec: Spec, lc: LCFit) -> list[list[str]]:
    rows = []
    for i, name in enumerate(spec.param_names):
        rows.append([name] + [f"{lc.beta[k, i]:+.3f}" for k in range(lc.n_classes)])
    return rows


def plot_partworths(spec: Spec, lc: LCFit, path: Path) -> None:
    """Grouped bars of the part-worths per class (price per $10, none constant included)."""
    names = list(spec.param_names)
    positions = np.arange(len(names))
    width = 0.8 / lc.n_classes
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k in range(lc.n_classes):
        ax.bar(
            positions + (k - (lc.n_classes - 1) / 2) * width,
            lc.beta[k],
            width,
            label=f"class {k + 1} ({lc.pi[k]:.0%})",
        )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(positions)
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("part-worth (utility)")
    ax.set_title("Part-worths by latent class")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def wtp_rows(rows: list[WTPRow]) -> list[list[str]]:
    return [
        [
            r.group,
            f"{r.attribute}: {r.level}",
            f"{r.estimate:+.2f}",
            f"{r.se_delta:.2f}",
            f"{r.se_boot:.2f}",
            f"[{r.ci_low:+.2f}, {r.ci_high:+.2f}]",
        ]
        for r in rows
    ]


WTP_HEADERS = [
    "model",
    "level vs base",
    "WTP ($/month)",
    "SE (delta)",
    "SE (boot)",
    "95% CI (delta)",
]


def build_report(
    spec: Spec,
    lc: LCFit,
    ic_table: list[dict],
    wtp: list[WTPRow],
    screen_summary: dict,
    market: dict,
    out_dir: str | Path,
) -> Path:
    """Write report.md and partworths.png into out_dir and return the markdown path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plot_partworths(spec, lc, out / "partworths.png")
    ic_rows = [
        [
            str(r["classes"]),
            f"{r['log_likelihood']:.1f}",
            str(r["parameters"]),
            f"{r['bic']:.1f}",
            f"{r['caic']:.1f}",
        ]
        for r in ic_table
    ]
    best = min(ic_table, key=lambda r: r["bic"])["classes"]
    parts = [
        "# Conjoint report",
        "",
        "## Part-worths by class",
        "",
        f"The class model with the lowest BIC has {lc.n_classes} classes. Price is utility per $10 "
        "above $45; every other level is against the first level of its attribute.",
        "",
        md_table(
            ["parameter"] + [f"class {k + 1} ({lc.pi[k]:.1%})" for k in range(lc.n_classes)],
            partworth_rows(spec, lc),
        ),
        "",
        "![part-worths](partworths.png)",
        "",
        "## Willingness to pay",
        "",
        "Dollars per month against the base level, -beta_level / beta_price x $10. Delta-method "
        "errors use the respondent-clustered covariance; the bootstrap column resamples "
        f"respondents ({market['n_boot']} draws).",
        "",
        md_table(WTP_HEADERS, wtp_rows(wtp)),
        "",
        "## Model selection",
        "",
        md_table(["classes", "log-lik", "parameters", "BIC", "CAIC"], ic_rows),
        "",
        f"BIC is lowest at {best} classes.",
        "",
        "## Screening",
        "",
        f"RLH threshold ({round(screen_summary.get('quantile', 0.95) * 100)}th percentile of "
        f"{screen_summary['n_simulated']} simulated random responders): "
        f"{screen_summary['threshold']:.3f}. Flagged "
        f"{len(screen_summary['flagged'])} of {screen_summary['n_respondents']} respondents, "
        f"{screen_summary.get('n_straight', 0)} of them by giving the same answer position in "
        "every task.",
        "",
        "## Market scenario",
        "",
        f"Model: {market['model']}.",
        "",
        md_table(
            ["option", "share"],
            [[name, f"{share:.1%}"] for name, share in market["shares"]],
        ),
        "",
    ]
    if market.get("scan"):
        scan_rows: list[ScanRow] = market["scan"]
        best_row = market["best"]
        parts += [
            f"Revenue scan for plan {market['target']!r}: share x price per surveyed household.",
            "",
            md_table(
                ["price", "share", "revenue"],
                [[f"${r.price:g}", f"{r.share:.1%}", f"{r.revenue:.2f}"] for r in scan_rows],
            ),
            "",
            f"Revenue-maximising price: ${best_row.price:g}.",
            "",
        ]
    path = out / "report.md"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path
