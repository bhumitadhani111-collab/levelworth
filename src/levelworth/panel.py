"""Choice panel: coded alternatives, chosen index and respondent grouping."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .attributes import Spec


@dataclass
class Panel:
    """x: (T, J, K) coded alternatives with none last; y: chosen index; resp: respondent index.

    Tasks are stored respondent by respondent and every respondent has the same number of tasks.
    """

    x: np.ndarray
    y: np.ndarray
    resp: np.ndarray
    ids: np.ndarray
    tasks_per_resp: int

    @property
    def n_resp(self) -> int:
        return len(self.ids)

    def subset(self, rows: np.ndarray) -> Panel:
        """Panel of the respondents at positions `rows` (repeats allowed, as in a bootstrap)."""
        rows = np.asarray(rows, dtype=int)
        n = self.tasks_per_resp
        tasks = (rows[:, None] * n + np.arange(n)).ravel()
        return Panel(
            x=self.x[tasks],
            y=self.y[tasks],
            resp=np.repeat(np.arange(len(rows)), n),
            ids=self.ids[rows],
            tasks_per_resp=n,
        )

    def respondent_sum(self, per_task: np.ndarray) -> np.ndarray:
        """Sum a per-task quantity over each respondent's tasks."""
        return per_task.reshape(self.n_resp, self.tasks_per_resp, *per_task.shape[1:]).sum(axis=1)


def build_panel(
    spec: Spec, design_levels: np.ndarray, respondents: pd.DataFrame, choices: pd.DataFrame
) -> Panel:
    """Join the design (B, T, J, A), respondent blocks and choices into a Panel."""
    coded = spec.with_none(spec.encode(design_levels))
    ids = respondents["respondent"].to_numpy()
    block_of = dict(zip(respondents["respondent"], respondents["block"], strict=True))
    ordered = choices.sort_values(["respondent", "task"], kind="stable")
    counts = ordered.groupby("respondent").size()
    if counts.nunique() != 1:
        raise ValueError("every respondent must answer the same number of tasks")
    n = int(counts.iloc[0])
    xs = []
    for rid, task in zip(ordered["respondent"], ordered["task"], strict=True):
        xs.append(coded[block_of[rid], task])
    ids_sorted = np.array(sorted(ids))
    return Panel(
        x=np.asarray(xs),
        y=ordered["choice"].to_numpy(dtype=int),
        resp=np.repeat(np.arange(len(ids_sorted)), n),
        ids=ids_sorted,
        tasks_per_resp=n,
    )


def design_to_frame(spec: Spec, levels: np.ndarray) -> pd.DataFrame:
    rows = []
    n_blocks, n_tasks, n_alts, _ = levels.shape
    for b in range(n_blocks):
        for t in range(n_tasks):
            for j in range(n_alts):
                row = {"block": b, "task": t, "alt": j}
                for a, attr in enumerate(spec.attributes):
                    row[attr.name] = attr.label(int(levels[b, t, j, a]))
                rows.append(row)
    return pd.DataFrame(rows)


def frame_to_design(spec: Spec, frame: pd.DataFrame) -> np.ndarray:
    n_blocks = int(frame["block"].max()) + 1
    n_tasks = int(frame["task"].max()) + 1
    n_alts = int(frame["alt"].max()) + 1
    levels = np.zeros((n_blocks, n_tasks, n_alts, spec.n_attributes), dtype=int)
    lookup = [{label: i for i, label in enumerate(attr.labels)} for attr in spec.attributes]
    for row in frame.itertuples(index=False):
        for a, attr in enumerate(spec.attributes):
            levels[row.block, row.task, row.alt, a] = lookup[a][str(getattr(row, attr.name))]
    return levels


def load_panel(data_dir: str | Path, spec: Spec) -> tuple[Panel, pd.DataFrame]:
    """Load design.csv, respondents.csv and choices.csv from a data directory."""
    data_dir = Path(data_dir)
    for name in ("design.csv", "respondents.csv", "choices.csv"):
        if not (data_dir / name).exists():
            raise FileNotFoundError(f"{data_dir / name} not found; run the earlier steps first")
    design = frame_to_design(
        spec,
        pd.read_csv(data_dir / "design.csv", dtype=str, keep_default_na=False).astype(
            {"block": int, "task": int, "alt": int}
        ),
    )
    respondents = pd.read_csv(data_dir / "respondents.csv")
    choices = pd.read_csv(data_dir / "choices.csv")
    return build_panel(spec, design, respondents, choices), respondents


def load_screen(data_dir: str | Path) -> dict | None:
    path = Path(data_dir) / "screen.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_clean_panel(data_dir: str | Path, spec: Spec) -> tuple[Panel, dict | None]:
    """Panel with respondents flagged by `screen` removed, if a screen result exists."""
    panel, _ = load_panel(data_dir, spec)
    screen = load_screen(data_dir)
    if screen is None:
        return panel, None
    flagged = set(screen["flagged"])
    keep = np.array([i for i, rid in enumerate(panel.ids) if int(rid) not in flagged])
    return panel.subset(keep), screen
