"""Draw every experiment's figures in one paper-style look.

    python experiments/plots.py        # needs matplotlib

Reads only the recorded results in each run's folder (``report.json``,
``report.txt``, ``samples.jsonl``, ``ranks.jsonl``, ``*-judged.jsonl``,
``data.json``) and overwrites the PNGs in its ``plots/`` folder. Nothing is
re-measured: every number drawn is one the run's own report already states.

The look: pastel bars with black outlines, value labels on the bars, a boxed
plot with a light horizontal grid, a bold title, and a dashed red line for a
threshold. Green and salmon are hard to tell apart with red-green colour
blindness, so each series also has its own hatch (or marker shape) and a legend
entry: colour is never the only cue.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only; no display
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import ListedColormap, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parent
SAMPLE10 = ROOT / "2026-09-17-sample10"
LLM_SELECTION = ROOT / "2026-09-17-llm-selection"
SCORE_FLOOR = ROOT / "2026-09-17-score-floor"
JUDGE_COST = ROOT / "2026-09-17-judge-call-cost"
SELECTLLM = ROOT / "2026-09-21-selectllm"
TOPK = ROOT / "2026-09-21-topk"
RERANK = ROOT / "2026-09-22-rerank"

EDGE = "black"
GRID = "#d9d9d9"
THRESHOLD = "#c0392b"
MISSING = "#f2f2f2"

#: (fill, hatch, hatch colour) per series, always assigned in this order.
SERIES = [
    ("#a9d18e", "///", "#4f7f2f"),  # green, hatched
    ("#f4a39b", "", None),  # salmon, plain
    ("#9dc3e6", "\\\\\\", "#2e6a9e"),  # blue, back-hatched
    ("#f6d38a", "xx", "#9a7a25"),  # gold, cross-hatched
]
#: Line colour per series: a darker step of the fill, so a line reads on white.
LINES = ["#5e9c3f", "#d9665c", "#3b7fc0", "#c9982f"]
MARKERS = ["o", "s", "^", "D"]

STAGES = {"retrieval": "Retrieval", "generation": "Generation", "end_to_end": "End to end"}
LOWER_IS_BETTER = {"noise_sensitivity"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.titlepad": 10,
    "axes.labelsize": 12,
    "axes.edgecolor": EDGE,
    "axes.linewidth": 1.0,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10,
    "legend.edgecolor": "#c8c8c8",
    "legend.framealpha": 0.95,
    "hatch.linewidth": 1.0,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


# --- shared pieces -----------------------------------------------------------


def _axes(width: float, height: float, *, grid: str = "y"):
    fig, ax = plt.subplots(figsize=(width, height))
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
    return fig, ax


def _bars(ax, x, heights, width: float, series: int, *, bottom: float = 0) -> None:
    """Fill and hatch first, then a black outline on top.

    Two passes because matplotlib 3.7 draws a hatch in the patch's edge colour:
    one pass would give either black hatching or no black outline.
    """
    fill, hatch, hatch_colour = SERIES[series]
    ax.bar(x, heights, width, bottom=bottom, color=fill, hatch=hatch,
           edgecolor=hatch_colour or fill, linewidth=0, zorder=2)
    ax.bar(x, heights, width, bottom=bottom, fill=False, edgecolor=EDGE, linewidth=1.0,
           zorder=3)


def _line(ax, x, y, series: int, label: str, *, hollow: bool = False, style: str = "-") -> None:
    """A line in the series' colour with black-edged markers, hollow for a second stratum."""
    ax.plot(x, y, linestyle=style, linewidth=2, color=LINES[series], marker=MARKERS[series],
            markersize=8, markerfacecolor="white" if hollow else SERIES[series][0],
            markeredgecolor=EDGE, markeredgewidth=1.0, zorder=3, label=label)


def _threshold(ax, value: float, label: str, *, vertical: bool = False) -> None:
    draw = ax.axvline if vertical else ax.axhline
    draw(value, color=THRESHOLD, linestyle="--", linewidth=2, zorder=2, label=label)


def _handle(series: int):
    """Legend swatch matching ``_bars``: hatched fill under a black outline."""
    fill, hatch, hatch_colour = SERIES[series]
    return (Patch(facecolor=fill, hatch=hatch, edgecolor=hatch_colour or fill, linewidth=0),
            Patch(fill=False, edgecolor=EDGE, linewidth=1.0))


def _value_labels(ax, x, heights, fmt: str, *, size: float = 9.5, pad: float = 0.012) -> None:
    bottom, top = ax.get_ylim()
    for xi, h in zip(x, heights, strict=True):
        ax.text(xi, h + pad * (top - bottom), format(h, fmt), ha="center", va="bottom",
                fontsize=size, zorder=4)


def _metric(name: str) -> str:
    return f"{name} ↓" if name in LOWER_IS_BETTER else name


def _rotate(ax, labels, angle: int = 30) -> None:
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=angle, ha="right", rotation_mode="anchor")


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


def _model_name(directory: str) -> str:
    """``claude-haiku-4-5-20251001`` -> ``Haiku 4.5``."""
    family, *version = re.sub(r"-\d{8}$", "", directory.removeprefix("claude-")).split("-")
    return f"{family.capitalize()} {'.'.join(version)}".strip()


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


# --- 2026-09-17-sample10 -----------------------------------------------------


def all_scores(report: dict, out: Path) -> None:
    """Case x metric heatmap; a skipped score is shown as hatched gray, not as 0."""
    metrics = list(report["metrics"])
    cases = list(dict.fromkeys(s["case_id"] for s in report["scores"]))
    values = {(s["case_id"], s["metric"]): s["value"] for s in report["scores"]}
    # Greens from 0.08: a 0.00 cell is still tinted, so it never reads as missing.
    greens = plt.get_cmap("Greens")
    cmap = ListedColormap([greens(0.08 + 0.82 * i / 255) for i in range(256)])

    fig, ax = _axes(12.5, 6.8, grid="")
    for row, case in enumerate(cases):
        for col, metric in enumerate(metrics):
            value = values.get((case, metric))
            if value is None:
                ax.add_patch(Rectangle((col, row), 1, 1, facecolor=MISSING, hatch="//",
                                       edgecolor="#b5b5b5", linewidth=0))
                ax.text(col + 0.5, row + 0.5, "—", ha="center", va="center", fontsize=9,
                        color="#777777")
                continue
            ax.add_patch(Rectangle((col, row), 1, 1, facecolor=cmap(value),
                                   linewidth=0))
            ax.text(col + 0.5, row + 0.5, f"{value:.2f}", ha="center", va="center",
                    fontsize=9, color="white" if value >= 0.6 else "black")
    for col in range(1, len(metrics)):
        ax.axvline(col, color="white", linewidth=1.5)
    for row in range(1, len(cases)):
        ax.axhline(row, color="white", linewidth=1.5)

    ax.set_xlim(0, len(metrics))
    ax.set_ylim(len(cases), 0)
    ax.set_xticks([i + 0.5 for i in range(len(metrics))])
    ax.set_xticklabels([_metric(m) for m in metrics], rotation=35, ha="right",
                       rotation_mode="anchor")
    ax.set_yticks([i + 0.5 for i in range(len(cases))])
    ax.set_yticklabels(cases)
    ax.tick_params(length=0)

    bar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=cmap), ax=ax,
                       fraction=0.025, pad=0.02)
    bar.set_label("Score")
    ax.legend(handles=[Patch(facecolor=MISSING, hatch="//", edgecolor="#b5b5b5",
                             label="Not measured (no reference answer)")],
              loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, borderaxespad=0.3)
    ax.set_title("Every Score in the Run")
    ax.set_xlabel("Metric (↓ = lower is better)")
    ax.set_ylabel("Question")
    _save(fig, out)


def metric_means(report: dict, out: Path) -> None:
    """Mean per metric, one colour per pipeline stage."""
    rows = [(stage, name, s) for stage in STAGES for name, s in report["metrics"].items()
            if s["stage"] == stage and s["mean"] is not None]

    fig, ax = _axes(11, 5.4)
    ax.set_ylim(0, 1.15)
    stages = list(STAGES)
    for index, stage in enumerate(stages):
        x = [i for i, row in enumerate(rows) if row[0] == stage]
        means = [rows[i][2]["mean"] for i in x]
        _bars(ax, x, means, 0.62, index)
        _value_labels(ax, x, means, ".2f")
    _rotate(ax, [f"{_metric(name)} (n={s['scored']})" for _, name, s in rows])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend([_handle(i) for i in range(len(stages))], [STAGES[s] for s in stages],
              loc="upper right", ncol=3)
    ax.set_title("Mean Score by Metric (10 Questions)")
    ax.set_xlabel("Metric (n = questions scored; ↓ = lower is better)")
    ax.set_ylabel("Mean score")
    _save(fig, out)


def paired(report: dict, left: str, right: str, out: Path, title: str) -> None:
    """Two metrics on the same answers, side by side per question."""
    values = {(s["case_id"], s["metric"]): s["value"] for s in report["scores"]}
    cases = [c for c in dict.fromkeys(s["case_id"] for s in report["scores"])
             if values.get((c, left)) is not None and values.get((c, right)) is not None]
    cases.sort(key=lambda c: values[(c, left)])

    fig, ax = _axes(12, 5.4)
    ax.set_ylim(0, 1.2)
    width = 0.38
    for index, metric in enumerate((left, right)):
        x = [i + (index - 0.5) * width for i in range(len(cases))]
        heights = [values[(c, metric)] for c in cases]
        _bars(ax, x, heights, width, index)
        _value_labels(ax, x, heights, ".2f", size=8.5, pad=0.008)
    _rotate(ax, cases)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend([_handle(0), _handle(1)], [_metric(left), _metric(right)], loc="upper left",
              ncol=2)
    ax.set_title(title)
    ax.set_xlabel("Question")
    ax.set_ylabel("Score")
    _save(fig, out)


# --- 2026-09-17-llm-selection ------------------------------------------------


def load_runs(root: Path) -> list[dict]:
    """Every model folder holding a finished run, in name order."""
    runs = []
    for directory in sorted(p for p in root.iterdir() if (p / "report.json").exists()):
        samples = [json.loads(line) for line in (directory / "samples.jsonl").read_text()
                   .splitlines()]
        runs.append({
            "name": _model_name(directory.name),
            "report": json.loads((directory / "report.json").read_text()),
            "generate_s": [s["timings_ms"]["generate"] / 1000 for s in samples
                           if "_run" not in s and s.get("timings_ms", {}).get("generate")],
        })
    return runs


def model_quality(runs: list[dict], out: Path) -> None:
    metrics = list(runs[0]["report"]["metrics"])
    fig, ax = _axes(14, 5.6)
    ax.set_ylim(0, 1.2)
    width = 0.8 / len(runs)
    for index, run in enumerate(runs):
        x = [i + (index - (len(runs) - 1) / 2) * width for i in range(len(metrics))]
        means = [run["report"]["metrics"][m]["mean"] for m in metrics]
        _bars(ax, x, means, width, index)
        _value_labels(ax, x, means, ".2f", size=7.5, pad=0.008)
    _rotate(ax, [_metric(m) for m in metrics], angle=20)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend([_handle(i) for i in range(len(runs))], [r["name"] for r in runs],
              loc="upper left", ncol=len(runs))
    ax.set_title("Answer Quality by Model (10 Questions, Same Retrieved Context)")
    ax.set_xlabel("Metric (↓ = lower is better)")
    ax.set_ylabel("Mean score")
    _save(fig, out)


def model_latency(runs: list[dict], out: Path) -> None:
    """Median generate time as the bar, every question as a dot on top of it."""
    fig, ax = _axes(8.5, 5.4)
    top = max(max(r["generate_s"]) for r in runs) * 1.18
    ax.set_ylim(0, top)
    rng = random.Random(0)
    for index, run in enumerate(runs):
        median = _median(run["generate_s"])
        _bars(ax, [index], [median], 0.6, index)
        ax.scatter([index + rng.uniform(-0.17, 0.17) for _ in run["generate_s"]],
                   run["generate_s"], s=30, facecolor="white", edgecolor=EDGE,
                   linewidth=0.9, zorder=5)
        ax.text(index, max(run["generate_s"]) + 0.02 * top, f"median {median:.1f} s",
                ha="center", va="bottom", fontsize=9.5, zorder=6)
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels([r["name"] for r in runs])
    ax.legend(handles=[Patch(facecolor="#e6e6e6", edgecolor=EDGE, label="Median"),
                       Line2D([], [], marker="o", linestyle="none", markerfacecolor="white",
                              markeredgecolor=EDGE, label="One question")],
              loc="upper right")
    ax.set_title("Answer Latency by Model (Generate Stage)")
    ax.set_xlabel("Model")
    ax.set_ylabel("Generation time (s)")
    _save(fig, out)


def quality_vs_latency(runs: list[dict], out: Path, metric: str = "faithfulness") -> None:
    fig, ax = _axes(7.5, 5.4, grid="both")
    for index, run in enumerate(runs):
        x, y = _median(run["generate_s"]), run["report"]["metrics"][metric]["mean"]
        fill, _, _ = SERIES[index]
        ax.scatter(x, y, s=170, marker=MARKERS[index], facecolor=fill, edgecolor=EDGE,
                   linewidth=1.2, zorder=3, label=run["name"])
        ax.annotate(f"{run['name']}\n({x:.1f} s, {y:.3f})", (x, y), textcoords="offset points",
                    xytext=(0, 13), ha="center", va="bottom", fontsize=9)
    ax.set_xlim(0, 7)
    ax.set_ylim(0.83, 0.97)
    ax.text(0.03, 0.96, "↖ better: faster and more faithful", transform=ax.transAxes,
            va="top", fontsize=9.5, color="#444444")
    ax.legend(loc="lower right", markerscale=0.7)
    ax.set_title(f"{metric.capitalize()} vs. Latency by Model")
    ax.set_xlabel("Median generation time (s)")
    ax.set_ylabel(f"Mean {metric}")
    _save(fig, out)


# --- 2026-09-17-score-floor --------------------------------------------------


def score_floor(data: dict, out: Path, floor: float = 0.35) -> None:
    """Both groups on one axis; the overlap is the finding, the floor is far below."""
    groups = [
        ([r["first_correct_score"] for r in data["answerable"]
          if r.get("first_correct_score") is not None], "Answerable\n(first correct chunk)"),
        ([r["top_score"] for r in data["out_of_scope"]], "Out of scope\n(top chunk)"),
    ]

    fig, ax = _axes(7.5, 5.6)
    rng = random.Random(0)
    for index, (values, _) in enumerate(groups):
        fill, hatch, hatch_colour = SERIES[index]
        ax.boxplot([values], positions=[index], widths=0.5, patch_artist=True,
                   showfliers=False, showcaps=False, whiskerprops={"linewidth": 0},
                   medianprops={"linewidth": 0},
                   boxprops={"facecolor": fill, "hatch": hatch,
                             "edgecolor": hatch_colour or fill, "linewidth": 0})
        ax.boxplot([values], positions=[index], widths=0.5, patch_artist=True,
                   showfliers=False, boxprops={"facecolor": "none", "edgecolor": EDGE},
                   medianprops={"color": EDGE, "linewidth": 1.6}, whis=(0, 100))
        ax.scatter([index + rng.uniform(-0.15, 0.15) for _ in values], values, s=26,
                   facecolor="white", edgecolor=EDGE, linewidth=0.8, zorder=5, alpha=0.9)
        ax.text(index, max(values) + 0.012, f"{min(values):.3f}–{max(values):.3f}",
                ha="center", va="bottom", fontsize=10, fontweight="bold")

    answerable, out_of_scope = groups[0][0], groups[1][0]
    ax.axhspan(max(min(answerable), min(out_of_scope)), min(max(answerable), max(out_of_scope)),
               color="#9e9e9e", alpha=0.18, zorder=0, label="Overlap of the two ranges")
    ax.axhline(floor, color=THRESHOLD, linestyle="--", linewidth=2,
               label=f"MIN_RETRIEVAL_SCORE = {floor}")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"{label}, n={len(values)}" for values, label in groups])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0.3, 0.92)
    ax.legend(loc="center")
    ax.set_title("Retrieval Score: Answerable vs. Out-of-Scope Questions")
    ax.set_xlabel("Question group")
    ax.set_ylabel(f"Cosine similarity ({data['meta']['embed_model']})")
    _save(fig, out)


# --- 2026-09-17-judge-call-cost ----------------------------------------------


def judge_calls(data: dict, out: Path) -> None:
    metrics = [m["metric"] for m in data["metrics"]]
    counts = [[m["judge_calls_3_chunks"] for m in data["metrics"]],
              [m["judge_calls_8_chunks"] for m in data["metrics"]]]

    fig, ax = _axes(12, 5.4)
    ax.set_ylim(0, max(counts[1]) * 1.22)
    width = 0.38
    for index, heights in enumerate(counts):
        x = [i + (index - 0.5) * width for i in range(len(metrics))]
        _bars(ax, x, heights, width, index)
        _value_labels(ax, x, heights, "d")
    _rotate(ax, metrics)
    ax.legend([_handle(0), _handle(1)],
              [f"top_k = 3 ({sum(counts[0])} calls)", f"top_k = 8 ({sum(counts[1])} calls)"],
              loc="upper left")
    ax.set_title("Judge Calls per Question at Two Retrieval Depths")
    ax.set_xlabel("Metric")
    ax.set_ylabel("Judge calls for one question")
    _save(fig, out)


# --- 2026-09-21-selectllm ----------------------------------------------------

#: Arms in report order. A model keeps the colour and marker it has in the
#: 2026-09-17 model figures: Haiku salmon, Opus blue, Sonnet gold.
ARMS = {
    "opus5-low": ("Opus 5, low effort", 2),
    "opus5-med": ("Opus 5, medium effort", 0),
    "sonnet5-med": ("Sonnet 5, medium effort", 3),
    "haiku45": ("Haiku 4.5", 1),
}
STRATA = ["lookup", "broad", "blended", "trap"]


def _bootstrap_ci(values: list[float], draws: int = 10_000) -> tuple[float, float]:
    """95% interval of the mean, the 10,000-sample bootstrap the run's README reports."""
    rng = random.Random(0)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def load_selectllm(run: Path) -> list[dict]:
    report = {a["arm"]: a for a in json.loads((run / "report.json").read_text())["arms"]}
    ranks = [json.loads(line) for line in (run / "ranks.jsonl").read_text().splitlines()]
    return [
        {**report[arm], "name": name, "series": series,
         "ci": _bootstrap_ci([r["ranks"][arm] for r in ranks if arm in r["ranks"]])}
        for arm, (name, series) in ARMS.items()
    ]


def _arm_ticks(ax, arms: list[dict]) -> None:
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([a["name"].replace(", ", "\n") for a in arms])


def mean_rank(arms: list[dict], out: Path) -> None:
    """Bars start at rank 1, the best possible, so a shorter bar is a better model."""
    fig, ax = _axes(8.5, 5.4)
    ax.set_ylim(1, 1.95)
    for i, arm in enumerate(arms):
        mean, (low, high) = arm["mean_rank"], arm["ci"]
        _bars(ax, [i], [mean - 1], 0.6, arm["series"], bottom=1)
        ax.errorbar(i, mean, yerr=[[mean - low], [high - mean]], color=EDGE, capsize=6,
                    linewidth=1.2, zorder=5, label="95% bootstrap CI" if i == 0 else None)
        ax.text(i, high + 0.012, f"{mean:.2f}", ha="center", va="bottom", fontsize=10)
    _arm_ticks(ax, arms)
    ax.legend(loc="upper left")
    ax.set_title(f"Blind Ranking of Answers by Model ({arms[0]['ranked_n']} Rankings)")
    ax.set_xlabel("Model and effort")
    ax.set_ylabel("Mean rank (1 = best; lower is better)")
    _save(fig, out)


def accept_rate(arms: list[dict], out: Path, gate: float = 0.95) -> None:
    fig, ax = _axes(8.5, 5.4)
    ax.set_ylim(0, 115)
    for i, arm in enumerate(arms):
        pct = 100 * arm["accept_rate"]
        _bars(ax, [i], [pct], 0.6, arm["series"])
        ax.text(i, pct + 1.4, f"{pct:.1f}%", ha="center", va="bottom", fontsize=10)
    _threshold(ax, 100 * gate, f"Pre-registered gate = {gate:.0%}")
    _arm_ticks(ax, arms)
    ax.set_yticks(range(0, 101, 20))
    ax.legend(loc="upper left")
    ax.set_title("Answers Judged Acceptable, by Model")
    ax.set_xlabel("Model and effort")
    ax.set_ylabel("Acceptable answers (%)")
    _save(fig, out)


def rank_by_stratum(arms: list[dict], out: Path) -> None:
    fig, ax = _axes(12, 5.4)
    ax.set_ylim(1, 2.15)
    width = 0.8 / len(arms)
    for index, arm in enumerate(arms):
        x = [i + (index - (len(arms) - 1) / 2) * width for i in range(len(STRATA))]
        means = [arm["mean_rank_by_stratum"][s][0] for s in STRATA]
        _bars(ax, x, [m - 1 for m in means], width, arm["series"], bottom=1)
        _value_labels(ax, x, means, ".2f", size=8.5, pad=0.01)
    counts = arms[0]["mean_rank_by_stratum"]
    ax.set_xticks(range(len(STRATA)))
    ax.set_xticklabels([f"{s} (n={counts[s][1]})" for s in STRATA])
    ax.set_yticks([1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
    ax.legend([_handle(a["series"]) for a in arms], [a["name"] for a in arms], loc="upper left",
              ncol=len(arms))
    ax.set_title("Mean Rank by Question Type")
    ax.set_xlabel("Question type (n = rankings)")
    ax.set_ylabel("Mean rank (1 = best; lower is better)")
    _save(fig, out)


def cost_vs_rank(arms: list[dict], out: Path) -> None:
    """The rank axis runs upward from worst to best, so up and left is better."""
    fig, ax = _axes(8, 5.4, grid="both")
    for arm in arms:
        x, y, (low, high) = arm["cost_per_1k"], arm["mean_rank"], arm["ci"]
        ax.errorbar(x, y, yerr=[[y - low], [high - y]], fmt="none", ecolor=EDGE, capsize=5,
                    linewidth=1, zorder=2)
        ax.scatter(x, y, s=170, marker=MARKERS[arm["series"]], facecolor=SERIES[arm["series"]][0],
                   edgecolor=EDGE, linewidth=1.2, zorder=3, label=arm["name"])
        # Label on the left when another arm sits just to the right (the two Opus arms).
        left = any(0 < other["cost_per_1k"] - x < 3 for other in arms)
        ax.annotate(f"${x:.2f}", (x, y), xytext=(-13 if left else 13, 0),
                    textcoords="offset points", ha="right" if left else "left", va="center",
                    fontsize=9.5)
    ax.set_xlim(0, 32)
    ax.set_ylim(1.85, 1.25)
    ax.text(0.03, 0.96, "↖ better: cheaper and ranked higher", transform=ax.transAxes,
            va="top", fontsize=9.5, color="#444444")
    ax.legend(loc="lower right", markerscale=0.7)
    ax.set_title("Cost vs. Mean Rank by Model")
    ax.set_xlabel("Cost per 1,000 questions (USD)")
    ax.set_ylabel("Mean rank with 95% CI (1 = best)")
    _save(fig, out)


# --- 2026-09-21-topk ---------------------------------------------------------

KS_BROAD = [3, 5, 7, 9, 11, 15, 20, 25]
KS_ALL = [3, 5, 7, 9, 11]
NAMESPACES = ["people", "courses"]


def _jsonl(path: Path) -> list[dict]:
    return [row for row in map(json.loads, path.read_text().splitlines()) if "_run" not in row]


def load_topk(run: Path) -> dict:
    """Per namespace: broad questions judged to k=25, narrow questions judged to k=11."""
    return {ns: {"broad": _jsonl(run / f"{ns}-broad-k25-judged.jsonl"),
                 "narrow": [r for r in _jsonl(run / f"{ns}-k11-judged.jsonl")
                            if "-narrow-" in r["id"]]}
            for ns in NAMESPACES}


def _relevant_at(rows: list[dict], k: int) -> float:
    return sum(sum(c["relevant"] for c in r["chunks"][:k]) for r in rows) / len(rows)


def _precision_at(rows: list[dict], k: int) -> float:
    return 100 * sum(sum(c["relevant"] for c in r["chunks"][:k]) / len(r["chunks"][:k])
                     for r in rows) / len(rows)


def relevant_by_k(topk: dict, out: Path) -> None:
    fig, ax = _axes(8.5, 5.6, grid="both")
    ax.plot(KS_BROAD, KS_BROAD, color="#8c8c8c", linestyle=":", linewidth=1.5,
            label="Every chunk relevant (y = k)")
    for index, ns in enumerate(NAMESPACES):
        rows = topk[ns]["broad"]
        y = [_relevant_at(rows, k) for k in KS_BROAD]
        _line(ax, KS_BROAD, y, index, f"{ns.capitalize()}, broad questions (n={len(rows)})")
        ax.annotate(f"{y[-1]:.1f}", (KS_BROAD[-1], y[-1]), xytext=(9, 0),
                    textcoords="offset points", va="center", fontsize=10)
    _threshold(ax, 11, "Chosen top_k = 11", vertical=True)
    ax.set_xticks(KS_BROAD)
    ax.set_xlim(2, 27.5)
    ax.set_ylim(0, 27)
    ax.legend(loc="upper left")
    ax.set_title("Relevant Chunks Retrieved vs. k (Broad Questions)")
    ax.set_xlabel("k (chunks retrieved per namespace)")
    ax.set_ylabel("Mean relevant chunks in the top k")
    _save(fig, out)


def precision_by_k(topk: dict, out: Path) -> None:
    fig, ax = _axes(8.5, 5.6, grid="both")
    for index, ns in enumerate(NAMESPACES):
        broad, narrow = topk[ns]["broad"], topk[ns]["narrow"]
        _line(ax, KS_BROAD, [_precision_at(broad, k) for k in KS_BROAD], index,
              f"{ns.capitalize()}, broad (n={len(broad)})")
        _line(ax, KS_ALL, [_precision_at(narrow, k) for k in KS_ALL], index,
              f"{ns.capitalize()}, narrow (n={len(narrow)})", hollow=True, style=":")
    _threshold(ax, 11, "Chosen top_k = 11", vertical=True)
    ax.set_xticks(KS_BROAD)
    ax.set_xlim(2, 26)
    ax.set_ylim(0, 105)
    ax.legend(loc="lower right")
    ax.set_title("Precision vs. k by Namespace and Question Type")
    ax.set_xlabel("k (chunks retrieved per namespace)")
    ax.set_ylabel("Precision (% of top-k chunks relevant)")
    _save(fig, out)


# --- 2026-09-22-rerank -------------------------------------------------------


def load_rerank(run: Path) -> dict:
    """The three tables of the run's own ``report.txt``, read back as numbers."""
    text = (run / "report.txt").read_text()
    by_k: dict[int, dict[str, float]] = {}
    for k, arm, mrr in re.findall(
            r"^\s*(\d+)\s+(before|after)\s+[\d.]+\s+[\d.]+%\s+[\d.]+%\s+([\d.]+)\s+[\d.]+%$",
            text, re.M):
        by_k.setdefault(int(k), {})[arm] = float(mrr)
    # "blended blended" is one stratum spanning both namespaces: name it once.
    strata = [(corpus if corpus == stratum else f"{corpus} {stratum}", int(n), float(before),
               float(after))
              for corpus, stratum, n, before, after in re.findall(
                  r"^\s*([a-z]+)\s+([a-z]+)\s+(\d+)\s+[\d.]+%\s+[\d.]+%\s+([\d.]+)\s+([\d.]+)$",
                  text, re.M)]
    sweep = [(float(cutoff), float(prec), float(lost)) for cutoff, prec, lost in re.findall(
        r"^\s*(\d\.\d\d)\s+\d+\s+\d+\s+\d+\s+\d+\s+([\d.]+)%\s+([\d.]+)%$", text, re.M)]
    # A changed report format must fail here, not draw a figure with rows missing.
    assert len(by_k) == 4 and all(len(v) == 2 for v in by_k.values()), by_k
    assert len(strata) == 7 and len(sweep) == 11, (strata, sweep)
    return {"by_k": by_k, "strata": strata, "sweep": sweep}


ARMS_RERANK = [("before", "Cosine order (no reranking)"), ("after", "Reranked (bge-reranker-v2-m3)")]


def mrr_by_k(rerank: dict, out: Path) -> None:
    ks = sorted(rerank["by_k"])
    fig, ax = _axes(8.5, 5.4)
    ax.set_ylim(0, 1.15)
    width = 0.38
    for index, (arm, _) in enumerate(ARMS_RERANK):
        x = [i + (index - 0.5) * width for i in range(len(ks))]
        values = [rerank["by_k"][k][arm] for k in ks]
        _bars(ax, x, values, width, index)
        _value_labels(ax, x, values, ".3f", size=9.5, pad=0.008)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([f"k = {k}" for k in ks])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend([_handle(0), _handle(1)], [label for _, label in ARMS_RERANK], loc="upper left",
              ncol=2)
    ax.set_title("MRR Before and After Reranking (60 Questions)")
    ax.set_xlabel("Top k chunks scored")
    ax.set_ylabel("Mean reciprocal rank (MRR)")
    _save(fig, out)


def mrr_by_stratum(rerank: dict, out: Path) -> None:
    """No-answer strata are left out: they have no relevant chunk, so MRR is 0 by definition."""
    rows = [row for row in rerank["strata"] if not row[0].endswith("noans")]
    fig, ax = _axes(10, 5.4)
    ax.set_ylim(0, 1.15)
    width = 0.38
    for index in range(2):
        x = [i + (index - 0.5) * width for i in range(len(rows))]
        values = [row[2 + index] for row in rows]
        _bars(ax, x, values, width, index)
        _value_labels(ax, x, values, ".3f", size=9, pad=0.008)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([f"{name}{' (control)' if name == 'blended' else ''}\nn={n}"
                        for name, n, _, _ in rows])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend([_handle(0), _handle(1)], [label for _, label in ARMS_RERANK], loc="upper left",
              ncol=2)
    ax.set_title("MRR by Question Type at k = 11")
    ax.set_xlabel("Namespace and question type")
    ax.set_ylabel("Mean reciprocal rank (MRR)")
    _save(fig, out)


def cutoff_sweep(rerank: dict, out: Path, limit: float = 5.0) -> None:
    cutoffs = [c for c, _, _ in rerank["sweep"]]
    precision = [p for _, p, _ in rerank["sweep"]]
    lost = [lo for _, _, lo in rerank["sweep"]]
    fig, ax = _axes(8.5, 5.6, grid="both")
    _line(ax, cutoffs, precision, 0, "Precision of the chunks kept")
    _line(ax, cutoffs, lost, 1, "Relevant chunks discarded")
    _threshold(ax, limit, f"Pre-registered limit: discard < {limit:.0f}%")
    # Label the cheapest nonzero cutoff: the price of any cutoff at all.
    ax.annotate(f"{precision[1]:.1f}%", (cutoffs[1], precision[1]), xytext=(-8, 8),
                textcoords="offset points", ha="right", fontsize=10, fontweight="bold")
    ax.annotate(f"{lost[1]:.1f}% lost", (cutoffs[1], lost[1]), xytext=(10, -14),
                textcoords="offset points", fontsize=10, fontweight="bold")
    ax.set_xlim(-0.03, 0.83)
    ax.set_ylim(-3, 100)
    ax.legend(loc="center right")
    ax.set_title("Rerank Score Cutoff: Precision Gained vs. Relevance Lost")
    ax.set_xlabel("Cutoff on the rerank score (RERANK_MIN_SCORE)")
    ax.set_ylabel("Percent")
    _save(fig, out)


def main() -> None:
    report = json.loads((SAMPLE10 / "report.json").read_text())
    all_scores(report, SAMPLE10 / "plots/01-all-scores.png")
    metric_means(report, SAMPLE10 / "plots/02-metric-means.png")
    paired(report, "context_utilization", "faithfulness",
           SAMPLE10 / "plots/03-utilization-vs-faithfulness.png",
           "Context Utilization vs. Faithfulness on the Same Answers")
    paired(report, "answer_correctness", "semantic_similarity",
           SAMPLE10 / "plots/04-correctness-vs-similarity.png",
           "Answer Correctness vs. Semantic Similarity on the Same Answers")

    runs = load_runs(LLM_SELECTION)
    model_quality(runs, LLM_SELECTION / "plots/01-quality-by-model.png")
    model_latency(runs, LLM_SELECTION / "plots/02-latency-by-model.png")
    quality_vs_latency(runs, LLM_SELECTION / "plots/03-quality-vs-latency.png")

    score_floor(json.loads((SCORE_FLOOR / "data.json").read_text()),
                SCORE_FLOOR / "plots/01-score-floor-overlap.png")
    judge_calls(json.loads((JUDGE_COST / "data.json").read_text()),
                JUDGE_COST / "plots/01-judge-calls.png")

    arms = load_selectllm(SELECTLLM)
    mean_rank(arms, SELECTLLM / "plots/01-mean-rank.png")
    accept_rate(arms, SELECTLLM / "plots/02-accept-rate.png")
    rank_by_stratum(arms, SELECTLLM / "plots/03-rank-by-question-type.png")
    cost_vs_rank(arms, SELECTLLM / "plots/04-cost-vs-rank.png")

    topk = load_topk(TOPK)
    relevant_by_k(topk, TOPK / "plots/01-relevant-by-k.png")
    precision_by_k(topk, TOPK / "plots/02-precision-by-k.png")

    rerank = load_rerank(RERANK)
    mrr_by_k(rerank, RERANK / "plots/01-mrr-by-k.png")
    mrr_by_stratum(rerank, RERANK / "plots/02-mrr-by-question-type.png")
    cutoff_sweep(rerank, RERANK / "plots/03-cutoff-sweep.png")


if __name__ == "__main__":
    main()
