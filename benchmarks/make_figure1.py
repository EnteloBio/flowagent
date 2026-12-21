"""Figure 1: FlowBench evaluation tiers and the FlowAgent runtime path (schematic).

Redrawn for the December 2026 revision so the counts match the benchmark.

  python make_figure1.py
"""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent / "results" / "rerun_2026-12" / "manuscript"
plt.rcParams.update({"font.family": "Arial", "svg.fonttype": "none", "pdf.fonttype": 42})
CHIP = dict(fc="#f1ede6", ec="#c9c5bd", lw=1.3)
INK = "#2b2b2b"


def box(ax, x, y, w, h, r=0.012, **kw):
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r},rounding_size={r * 1.6}", **kw))


def chip(ax, x, y, w, h, title, sub=None):
    box(ax, x, y, w, h, **CHIP)
    if sub:
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontsize=11.5, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=10.5, color=INK)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=11.5, fontweight="bold", color=INK)


def tier(ax, y, h, edge, fill, title, question):
    box(ax, 0.055, y, 0.905, h, r=0.014, fc=fill, ec=edge, lw=2.2)
    ax.text(0.075, y + h - 0.028, title, fontsize=13.5, fontweight="bold", color=edge, va="center")
    ax.text(0.075, y + h - 0.062, question, fontsize=12, fontweight="bold", color=INK, va="center")


def row(ax, y, h, items, x0=0.075, x1=0.94, gap=0.016):
    w = (x1 - x0 - gap * (len(items) - 1)) / len(items)
    for i, it in enumerate(items):
        chip(ax, x0 + i * (w + gap), y, w, h, *(it if isinstance(it, tuple) else (it,)))


def main():
    fig = plt.figure(figsize=(10.4, 9.6)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.03, 0.975, "A", fontsize=17, fontweight="bold", va="center")
    # Tier 1
    tier(ax, 0.785, 0.165, "#1a7f4b", "#dfeee2", "Tier 1: Planning correctness", "Can the model assemble a correct workflow for a request?")
    row(ax, 0.800, 0.050, ["66 prompts", "5 assay classes", "23 models", "3 replicates per cell", "4,554 plans"])
    # Tier 2
    tier(ax, 0.520, 0.240, "#2596be", "#d6ebf5", "Tier 2: Fault recovery", "Can the model repair a failing step, and refuse when the fault is unrecoverable?")
    row(ax, 0.605, 0.066, [("Easy (12 faults)", "Single-command fix"), ("Hard (7 faults)", "Pipeline-level reasoning"), ("Unrecoverable (8 faults)", "Correct answer is refusal")])
    ax.text(0.075, 0.578, "27 faults that run the real tool; expected behaviour per fault: repair (13), refuse (8), either (6); 3,105 trials", fontsize=10.3, color=INK, va="center")
    ax.text(0.075, 0.548, "Outcomes: valid repair, refusal, valid repair with input overwritten, failed repair, invalid repair, no usable response", fontsize=10.3, color=INK, va="center")
    # Tier 3
    tier(ax, 0.335, 0.160, "#e8452c", "#f5dedd", "Tier 3: Biological interpretation", "Can the model interpret the outputs of a completed workflow?")
    row(ax, 0.350, 0.050, ["92 questions", "7 public datasets", "83 multiple-choice (2 tiers)", "9 open-ended"])
    # B
    ax.text(0.03, 0.290, "B", fontsize=17, fontweight="bold", va="center")
    ax.text(0.075, 0.290, "Evaluation substrate", fontsize=13.5, fontweight="bold", va="center")
    steps = [("NL prompt", "User intent"), ("Plan", "JSON DAG"), ("Execute", "DAG parallel"), ("Recover", "LLM loop"), ("Score", "Deterministic")]
    w, h, y, x0, gap = 0.142, 0.078, 0.160, 0.055, 0.0487
    xs = [x0 + i * (w + gap) for i in range(len(steps))]
    for x, (t, s) in zip(xs, steps): chip(ax, x, y, w, h, t, s)
    for a, b in zip(xs[:-1], xs[1:]):
        ax.add_patch(FancyArrowPatch((a + w + 0.006, y + h / 2), (b - 0.006, y + h / 2), arrowstyle="-|>", mutation_scale=13, color="#b9b5ad", lw=1.6))
    xe, xr = xs[2] + w / 2, xs[3] + w / 2
    ax.plot([xr, xr, xe], [y - 0.004, y - 0.030, y - 0.030], ls=(0, (3, 3)), color="#b9b5ad", lw=1.5)
    ax.add_patch(FancyArrowPatch((xe, y - 0.030), (xe, y - 0.002), arrowstyle="-|>", mutation_scale=12, color="#b9b5ad", lw=1.5, ls=(0, (3, 3))))
    ax.text((xe + xr) / 2, y - 0.048, "Up to 3 retries", ha="center", va="center", fontsize=11, color=INK)
    ax.text(0.5, 0.055, "Provider-agnostic (OpenAI, Anthropic, Google); executor backends with checkpoint smart-resume", ha="center", va="center", fontsize=11, color=INK)
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf", "svg"): fig.savefig(OUT / f"Figure_1.{ext}", dpi=300)
    print("wrote", OUT / "Figure_1.png")


if __name__ == "__main__":
    main()
