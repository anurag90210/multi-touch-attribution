"""The two charts used in the README and the notebook. Called by run_analysis.py."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

IMAGES = Path(__file__).parent / "images"
BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#b8b8b8", "#191919", "#666666"
NOT_MODELS = ["TRUE", "calibrated", "platform_claims"]


def _style(ax, title, subtitle):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=30)
    ax.text(0, 1.035, subtitle, transform=ax.transAxes, fontsize=10, color=MUTED)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#d0d0d0")
    ax.tick_params(length=0, colors=INK); ax.set_axisbelow(True)


def models_vs_truth(r):
    """Every model's credit per channel, next to the calibrated estimate and the true effect."""
    ev = r["evaluation"].sort_values("TRUE", ascending=False)
    models = ev.drop(columns=NOT_MODELS)
    y = np.arange(len(ev))[::-1]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.hlines(y, models.min(axis=1), models.max(axis=1), color="#e4e4e4", lw=2, zorder=1)
    for i, m in enumerate(models):
        ax.scatter(models[m], y, color=GREY, s=36, zorder=2, label=f"{models.shape[1]} attribution models" if i == 0 else None)
    ax.scatter(ev.calibrated, y, facecolors="none", edgecolors=ORANGE, linewidths=2.2, s=170, zorder=4, label="Calibrated with lift tests")
    ax.scatter(ev["TRUE"], y, color=BLUE, edgecolors="white", linewidths=1.5, s=90, zorder=3, label="True effect")
    ax.set_yticks(y, [c.replace("_", " ") + ("" if c in r["lift"].index else " *") for c in ev.index])
    ax.set_xlabel("orders credited to the channel        * no lift test, so calibration uses an average multiplier", color=MUTED)
    ax.grid(axis="x", color="#eeeeee")
    _style(ax, "Every model over-credits brand search", "Orders credited per channel, against the known true effect in the simulation")
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1, .6))
    fig.tight_layout()
    return fig


def error_by_method(r):
    """Total distance from the truth, summed over the paid and owned channels."""
    s = r["score"].total_error_orders.sort_values(ascending=False)
    names = {"platform_claims": "ad platforms' own claims", "calibrated": "calibrated with lift tests"}
    fig, ax = plt.subplots(figsize=(10, 5.4))
    bars = ax.barh([names.get(i, i.replace("_", " ")) for i in s.index], s,
                   color=[ORANGE if i == "calibrated" else GREY for i in s.index], height=.62)
    ax.bar_label(bars, fmt="{:,.0f}", padding=5, color=INK, fontsize=10)
    ax.set_xticks([])
    _style(ax, "Calibrating with lift tests cuts the error sharply", "Total error in orders across 8 marketing channels (lower is better)")
    ax.spines["bottom"].set_visible(False)
    fig.tight_layout()
    return fig


def save_all(r):
    IMAGES.mkdir(exist_ok=True)
    for name, make in (("models_vs_truth", models_vs_truth), ("error_by_method", error_by_method)):
        fig = make(r); fig.savefig(IMAGES / f"{name}.png", dpi=160, facecolor="white"); plt.close(fig)
