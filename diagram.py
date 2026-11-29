"""Hand-drawn summary of the circuit each architecture uses.

This figure is not computed from data. It summarises the patching and
ablation results, which agree across seeds 42, 43 and 44 (see README):
which layer moves which token where. Redraw it by hand if those results
change.

    python diagram.py            → figures/figure_circuits.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from figures import AXIS, INK, INK_2, MUTED, SLOTS, SURFACE, _save

PREV = SLOTS[1]     # previous-token step: "the token before me was A"
INDUCTION = SLOTS[0]  # look up the token after A, copy it to the end
STATE = SLOTS[2]    # carried forward in the SSM state

X = {"A1": 1.0, "B": 2.0, "dots": 3.5, "A2": 5.0}
TOKENS = [("A1", "A₁"), ("B", "B"), ("dots", "…"), ("A2", "A₂")]

# Per architecture: layer types, then the arrows and notes for each layer.
#   arrow: (layer, src, dst, colour, style, label)   style: "solid" | "partial"
#   note : (layer, text) for layers the circuit does not need
CIRCUITS = {
    "MAMA  (hybrid, Mamba first)": {
        "layers": ["Mamba", "attn", "Mamba", "attn"],
        "arrows": [
            (0, "A1", "B", PREV, "solid", "conv: previous token"),
            (1, "B", "A2", INDUCTION, "solid", "look up B, copy it"),
            (3, "B", "A2", INDUCTION, "partial", "helps (up to 50%)"),
        ],
        "notes": [(2, "not needed")],
    },
    "AMAM  (hybrid, attention first)": {
        "layers": ["attn", "Mamba", "attn", "Mamba"],
        "arrows": [
            (0, "A1", "B", PREV, "partial", "partly, in 1 of 3 seeds"),
            (1, "A1", "B", PREV, "solid", "conv: previous token"),
            (2, "B", "A2", INDUCTION, "solid", "look up B, copy it"),
        ],
        "notes": [(3, "not needed")],
    },
    "AAAA  (pure attention)": {
        "layers": ["attn", "attn", "attn", "attn"],
        "arrows": [
            (0, "A1", "B", PREV, "solid", "previous-token head"),
            (1, "B", "A2", INDUCTION, "solid", "look up B, copy it"),
            (2, "B", "A2", INDUCTION, "partial", "helps (up to 50%)"),
        ],
        "notes": [(3, "not needed")],
    },
    "MMMM  (pure Mamba)": {
        "layers": ["Mamba", "Mamba", "Mamba", "Mamba"],
        "arrows": [
            (3, "A1", "A2", STATE, "state",
             "state stores the pair A → B and carries it\n(L3 in 2 seeds, L1 in 1)"),
        ],
        "notes": [(0, "each helps part of the way"), (1, "each helps part of the way"),
                  (2, "each helps part of the way")],
    },
}

ROW_Y = [0.0, 1.0, 2.0, 3.0]
TOKEN_Y = -0.85


def _draw_panel(ax: plt.Axes, title: str, spec: dict) -> None:
    ax.set_xlim(-0.9, 6.0)
    ax.set_ylim(-1.35, 4.15)
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold")

    # Layer rows, bottom (L0) to top (L3)
    for li, ltype in enumerate(spec["layers"]):
        y = ROW_Y[li]
        ax.plot([0.55, 5.45], [y, y], color=AXIS, lw=0.8, zorder=0)
        ax.text(0.4, y, f"L{li} {ltype}", ha="right", va="center",
                fontsize=9, color=INK_2)

    # Tokens along the bottom
    for key, label in TOKENS:
        if key == "dots":
            ax.text(X[key], TOKEN_Y, label, ha="center", va="center",
                    fontsize=12, color=MUTED)
            continue
        box = FancyBboxPatch((X[key] - 0.28, TOKEN_Y - 0.25), 0.56, 0.5,
                             boxstyle="round,pad=0.02,rounding_size=0.08",
                             fc=SURFACE, ec=INK_2, lw=1.0)
        ax.add_patch(box)
        ax.text(X[key], TOKEN_Y, label, ha="center", va="center",
                fontsize=11, color=INK)
    ax.text(X["A2"], 3.75, "predicts B", ha="center", va="center",
            fontsize=9.5, color=INK, fontweight="bold")
    ax.annotate("", xy=(X["A2"], 3.58), xytext=(X["A2"], 3.25),
                arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1.0))

    for li, text in spec["notes"]:
        ax.text(3.0, ROW_Y[li] + 0.12, text, ha="center", va="bottom",
                fontsize=8.5, color=MUTED, style="italic")

    for li, src, dst, colour, style, label in spec["arrows"]:
        y = ROW_Y[li]
        x0, x1 = X[src], X[dst]
        partial = style == "partial"
        if style == "state":
            # A straight band along the row: the state is passed step by step
            ax.annotate("", xy=(x1 - 0.05, y), xytext=(x0 + 0.05, y),
                        arrowprops=dict(arrowstyle="-|>", color=colour, lw=3.2,
                                        mutation_scale=16))
            ax.text((x0 + x1) / 2, y + 0.12, label, ha="center", va="bottom",
                    fontsize=8.5, color=INK)
            continue
        short = abs(x1 - x0) < 1.5
        arrow = FancyArrowPatch(
            (x0, y - 0.02), (x1, y - 0.02),
            connectionstyle=f"arc3,rad={-0.55 if short else -0.28}",
            arrowstyle="-|>", mutation_scale=13,
            color=colour, lw=1.2 if partial else 2.4,
            linestyle=(0, (3, 2)) if partial else "solid", zorder=3,
        )
        ax.add_patch(arrow)
        lx = (x0 + x1) / 2 if not short else x1 + 0.2
        ha = "center" if not short else "left"
        ly = y + (0.5 if not short else 0.2)
        ax.text(lx, ly, label, ha=ha, va="bottom", fontsize=8.5,
                color=INK_2 if partial else INK)


def plot_circuits(save_path: str | None = None) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.2), constrained_layout=True)
    for ax, (title, spec) in zip(axes.flat, CIRCUITS.items()):
        _draw_panel(ax, title, spec)
    handles = [
        plt.Line2D([], [], color=PREV, lw=2.4, label="previous-token step"),
        plt.Line2D([], [], color=INDUCTION, lw=2.4, label="induction: look up and copy"),
        plt.Line2D([], [], color=STATE, lw=3.2, label="carried in the SSM state"),
        plt.Line2D([], [], color=MUTED, lw=1.2, ls=(0, (3, 2)),
                   label="contributes part of the effect"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Which layer moves which token: the circuit in each architecture",
                 fontweight="bold", x=0.01, ha="left")
    _save(fig, save_path)
    return fig


if __name__ == "__main__":
    out = Path("figures")
    out.mkdir(exist_ok=True)
    plot_circuits(str(out / "figure_circuits.png"))
    print(f"Saved {out / 'figure_circuits.png'}")
