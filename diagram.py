"""Diagram of the circuit each architecture uses, checked against the data.

The layout is drawn by hand, but every element states the evidence it rests
on, and the figure is only drawn if all of it holds in the seeds it names:

  arrow   information moves from one position to another in that layer
          (patching recovery, attention pattern, recall with the layer skipped)
  loop    the layer works on a position using that position itself
          (attention onto itself)
  note    "not needed" = recall stays at 100% (>= 99.5%) with the whole layer skipped

Evidence comes from results/<seed>/circuit_<arch>.json (circuit_check.py)
and results/<seed>/analysis_<arch>.json (pathway ablations).

    python diagram.py --results_dir results     → figures/figure_circuits.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from circuit_check import max_patch
from figures import AXIS, INK, INK_2, MUTED, SLOTS, SURFACE, _save

PREV = SLOTS[1]        # previous-token step: "the token before me was A"
INDUCTION = SLOTS[0]   # look up the token after A, copy it to the end
STATE = SLOTS[2]       # carried forward in the SSM state
LOOP = INK_2           # works on its own position

SEEDS = (42, 43, 44)
X = {"A1": 1.0, "B": 2.0, "dots": 3.5, "A2": 5.0}
TOKENS = [("A1", "A₁"), ("B", "B"), ("dots", "…"), ("A2", "A₂")]
ROW_Y = [0.0, 1.0, 2.0, 3.0]
TOKEN_Y = -0.85

# ── Claims ──────────────────────────────────────────────────────────────────
# ("skip", layer, op, value)                     recall with that layer skipped
# ("patch", corruption, layer, comp, positions, op, value)   max recovery
# ("attn", layer, from, to, op, value)           max over heads, mean weight
# ("pathway", layers, condition, op, value)      recall, analysis_<arch>.json
# Each element: kind, layer, ..., label, claims, seeds the claims must hold in.
ALL = SEEDS

CIRCUITS = {
    "hybrid_ma": {
        "title": "MAMA  (hybrid, Mamba first)",
        "layers": ["Mamba", "attn", "Mamba", "attn"],
        "elements": [
            ("arrow", 0, "A1", "B", PREV, "conv: previous token", ALL, [
                ("patch", "A", 0, "resid", {"B"}, ">=", 0.9),
                ("pathway", [0], "no_conv", "<=", 0.05),
                ("pathway", [0], "no_memory", ">=", 0.99),
                ("skip", 0, "<=", 0.05)]),
            ("arrow", 1, "B", "A2", INDUCTION, "looks up B, copies it", ALL, [
                ("patch", "A", 1, "K", {"B"}, ">=", 0.9),
                ("patch", "B", 1, "V", {"B"}, ">=", 0.9),
                ("attn", 1, "A2", "B", ">=", 0.9),
                ("skip", 1, "<=", 0.05)]),
            ("note", 2, "not needed", ALL, [("skip", 2, ">=", 0.995)]),
            ("loop", 3, ["A2"], "looks at A₂ itself: strengthens\nthe answer, not needed", ALL, [
                ("attn", 3, "A2", "A2", ">=", 0.8),
                ("patch", "A", 3, "attn_out", {"A2"}, ">=", 0.25),
                ("skip", 3, ">=", 0.995)]),
        ],
        "footnote": "Same in all three seeds.",
    },
    "hybrid_am": {
        "title": "AMAM  (hybrid, attention first)",
        "layers": ["attn", "Mamba", "attn", "Mamba"],
        "elements": [
            ("loop", 0, ["A1", "B"], "works on A₁ and B where\nthey are; needed", ALL, [
                ("patch", "A", 0, "V", {"A1"}, ">=", 0.9),
                ("patch", "B", 0, "attn_out", {"B"}, ">=", 0.9),
                ("skip", 0, "<=", 0.05)]),
            ("arrow", 1, "A1", "B", PREV, "conv: previous token", ALL, [
                ("patch", "A", 1, "resid", {"B"}, ">=", 0.9),
                ("pathway", [1], "no_conv", "<=", 0.35),
                ("pathway", [1], "no_memory", ">=", 0.99)]),
            ("arrow", 2, "B", "A2", INDUCTION, "looks up B, copies it", ALL, [
                ("patch", "A", 2, "K", {"B"}, ">=", 0.9),
                ("patch", "B", 2, "V", {"B"}, ">=", 0.9),
                ("attn", 2, "A2", "B", ">=", 0.9),
                ("skip", 2, "<=", 0.05)]),
            ("note", 3, "not needed", ALL, [("skip", 3, ">=", 0.995)]),
            ("check", (42, 44), [("patch", "A", 0, "attn_out", {"A1"}, ">=", 0.75)]),
            ("check", (43,), [("patch", "A", 0, "attn_out", {"B"}, ">=", 0.5),
                              ("skip", 1, ">=", 0.85)]),
        ],
        "footnote": "Seed 43: L0 already moves most of A₁ to B;\n"
                    "skipping L1 there still leaves 91% recall.",
    },
    "attn": {
        "title": "AAAA  (pure attention)",
        "layers": ["attn", "attn", "attn", "attn"],
        "elements": [
            ("arrow", 0, "A1", "B", PREV, "previous-token head", (42, 43), [
                ("patch", "A", 0, "attn_out", {"B"}, ">=", 0.9),
                ("attn", 0, "B", "A1", ">=", 0.5)]),
            ("arrow", 1, "B", "A2", INDUCTION, "looks up B, copies it", (42, 43), [
                ("patch", "A", 1, "K", {"B"}, ">=", 0.9),
                ("patch", "B", 1, "V", {"B"}, ">=", 0.9),
                ("attn", 1, "A2", "B", ">=", 0.9)]),
            ("check", ALL, [("skip", 0, "<=", 0.05), ("skip", 1, "<=", 0.05)]),
            ("check", (44,), [("patch", "A", 0, "attn_out", {"B+1"}, ">=", 0.9),
                              ("attn", 0, "B+1", "A1", ">=", 0.5),
                              ("attn", 0, "B+1", "B", ">=", 0.3),
                              ("patch", "A", 1, "K", {"B+1"}, ">=", 0.9),
                              ("attn", 1, "A2", "B+1", ">=", 0.9)]),
            ("loop", 2, ["A2"], "looks at A₂ itself: strengthens\nthe answer, not needed", ALL, [
                ("attn", 2, "A2", "A2", ">=", 0.9),
                ("patch", "A", 2, "attn_out", {"A2"}, ">=", 0.25),
                ("skip", 2, ">=", 0.995)]),
            ("note", 3, "not needed", ALL, [("skip", 3, ">=", 0.995)]),
        ],
        "footnote": "Drawn for seeds 42 and 43. Seed 44 works one position\n"
                    "later: L0 gathers A₁ and B at B+1, and L1 looks up B+1.",
    },
    "mamba": {
        "title": "MMMM  (pure Mamba)",
        "layers": ["Mamba", "Mamba", "Mamba", "Mamba"],
        "elements": [
            ("note", 0, "needed, but its state carries nothing to A₂", ALL, [
                ("skip", 0, "<=", 0.05),
                ("patch", "A", 0, "h", None, "<=", 0.05),
                ("patch", "B", 0, "h", None, "<=", 0.05)]),
            ("note", 1, "helps: skipping it leaves 46–64%", (43, 44), [
                ("skip", 1, ">=", 0.4), ("skip", 1, "<=", 0.7)]),
            ("note", 2, "helps: skipping it leaves 43–86%", (43, 44), [
                ("skip", 2, ">=", 0.4), ("skip", 2, "<=", 0.9)]),
            ("state", 3, "B", "A2",
             "state stores the pair A → B and carries it to A₂", (43, 44), [
                ("patch", "A", 3, "h", None, ">=", 0.5),
                ("patch", "B", 3, "h", None, ">=", 0.5),
                ("skip", 3, "<=", 0.1),
                ("pathway", [0, 1, 2, 3], "no_memory", "<=", 0.05)]),
            ("check", (42,), [("patch", "A", 1, "h", None, ">=", 0.5),
                              ("patch", "B", 1, "h", None, ">=", 0.5),
                              ("skip", 1, "<=", 0.1)]),
        ],
        "footnote": "Drawn for seeds 43 and 44. In seed 42 the pair\n"
                    "is carried by L1's state instead.",
    },
}

ORDER = ["hybrid_ma", "hybrid_am", "attn", "mamba"]


# ── Checking ────────────────────────────────────────────────────────────────

def _value(claim: tuple, ev: dict, analysis: dict | None) -> float:
    kind = claim[0]
    if kind == "skip":
        return ev["skip_accuracy"][claim[1]]
    if kind == "patch":
        _, corr, layer, comp, positions = claim[:5]
        return max_patch(ev, corr, layer, comp, positions)
    if kind == "attn":
        _, layer, src, dst = claim[:4]
        return ev["attention"][str(layer)][src][dst]
    if kind == "pathway":
        _, layers, cond = claim[:3]
        rows = [r for r in (analysis or {}).get("pathway", [])
                if r["layers"] == layers and r["condition"] == cond]
        if not rows:
            raise KeyError(f"no pathway result for layers {layers}, {cond}")
        return rows[0]["accuracy"]
    raise ValueError(kind)


def _holds(value: float, op: str, bound: float) -> bool:
    return value >= bound if op == ">=" else value <= bound


def check_claims(results_dir: str | Path) -> list[str]:
    """Every claim in CIRCUITS against the results; returns the failures."""
    rdir = Path(results_dir)
    failures = []
    for arch in ORDER:
        for el in CIRCUITS[arch]["elements"]:
            seeds, claims = el[-2], el[-1]
            for seed in seeds:
                ev_path = rdir / f"s{seed}" / f"circuit_{arch}.json"
                an_path = rdir / f"s{seed}" / f"analysis_{arch}.json"
                if not ev_path.exists():
                    failures.append(f"{arch} s{seed}: {ev_path} missing")
                    continue
                ev = json.loads(ev_path.read_text())
                analysis = json.loads(an_path.read_text()) if an_path.exists() else None
                for claim in claims:
                    v = _value(claim, ev, analysis)
                    ok = _holds(v, claim[-2], claim[-1])
                    line = (f"{'ok  ' if ok else 'FAIL'} {arch:9s} s{seed} "
                            f"{claim[:-2]} = {v:.3f} (need {claim[-2]} {claim[-1]})")
                    print(line)
                    if not ok:
                        failures.append(line)
    return failures


# ── Drawing ─────────────────────────────────────────────────────────────────

def _draw_panel(ax: plt.Axes, spec: dict) -> None:
    ax.set_xlim(-0.9, 6.0)
    ax.set_ylim(-1.75, 4.25)
    ax.axis("off")
    ax.set_title(spec["title"], loc="left", fontsize=10.5, fontweight="bold")

    for li, ltype in enumerate(spec["layers"]):
        y = ROW_Y[li]
        ax.plot([0.55, 5.45], [y, y], color=AXIS, lw=0.8, zorder=0)
        ax.text(0.4, y, f"L{li} {ltype}", ha="right", va="center",
                fontsize=9, color=INK_2)

    for key, label in TOKENS:
        if key == "dots":
            ax.text(X[key], TOKEN_Y, label, ha="center", va="center",
                    fontsize=12, color=MUTED)
            continue
        ax.add_patch(FancyBboxPatch((X[key] - 0.28, TOKEN_Y - 0.25), 0.56, 0.5,
                                    boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=SURFACE, ec=INK_2, lw=1.0))
        ax.text(X[key], TOKEN_Y, label, ha="center", va="center",
                fontsize=11, color=INK)
    ax.text(X["A2"], 4.0, "predicts B", ha="center", va="center",
            fontsize=9.5, color=INK, fontweight="bold")
    ax.annotate("", xy=(X["A2"], 3.85), xytext=(X["A2"], 3.5),
                arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1.0))

    for el in spec["elements"]:
        kind = el[0]
        if kind == "check":
            continue
        y = ROW_Y[el[1]]
        if kind == "note":
            ax.text(3.0, y + 0.12, el[2], ha="center", va="bottom",
                    fontsize=8.5, color=MUTED, style="italic")
        elif kind == "loop":
            for pos in el[2]:
                ax.add_patch(FancyArrowPatch(
                    (X[pos] - 0.13, y + 0.02), (X[pos] + 0.13, y + 0.02),
                    connectionstyle="arc3,rad=-1.6", arrowstyle="-|>",
                    mutation_scale=10, color=LOOP, lw=1.4, zorder=3))
            right = max(X[p] for p in el[2])
            to_left = right > 4
            ax.text(right - 0.35 if to_left else right + 0.35, y + 0.08, el[3],
                    ha="right" if to_left else "left", va="bottom",
                    fontsize=8.5, color=INK)
        elif kind == "state":
            _, _, src, dst, label = el[:5]
            ax.annotate("", xy=(X[dst] - 0.05, y), xytext=(X[src], y),
                        arrowprops=dict(arrowstyle="-|>", color=STATE, lw=3.2,
                                        mutation_scale=16))
            ax.text((X[src] + X[dst]) / 2, y + 0.14, label, ha="center",
                    va="bottom", fontsize=8.5, color=INK)
        elif kind == "arrow":
            _, _, src, dst, colour, label = el[:6]
            short = abs(X[dst] - X[src]) < 1.5
            ax.add_patch(FancyArrowPatch(
                (X[src], y - 0.02), (X[dst], y - 0.02),
                connectionstyle=f"arc3,rad={-0.55 if short else -0.28}",
                arrowstyle="-|>", mutation_scale=13, color=colour, lw=2.4,
                zorder=3))
            if short:
                ax.text(X[dst] + 0.2, y + 0.2, label, ha="left", va="bottom",
                        fontsize=8.5, color=INK)
            else:
                ax.text((X[src] + X[dst]) / 2, y + 0.5, label, ha="center",
                        va="bottom", fontsize=8.5, color=INK)

    ax.text(-0.85, -1.45, spec["footnote"], ha="left", va="top",
            fontsize=8, color=INK_2)


def plot_circuits(save_path: str | None = None) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.8), constrained_layout=True)
    for ax, arch in zip(axes.flat, ORDER):
        _draw_panel(ax, CIRCUITS[arch])
    handles = [
        plt.Line2D([], [], color=PREV, lw=2.4, label="previous-token step"),
        plt.Line2D([], [], color=INDUCTION, lw=2.4, label="induction: look up and copy"),
        plt.Line2D([], [], color=STATE, lw=3.2, label="carried in the SSM state"),
        plt.Line2D([], [], color=LOOP, lw=1.4, marker=r"$\circlearrowright$", ms=11,
                   ls="", label="works on its own position"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.045))
    fig.text(0.5, -0.07, "“Not needed”: recall stays at 100% with the whole layer "
             "skipped. Every arrow, loop and note is checked against the results "
             "by diagram.py.", ha="center", va="top", fontsize=8.5, color=INK_2)
    fig.suptitle("Which layer moves which token: the circuit in each architecture",
                 fontweight="bold", x=0.01, ha="left")
    _save(fig, save_path)
    return fig


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--out", default="figures/figure_circuits.png")
    args = parser.parse_args()
    failures = check_claims(args.results_dir)
    if failures:
        print(f"\n{len(failures)} claim(s) do not hold — figure not drawn:")
        print("\n".join(failures))
        sys.exit(1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plot_circuits(args.out)
    print(f"\nAll claims hold. Saved {args.out}")
