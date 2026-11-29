"""Map of the 24 Mental Moves of README.md, drawn from engthink.constants_benchmarks.MENTAL_MOVES_DB.

One tile per move: its number, its name, the lecture that introduces it and the function that
implements it. The colour of a tile is the part of the course.

Run from the repository root:  python scripts/make_readme_map.py   (writes docs/images/mental_moves.png)
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engthink.constants_benchmarks import MENTAL_MOVES_DB  # noqa: E402
from engthink.plotting import PALETTE, use_style  # noqa: E402

PARTS = {
    "I": ("Representation", PALETTE["blue"]),
    "II": ("Complexity and space", PALETTE["teal"]),
    "III": ("Optimality and search", PALETTE["orange"]),
    "IV": ("Reduction and information", PALETTE["purple"]),
    "V": ("Emergence and verification", PALETTE["red"]),
}
N_COLS, TILE_W, TILE_H, GAP = 4, 3.0, 1.18, 0.14


def make_map() -> Path:
    """Draw the 4 x 6 grid of tiles and write docs/images/mental_moves.png."""
    use_style()
    n_rows = -(-len(MENTAL_MOVES_DB) // N_COLS)
    width = N_COLS * TILE_W + (N_COLS - 1) * GAP
    height = n_rows * TILE_H + (n_rows - 1) * GAP
    fig = plt.figure(figsize=(width, height + 0.55), layout="none")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(-0.06, width + 0.06)
    ax.set_ylim(-0.55, height + 0.06)
    ax.axis("off")

    for k, move in enumerate(MENTAL_MOVES_DB):
        row, col = divmod(k, N_COLS)
        x0 = col * (TILE_W + GAP)
        y0 = height - (row + 1) * TILE_H - row * GAP
        colour = PARTS[move["part"]][1]
        ax.add_patch(FancyBboxPatch((x0, y0), TILE_W, TILE_H, boxstyle="round,pad=0,rounding_size=0.07",
                                    facecolor=colour, alpha=0.10, edgecolor="none"))
        ax.add_patch(FancyBboxPatch((x0, y0), TILE_W, TILE_H, boxstyle="round,pad=0,rounding_size=0.07",
                                    facecolor="none", edgecolor=colour, linewidth=1.1))
        ax.add_patch(Rectangle((x0 + 0.02, y0 + 0.10), 0.07, TILE_H - 0.20, facecolor=colour, edgecolor="none"))
        ax.text(x0 + 0.20, y0 + TILE_H - 0.17, f"{move['id']:02d}", fontsize=17, fontweight="bold",
                color=colour, va="top", ha="left")
        ax.text(x0 + 0.72, y0 + TILE_H - 0.17, "\n".join(textwrap.wrap(move["name"], 27)), fontsize=9.6,
                color="#1F2933", va="top", ha="left", linespacing=1.25)
        ax.text(x0 + 0.20, y0 + 0.13, f"Lecture {int(move['lecture'])}", fontsize=7.6, color=colour,
                va="bottom", ha="left", fontweight="bold")
        ax.text(x0 + TILE_W - 0.12, y0 + 0.13, move["module_fn"].split(".")[-1] + "()", fontsize=7.0,
                color="#52606D", va="bottom", ha="right", family="monospace")

    x = 0.0
    for part, (name, colour) in PARTS.items():
        ax.add_patch(Rectangle((x, -0.40), 0.22, 0.16, facecolor=colour, edgecolor="none"))
        label = ax.text(x + 0.30, -0.32, f"Part {part}  {name}", fontsize=9.0, color="#1F2933", va="center", ha="left")
        fig.canvas.draw()
        x = label.get_window_extent().transformed(ax.transData.inverted()).x1 + 0.38

    out = ROOT / "docs" / "images" / "mental_moves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(f"wrote {make_map().relative_to(ROOT)}")
