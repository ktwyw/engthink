"""Animation of README.md: A* against Dijkstra on the synthetic terrain, and simulated annealing of a tour.

Left: the cells expanded by Dijkstra (grey) and by A* (blue) after the same number of steps, on the
terrain of Lecture 9, and the shortest path at the end. Right: the best tour found so far by 2-opt
simulated annealing through 44 synthetic stations, as the temperature falls (Lecture 16).

Run from the repository root:  python scripts/make_readme_animation.py   (writes docs/images/search_and_annealing.gif)
"""

from __future__ import annotations

import io
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engthink import constants_benchmarks, greedy_heuristic_search  # noqa: E402
from engthink.plotting import use_style  # noqa: E402

IMG_DIR = ROOT / "docs" / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)
use_style()


def make_hero_gif() -> None:
    """Render the 36 frames and write docs/images/search_and_annealing.gif."""
    ter = constants_benchmarks.make_topographic_terrain(56, 56, seed=42)
    elev = ter["elevation_m"]
    cgrid = ter["cost_grid"]
    start, goal = (5, 5), (50, 50)
    dijk = greedy_heuristic_search.grid_shortest_path_search(cgrid, start, goal, method="dijkstra")
    astar = greedy_heuristic_search.grid_shortest_path_search(cgrid, start, goal, method="astar", heuristic_weight=1.0)

    # Pre-record 36 progressive Simulated Annealing tour snapshots on a 44-station field network:
    pts = constants_benchmarks.make_sensor_station_coords(44, seed=18)
    n_pts = pts.shape[0]
    rng = np.random.default_rng(18)
    tour = rng.permutation(n_pts)

    def _tlen(tr: np.ndarray) -> float:
        ord_p = pts[tr]
        d = np.roll(ord_p, -1, axis=0) - ord_p
        return float(np.sum(np.hypot(d[:, 0], d[:, 1])))

    cur_l = _tlen(tour)
    best_tour = tour.copy()
    best_l = cur_l
    n_sa_tot = 7200
    t_init, t_final = 24.0, 0.005
    alpha = (t_final / t_init) ** (1.0 / (n_sa_tot - 1))
    temp = t_init

    # Capture non-linearly spaced step indices so early rapid untangling and late polishing are both smooth:
    n_frames = 36
    capture_steps = np.unique(np.round(np.linspace(0.0, 1.0, n_frames) ** 1.7 * (n_sa_tot - 1)).astype(int))
    while capture_steps.size < n_frames:
        capture_steps = np.append(capture_steps, n_sa_tot - 1)

    sa_frames: list[tuple[int, float, float, np.ndarray]] = []
    cap_ptr = 0
    for step in range(n_sa_tot):
        while cap_ptr < n_frames and step == int(capture_steps[cap_ptr]):
            sa_frames.append((step, temp, best_l, best_tour.copy()))
            cap_ptr += 1
        i = int(rng.integers(0, n_pts - 1))
        j = int(rng.integers(i + 1, n_pts))
        if not (i == 0 and j == n_pts - 1):
            a, b = tour[i - 1], tour[i]
            c, d = tour[j], tour[(j + 1) % n_pts]
            old_e = math.hypot(pts[a, 0] - pts[b, 0], pts[a, 1] - pts[b, 1]) + math.hypot(
                pts[c, 0] - pts[d, 0], pts[c, 1] - pts[d, 1]
            )
            new_e = math.hypot(pts[a, 0] - pts[c, 0], pts[a, 1] - pts[c, 1]) + math.hypot(
                pts[b, 0] - pts[d, 0], pts[b, 1] - pts[d, 1]
            )
            dl = new_e - old_e
            if dl <= 0.0 or rng.random() < math.exp(-dl / temp):
                tour[i : j + 1] = tour[i : j + 1][::-1]
                cur_l += dl
                if cur_l < best_l - 1e-12:
                    best_l = cur_l
                    best_tour = tour.copy()
        temp *= alpha

    n_a_tot = astar["nodes_expanded"]
    n_d_tot = dijk["nodes_expanded"]
    vo_a = astar["visited_order"]
    vo_d = dijk["visited_order"]
    path_rc = np.array(astar["path"])

    frames_pil: list[Image.Image] = []
    for f_idx in range(n_frames):
        frac = (f_idx + 1) / float(n_frames)
        step_budget = int(round(frac * n_a_tot))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 5.2), dpi=80)

        ax1.contourf(elev, levels=14, cmap="terrain", alpha=0.42)
        d_mask = (vo_d >= 0) & (vo_d < step_budget)
        a_mask = (vo_a >= 0) & (vo_a < step_budget)
        dr_y, dr_x = np.nonzero(d_mask)
        ar_y, ar_x = np.nonzero(a_mask)
        ax1.scatter(dr_x, dr_y, s=7, color="#64748b", alpha=0.45, label="Dijkstra")
        ax1.scatter(ar_x, ar_y, s=8, color="#2166AC", alpha=0.75, label="A*")
        if f_idx >= n_frames - 6:
            ax1.plot(path_rc[:, 1], path_rc[:, 0], color="#C0392B", lw=2.8, label="Shortest path")
        ax1.scatter([start[1]], [start[0]], color="#2E8B57", s=65, zorder=6, edgecolors="black")
        ax1.scatter([goal[1]], [goal[0]], color="#C0392B", s=75, marker="*", zorder=6, edgecolors="black")
        ax1.set_xlim(0, 55)
        ax1.set_ylim(0, 55)
        ax1.set_xlabel("Column")
        ax1.set_ylabel("Row")
        ax1.set_title(f"(a) Cells expanded by Dijkstra and A* ({n_d_tot} and {n_a_tot} in all)")
        ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8.2)
        
        _, t_cur, l_cur, tr_cur = sa_frames[f_idx]
        loop_pts = np.vstack([pts[tr_cur], pts[tr_cur[0]]])
        ax2.plot(loop_pts[:, 0], loop_pts[:, 1], color="#0f766e", lw=2.0, alpha=0.90, label=f"Best tour so far, {l_cur:.0f} km")
        ax2.scatter(pts[:, 0], pts[:, 1], color="#C0392B", s=28, zorder=5, label="44 stations")
        ax2.set_xlim(0.0, 100.0)
        ax2.set_ylim(0.0, 106.0)
        ax2.set_xlabel("East $x$ [km]")
        ax2.set_ylabel("North $y$ [km]")
        ax2.set_title(f"(b) Simulated annealing of a tour, $T = {t_cur:.3f}$")
        ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8.4)


        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=80)
        plt.close(fig)
        buf.seek(0)
        frames_pil.append(Image.open(buf).convert("RGB").quantize(colors=64, dither=Image.Dither.NONE))

    durations = [105] * len(frames_pil)
    durations[-1] = 950
    frames_pil[0].save(
        IMG_DIR / "search_and_annealing.gif",
        save_all=True,
        append_images=frames_pil[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


if __name__ == "__main__":
    make_hero_gif()
    print(f"wrote {IMG_DIR / 'search_and_annealing.gif'}")
