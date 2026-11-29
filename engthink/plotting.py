"""A single plotting style for all notebooks: boxed axes, inward ticks.

Matplotlib is imported here only, so the rest of the package needs NumPy alone."""

from __future__ import annotations

import re

import matplotlib as mpl

__all__ = ["PALETTE", "use_style", "panel_label", "label_panels", "log_ticks"]

#: The colours of the figures. The first six form the default colour cycle.
PALETTE = {
    "blue": "#2166AC",
    "red": "#C0392B",
    "green": "#2E8B57",
    "orange": "#E08214",
    "purple": "#7B4FA3",
    "teal": "#0F766E",
    "gold": "#F2C744",
    "grey": "#6B7280",
}


def use_style():
    """Apply the repository's Matplotlib style.

    Besides the rcParams, the one-letter colours of format strings such as ``"r-s"`` and ``"b-o"``
    are mapped onto ``PALETTE`` for this session, so that every figure uses the same colours.
    """
    from cycler import cycler

    named = mpl.colors.get_named_colors_mapping()
    named.update({"b": PALETTE["blue"], "r": PALETTE["red"], "g": PALETTE["green"],
                  "m": PALETTE["purple"], "c": PALETTE["teal"], "y": PALETTE["gold"]})
    mpl.colors.colorConverter.cache.clear()
    mpl.rcParams.update(
        {
            "axes.prop_cycle": cycler(color=[PALETTE[k] for k in ("blue", "red", "green", "orange", "purple", "teal")]),
            "axes.titlepad": 8.0,
            "legend.handlelength": 1.8,
            "image.interpolation": "nearest",
            "figure.dpi": 110,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 11,
            "legend.fontsize": 9.5,
            "legend.frameon": False,
            "axes.linewidth": 1.0,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.grid": False,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "lines.linewidth": 1.6,
            "lines.markersize": 5.5,
            "errorbar.capsize": 2.5,
            "mathtext.fontset": "cm",
            "figure.constrained_layout.use": True,
        }
    )


def panel_label(ax, text, x=0.03, y=0.95, **kwargs):
    """Write a panel label such as ``(a)`` inside the top-left corner.

    Other keyword arguments (``color``, for example) are passed to ``ax.text``.
    """
    ax.text(x, y, text, transform=ax.transAxes, ha="left", va="top",
            fontweight="bold", **kwargs)


def label_panels(fig):
    """Prefix the titles of the panels of a figure with (a), (b), ... (colour bars are skipped)."""
    axes = []
    for ax in fig.axes:        # skip colour bars and twin axes
        same_place = any(ax.get_position().bounds == other.get_position().bounds for other in axes)
        if ax.get_label() != "<colorbar>" and not same_place:
            axes.append(ax)
    if len(axes) < 2:
        return
    for letter, ax in zip("abcdef", axes):
        title = ax.get_title()
        if not re.match(r"\([a-f]\) ", title):
            ax.set_title(f"({letter}) {title}".rstrip())


def log_ticks(ax, axis, ticks):
    """Label a logarithmic axis that spans few decades with plain numbers at the given ticks.

    ``axis`` is ``"x"`` or ``"y"``; the minor ticks stay but carry no labels.
    """
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_locator(FixedLocator(ticks))
    target.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:g}"))
    target.set_minor_formatter(NullFormatter())
