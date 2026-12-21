"""One look for every study figure.

Colours are a fixed, colour-blind-checked order. A series keeps its colour in
every panel, and ordered series use one hue from light to dark.
"""

from typing import List, Optional, Sequence, Tuple

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
CATEGORICAL = [BLUE, ORANGE, AQUA, YELLOW]
_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0b2f61"]


def ordered(count: int) -> List[str]:
    """Colours for ``count`` ordered series, light to dark."""
    if count == 1:
        return [BLUE]
    if count > len(_RAMP):  # blend, for studies run with more settings than ours
        from matplotlib.colors import LinearSegmentedColormap, to_hex

        ramp = LinearSegmentedColormap.from_list("ordered", _RAMP)
        return [to_hex(ramp(i / (count - 1))) for i in range(count)]
    last = len(_RAMP) - 1
    return [_RAMP[round(i * last / (count - 1))] for i in range(count)]


def sequential():
    """Return the colour map for a magnitude from 0 to 1."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("npdl", ["#eef5fd", BLUE, "#0b2f61"])


def panels(count: int, title: str, height: float = 4.0, width: float = 4.6) -> Tuple:
    """Create a titled row of panels."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(
        1, count, figsize=(width * count, height), layout="constrained", squeeze=False
    )
    figure.suptitle(title, x=0.01, ha="left", fontsize=13, weight="bold", color=INK)
    return figure, list(axes[0])


def dress(
    axis,
    title: str,
    x: str,
    y: str,
    legend: Optional[str] = None,
    share: bool = False,
    where: str = "best",
):
    """Apply titles, quiet grid and axes, and a legend when there is a choice."""
    axis.set_title(title, loc="left", fontsize=10.5, color=INK)
    axis.set_xlabel(x, color=MUTED, fontsize=9.5)
    axis.set_ylabel(y, color=MUTED, fontsize=9.5)
    axis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, labelsize=9, length=0)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(AXIS)
    if share:
        axis.set_ylim(-0.02, 1.02)
    if legend is not None:
        box = axis.legend(
            title=legend, frameon=False, fontsize=8.5, title_fontsize=8.5, loc=where
        )
        box.get_title().set_color(MUTED)
        for text in box.get_texts():
            text.set_color(INK)


def heat(axis, values, xs: Sequence, ys: Sequence, high: float = 1.0):
    """Draw a labelled matrix of magnitudes; return the image."""
    image = axis.imshow(
        values, cmap=sequential(), vmin=0, vmax=high, origin="lower", aspect="auto"
    )
    axis.set_xticks(range(len(xs)), [f"{x:g}" for x in xs])
    axis.set_yticks(range(len(ys)), [f"{y:g}" for y in ys])
    return image
