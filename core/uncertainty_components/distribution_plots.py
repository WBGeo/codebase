"""
Plots of the distributions chosen in an uncertainty setup: one row per varied input.

Every ``Distribution`` has its own plotting style in ``DISTRIBUTION_STYLES`` (a test
checks that none is missing, so a new distribution needs a style before it can be used):

- normal (point positions): density of the shift of one coordinate, in the unit of the
  input, with the 1 and 2 standard deviation ranges shaded; horizontal (X and Y, each) and
  vertical (Z) as separate curves when they differ;
- von Mises-Fisher (orientations): density of the angle between a perturbed and the
  original orientation, with the angle within which 95 % of them lie.

The plots show the assumptions of the setup, not the values drawn in the runs. They take
an ``EnsembleSetup``, so they work for a finished ensemble (``ensemble.run.setup``) and,
later, for the setup before any run.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from core.uncertainty_components.ensemble_types import EnsembleInput, EnsembleSetup
from core.uncertainty_components.perturbation import kappa_from_angle_95
from core.uncertainty_components.uncertainty_tags import Distribution, PositionCorrelation, PositionSpread, SourceKind

_HORIZONTAL_COLOR = "#0b4f8a"
_VERTICAL_COLOR = "#c1121f"
_ANGLE_COLOR = "#2a7f62"
#: Room above the highest curve for the legend.
_HEADROOM = 1.45


#: Where a varied value enters the workflow, in words (design plan 2.3b).
SOURCE_TEXT: Dict[SourceKind, str] = {
    SourceKind.PORT: "port of the workflow",
    SourceKind.SETTING: "setting of a component",
    SourceKind.OUTPUT: "output of a component without inputs",
}


def input_label(item: EnsembleInput) -> str:
    """Name of an input in the plots and the report, e.g. "structural_input.surface_points"."""
    return f"{item.input}.{item.path}"


def correlation_text(item: EnsembleInput) -> str:
    """How the shifts of the points of one table are related, in words."""
    spread = item.spread
    if isinstance(spread, PositionSpread) and spread.correlation is PositionCorrelation.PER_FORMATION:
        # fault input data keeps the fault name in its formation column: one shift per fault
        return "one shift per fault" if "fault" in item.path else "one shift per formation"
    return "every point on its own"


def vmf_angle_density(angle_degrees: np.ndarray, kappa: float) -> np.ndarray:
    """
    Density (per degree) of the angle between a von Mises-Fisher draw on the sphere and its
    mean direction: kappa / (1 - exp(-2 kappa)) * exp(kappa (cos t - 1)) * sin t, written so
    that it does not overflow for large kappa.
    """
    t = np.radians(angle_degrees)
    density = kappa / (1.0 - np.exp(-2.0 * kappa)) * np.exp(kappa * (np.cos(t) - 1.0)) * np.sin(t)
    return density * np.pi / 180.0


def vmf_angle_cdf(angle_degrees: np.ndarray, kappa: float) -> np.ndarray:
    """Share of the von Mises-Fisher draws within ``angle_degrees`` of the mean direction."""
    t = np.radians(angle_degrees)
    return (1.0 - np.exp(kappa * (np.cos(t) - 1.0))) / (1.0 - np.exp(-2.0 * kappa))


def _normal_density(x: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * (x / sigma) ** 2) / (sigma * np.sqrt(2.0 * np.pi))


def _normal_curves(item: EnsembleInput) -> List[Tuple[str, float, str]]:
    """(label, standard deviation, colour) of each curve; a standard deviation of 0 = fixed."""
    spread = item.spread
    if not isinstance(spread, PositionSpread):
        return [("X, Y and Z (each)", float(spread), _HORIZONTAL_COLOR)]
    if spread.horizontal == spread.vertical:
        return [("X, Y and Z (each)", spread.horizontal, _HORIZONTAL_COLOR)]
    return [("horizontal: X and Y (each)", spread.horizontal, _HORIZONTAL_COLOR),
            ("vertical: Z", spread.vertical, _VERTICAL_COLOR)]


def plot_normal(ax: plt.Axes, item: EnsembleInput) -> None:
    """Density of the shift per coordinate; 1 and 2 standard deviation ranges shaded."""
    unit = item.unit or "model units"
    curves = _normal_curves(item)
    largest = max(sigma for _, sigma, _ in curves)
    x = np.linspace(-4.0 * largest, 4.0 * largest, 801) if largest > 0 else np.linspace(-1.0, 1.0, 3)
    for label, sigma, color in curves:
        if sigma == 0:
            ax.axvline(0.0, color=color, linewidth=2, linestyle=":", label=f"{label}: fixed")
            continue
        y = _normal_density(x, sigma)
        ax.plot(x, y, color=color, linewidth=2, label=f"{label}: σ = {sigma:g} {unit}")
        for k, alpha in ((2, 0.12), (1, 0.22)):
            inside = np.abs(x) <= k * sigma
            ax.fill_between(x[inside], y[inside], color=color, alpha=alpha, linewidth=0)
    ax.set_xlim(x[0], x[-1])
    peak = max((_normal_density(0.0, sigma) for _, sigma, _ in curves if sigma > 0), default=1.0)
    ax.set_ylim(0, _HEADROOM * peak)
    ax.set_xlabel(f"shift of a coordinate ({unit})")
    ax.set_ylabel("density")
    ax.legend(loc="upper right", fontsize=9, frameon=False,
              title=f"normal distribution, {correlation_text(item)}; shaded: 68 % and 95 %",
              title_fontsize=9, alignment="right")


def plot_von_mises_fisher(ax: plt.Axes, item: EnsembleInput) -> None:
    """Density of the angle to the original orientation; the 95 % angle marked."""
    angle_95 = float(item.spread)
    kappa = kappa_from_angle_95(angle_95)
    t = np.linspace(0.0, min(90.0, 2.5 * angle_95), 801)
    y = vmf_angle_density(t, kappa)
    ax.plot(t, y, color=_ANGLE_COLOR, linewidth=2,
            label=f"95 % within {angle_95:g}° (κ = {kappa:.0f})")
    inside = t <= angle_95
    ax.fill_between(t[inside], y[inside], color=_ANGLE_COLOR, alpha=0.2, linewidth=0)
    ax.axvline(angle_95, color=_ANGLE_COLOR, linestyle="--", linewidth=1.2)
    ax.set_xlim(0.0, t[-1])
    ax.set_ylim(0, _HEADROOM * y.max())
    ax.set_xlabel("angle between perturbed and original orientation (degrees)")
    ax.set_ylabel("density (per degree)")
    ax.legend(loc="upper right", fontsize=9, frameon=False, title="von Mises-Fisher distribution",
              title_fontsize=9, alignment="right")


#: The plotting style of each distribution (every Distribution needs one).
DISTRIBUTION_STYLES: Dict[Distribution, Callable[[plt.Axes, EnsembleInput], None]] = {
    Distribution.NORMAL: plot_normal,
    Distribution.VON_MISES_FISHER: plot_von_mises_fisher,
}


def plot_input_distributions(setup: EnsembleSetup, show: bool = True,
                             row_height: float = 2.6) -> Tuple[plt.Figure, List[plt.Axes]]:
    """
    One row per varied input of the setup, each in the style of its distribution; the
    inputs kept fixed are listed below the plots.

    Args:
        setup: The uncertainty setup, e.g. ``ensemble.run.setup``.
        show: Show the figure.
        row_height: Height of one row in inches.

    Returns:
        The figure and its axes (one per varied input; one empty axes if none is varied).
    """
    varied = [item for item in setup.inputs if item.spread is not None]
    fixed = [input_label(item) for item in setup.inputs if item.spread is None]
    n_rows = max(len(varied), 1)
    fig, axes = plt.subplots(n_rows, 1, figsize=(9, row_height * n_rows + (0.4 if fixed else 0.0)),
                             squeeze=False)
    axes = list(axes[:, 0])
    if not varied:
        axes[0].set_axis_off()
        axes[0].text(0.5, 0.5, "No input is varied: all inputs are kept fixed.", ha="center", va="center",
                     transform=axes[0].transAxes)
    for ax, item in zip(axes, varied):
        DISTRIBUTION_STYLES[item.distribution](ax, item)
        ax.set_title(f"{input_label(item)} ({item.kind.value.replace('_', ' ')})", loc="left", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    footer: Optional[str] = f"Kept fixed: {', '.join(fixed)}" if fixed else None
    fig.tight_layout(rect=(0, 0.06 / n_rows if footer else 0, 1, 1))
    if footer:
        fig.text(0.01, 0.01, footer, fontsize=9, color="0.35", ha="left", va="bottom")
    if show:
        plt.show()
    return fig, axes
