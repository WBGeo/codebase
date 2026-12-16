"""
Look at a saved Structural Model Ensemble plot by plot: prints the detailed report, then
opens every plot of the inspectors one after the other, starting with the input distributions.
Close a window to get the next one.

Run from the repository root, after the prototype has saved an ensemble:
    python research/uncertainty_analysis/prototype/structural_ensemble_prototype.py --realizations 100
    python research/uncertainty_analysis/prototype/show_ensemble.py [path/to/structural_model_ensemble.wbgeo_sme]
        [--unit rock2] [--axis y] [--index 10]

Nothing is recomputed: everything comes from the saved ensemble (JSON).
"""

import argparse
import os

from core.uncertainty_components import ensemble_visualization as viz
from core.uncertainty_components.distribution_plots import plot_input_distributions
from core.uncertainty_components.ensemble_types import StructuralModelEnsemble
from core.uncertainty_components.ensemble_visualization import EnsembleView

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "output", "structural_model_ensemble.wbgeo_sme")


def main() -> None:
    parser = argparse.ArgumentParser(description="Show the plots and the report of a saved ensemble.")
    parser.add_argument("path", nargs="?", default=DEFAULT, help="ensemble file written by the prototype (.wbgeo_sme, or JSON)")
    parser.add_argument("--unit", default="rock2", help="unit for the probability plots (name or id)")
    parser.add_argument("--axis", default="y", choices=["x", "y", "z"], help="section axis of the 2D plots")
    parser.add_argument("--index", type=int, default=None, help="section index (default: the middle)")
    args = parser.parse_args()

    ensemble = StructuralModelEnsemble.load(args.path)

    print(viz.detailed_report(ensemble))
    plot_input_distributions(ensemble.run.setup)
    section = dict(axis=args.axis, index=args.index)
    for view in EnsembleView:  # nominal, most likely unit, entropy, probability, number of units
        viz.plot_ensemble_2D(ensemble, view, unit=args.unit, **section)
    viz.plot_unit_boundaries_2D(ensemble, **section)
    viz.plot_convergence_and_volumes(ensemble)
    viz.plot_ensemble_3D(ensemble, EnsembleView.ENTROPY)
    viz.plot_ensemble_3D(ensemble, EnsembleView.PROBABILITY, unit=args.unit)


if __name__ == "__main__":
    main()
