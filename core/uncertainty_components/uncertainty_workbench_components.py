"""
Workbench components of the uncertainty analysis: loading a Structural Model Ensemble and
its inspectors (design plan 2.6, stage 4).

The ensemble itself comes from an uncertainty analysis run (for now the Python prototype,
later the Workbench loop). The inspectors are thin wrappers around
``ensemble_visualization``; the plots work the same in Python scripts.
"""
import pathlib
import typing

from py_api_wbgeo.nodesapi import AnnotatedScriptType, InspectorHelper, wbgeo_component, wbgeo_inspector

from core import workbench_palette as palette
from core.object_components import SliceAxis, SliceAxisType
from core.uncertainty_components import ensemble_visualization as viz
from core.uncertainty_components.distribution_plots import plot_input_distributions
from core.uncertainty_components.ensemble_types import FILE_EXTENSION, StructuralModelEnsemble
from core.uncertainty_components.ensemble_visualization import EnsembleView

StructuralModelEnsembleFileType = typing.Annotated[
    str, AnnotatedScriptType(name='path', color=palette.PARAMETER, identifier='wbgeo::structural_model_ensemble_file',
                             controlled='RemoteFile|endswith=' + FILE_EXTENSION)]

# What the 2D section shows (all views) and what the 3D view shows (entropy or probability)
EnsembleViewType = typing.Annotated[
    EnsembleView,
    AnnotatedScriptType(name='EnsembleView', identifier='EnsembleViewType',
                        controlled='Select|' + '|'.join(v.value for v in EnsembleView), color=palette.PARAMETER),
]
_VIEWS_3D = (EnsembleView.ENTROPY, EnsembleView.PROBABILITY)
EnsembleView3DType = typing.Annotated[
    EnsembleView,
    AnnotatedScriptType(name='EnsembleView3D', identifier='EnsembleView3DType',
                        controlled='Select|' + '|'.join(v.value for v in _VIEWS_3D), color=palette.PARAMETER),
]

_UNIT_HELP = ('unit: name of the unit for "probability of a unit", e.g. rock2 (case is ignored; '
              'the Detailed Report lists the units of the model).')


def _unit(unit: typing.Optional[str]) -> typing.Optional[str]:
    """An empty field means no unit."""
    return unit.strip() if unit and unit.strip() else None


def _levels(text: str) -> typing.List[float]:
    """Probability levels from a text such as "0.1, 0.5, 0.9"."""
    try:
        levels = [float(part) for part in text.replace(';', ',').split(',') if part.strip()]
    except ValueError:
        raise ValueError(f'Enter the probability levels as numbers between 0 and 1, e.g. "0.1, 0.5, 0.9" '
                         f'(got "{text}").') from None
    if not levels or not all(0.0 < level < 1.0 for level in levels):
        raise ValueError(f'Enter the probability levels as numbers between 0 and 1, e.g. "0.1, 0.5, 0.9" '
                         f'(got "{text}").')
    return levels


@wbgeo_component(
    title='Load Structural Model Ensemble',
    description='Loads a Structural Model Ensemble (the result of an uncertainty analysis of a structural model) '
                'from a ' + FILE_EXTENSION + ' file. Its inspectors show the probability of each unit, the '
                'information entropy, the most likely model, the realizations as lines (spaghetti plot), unit '
                'volumes and a detailed report.',
    color=palette.UNCERTAINTY,
    border_color=palette.BORDER,
    group='Inputs',
    positionInGroup=860,
    identifier='wbgeo::load_structural_model_ensemble',
    return_name='structural_model_ensemble',
)
def load_structural_model_ensemble(ensemble_file: StructuralModelEnsembleFileType) -> StructuralModelEnsemble:
    """
    :param ensemble_file: Path (relative to the codebase root) of a '.wbgeo_sme' file, picked via the file browser.
    :return: The Structural Model Ensemble stored in the file.
    """
    root = pathlib.Path(__file__).parent.parent.parent.resolve()
    path = root / ensemble_file
    if not path.is_file():
        raise ValueError(f"Structural Model Ensemble file not found: {path}")
    return StructuralModelEnsemble.load(path)


@wbgeo_component(identifier='wbgeo::inspect_structural_model_ensemble_report',
                 title='Detailed Ensemble Report',
                 description='Everything about the ensemble as text: the varied inputs with their distribution and '
                             'spread, the runs and why some failed, the entropy and whether it has converged, the '
                             'most representative realization (medoid), unit volumes (P10, P50, P90 and nominal) '
                             'and the units of the model.')
@wbgeo_inspector()
def inspect_structural_model_ensemble_report(structural_model_ensemble: StructuralModelEnsemble,
                                             _inspector: InspectorHelper):
    print(viz.detailed_report(structural_model_ensemble))


@wbgeo_component(identifier='wbgeo::inspect_structural_model_ensemble_2D',
                 title='Plot Ensemble 2D',
                 description='2D section through the ensemble, normal to the chosen axis (x, y or z). view: the '
                             'nominal model, the most likely unit per cell, the information entropy (0 = all '
                             'realizations agree), the probability of one unit, or the number of different units '
                             'per cell. ' + _UNIT_HELP + ' index is the cell along the axis (0 = first cell; on an '
                             'octree grid counted in its finest cells); empty = the middle of the model. '
                             'show_nominal_boundaries draws the unit boundaries of the nominal model on top.')
@wbgeo_inspector()
def inspect_structural_model_ensemble_2D(
        structural_model_ensemble: StructuralModelEnsemble, _inspector: InspectorHelper,
        view: EnsembleViewType = EnsembleView.ENTROPY.value, unit: str = '',
        axis: SliceAxisType = SliceAxis.Y.value, index: typing.Optional[int] = None,
        show_nominal_boundaries: bool = True):
    viz.plot_ensemble_2D(structural_model_ensemble, view=EnsembleView(view), unit=_unit(unit),
                         axis=SliceAxis(axis).value, index=index, show_nominal_boundaries=show_nominal_boundaries)


@wbgeo_component(identifier='wbgeo::inspect_structural_model_ensemble_boundaries_2D',
                 title='Plot Ensemble Boundaries 2D',
                 description='Spaghetti plot: the unit boundaries and faults of the realizations on a 2D section, '
                             'each line in the colour of its unit or fault, with the nominal model (dashed) and the '
                             'most representative realization (medoid, red). Where the lines spread, the boundary is '
                             'uncertain. index as in Plot Ensemble 2D. max_realizations: draw at most this many '
                             '(empty = all kept). show_most_likely_unit: the most likely unit per cell as background.')
@wbgeo_inspector()
def inspect_structural_model_ensemble_boundaries_2D(
        structural_model_ensemble: StructuralModelEnsemble, _inspector: InspectorHelper,
        axis: SliceAxisType = SliceAxis.Y.value, index: typing.Optional[int] = None,
        max_realizations: typing.Optional[int] = None, show_most_likely_unit: bool = False):
    viz.plot_unit_boundaries_2D(structural_model_ensemble, axis=SliceAxis(axis).value, index=index,
                                max_realizations=max_realizations, show_most_likely_unit=show_most_likely_unit)


@wbgeo_component(identifier='wbgeo::inspect_structural_model_ensemble_3D',
                 title='Plot Ensemble 3D',
                 description='3D view of the ensemble. view "entropy": the cells with an information entropy of at '
                             'least entropy_threshold bits (the uncertain zones). view "probability of a unit": '
                             'surfaces of equal probability of the unit at probability_levels (e.g. "0.1, 0.5, 0.9": '
                             'inside the 0.9 surface the unit occurs in at least 90 % of the realizations). '
                             + _UNIT_HELP + ' show_nominal_surfaces adds the surfaces of the nominal model.')
@wbgeo_inspector()
def inspect_structural_model_ensemble_3D(
        structural_model_ensemble: StructuralModelEnsemble, _inspector: InspectorHelper,
        view: EnsembleView3DType = EnsembleView.ENTROPY.value, unit: str = '',
        entropy_threshold: float = 0.5, probability_levels: str = '0.1, 0.5, 0.9',
        show_nominal_surfaces: bool = True):
    viz.plot_ensemble_3D(structural_model_ensemble, view=EnsembleView(view), unit=_unit(unit),
                         entropy_threshold=entropy_threshold, probability_levels=_levels(probability_levels),
                         show_nominal_surfaces=show_nominal_surfaces)


@wbgeo_component(identifier='wbgeo::inspect_structural_model_ensemble_convergence_volumes',
                 title='Plot Ensemble Convergence and Volumes',
                 description='Left: the mean information entropy as realizations were added; when the line is '
                             'flat, more realizations change little. Right: the volume of every unit over the '
                             'realizations, with the volume in the nominal model.')
@wbgeo_inspector()
def inspect_structural_model_ensemble_convergence_volumes(structural_model_ensemble: StructuralModelEnsemble,
                                                          _inspector: InspectorHelper):
    viz.plot_convergence_and_volumes(structural_model_ensemble)


@wbgeo_component(identifier='wbgeo::inspect_structural_model_ensemble_distributions',
                 title='Plot Ensemble Input Distributions',
                 description='The distributions with which the inputs were varied, one plot per varied input. '
                             'Point positions: how far a point (or, with one shift per formation, a whole formation) '
                             'is moved along a coordinate, with the ranges holding 68 % and 95 % of the shifts. '
                             'Orientations: by how many degrees an orientation is tilted, with the angle within which '
                             '95 % of the tilts lie. Inputs kept fixed are listed below the plots.')
@wbgeo_inspector()
def inspect_structural_model_ensemble_distributions(structural_model_ensemble: StructuralModelEnsemble,
                                                    _inspector: InspectorHelper):
    plot_input_distributions(structural_model_ensemble.run.setup)
