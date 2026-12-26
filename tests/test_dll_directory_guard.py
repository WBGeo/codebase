"""
The guard in core/utility/dll_directory_guard.py registers each DLL directory once,
so the many GemPy calls of a long run (ensemble, test session) don't overflow Windows'
DLL search list. The modules that call GemPy install it when they are imported.
"""

import os
import sys

import pytest

from core.utility.dll_directory_guard import make_register_once, register_each_dll_directory_once

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="os.add_dll_directory exists only on Windows")


class _FakeHandle:
    def __init__(self, path, log):
        self.path, self._log = path, log

    def close(self):
        self._log.append(("remove", self.path))


def _fake():
    log = []

    def add(path):
        log.append(("add", path))
        return _FakeHandle(path, log)

    return add, log


def test_a_directory_is_registered_only_once():
    add, log = _fake()
    add_once = make_register_once(add)
    first, second = add_once("C:/libs"), add_once("C:/libs")
    add_once("C:/other")
    assert log == [("add", "C:/libs"), ("add", "C:/other")]
    assert first is not second  # every caller gets its own handle
    assert first.path == second.path == "C:/libs"


def test_the_directory_stays_until_the_last_handle_is_closed():
    add, log = _fake()
    add_once = make_register_once(add)
    first, second = add_once("C:/libs"), add_once("C:/libs")
    first.close()
    first.close()  # closing twice does nothing
    assert ("remove", "C:/libs") not in log
    with second:
        pass
    assert log.count(("remove", "C:/libs")) == 1
    add_once("C:/libs")  # registered again after all handles were closed
    assert log.count(("add", "C:/libs")) == 2


@windows_only
def test_installing_twice_wraps_only_once():
    register_each_dll_directory_once()
    installed = os.add_dll_directory
    register_each_dll_directory_once()
    assert os.add_dll_directory is installed


@windows_only
def test_importing_the_gempy_wrappers_installs_the_guard():
    pytest.importorskip("gempy")
    import core.structural_modeling_components.general_faults  # noqa: F401
    import core.structural_modeling_components.interpolator_functions.universal_cokriging  # noqa: F401

    assert getattr(os.add_dll_directory, "_wbgeo_registers_each_directory_once", False)


@windows_only
def test_repeated_gempy_calls_do_not_exhaust_the_dll_search_list():
    """600 GemPy evaluations in one process; without the guard this failed at call 434 (WinError 206)."""
    pytest.importorskip("gempy")
    import warnings

    import numpy as np
    import pandas as pd

    from core.structural_modeling_components.interpolator_functions.universal_cokriging import (
        fit_fault_universal_cokriging,
    )

    zs = np.linspace(0.1, 0.9, 4)
    points = pd.DataFrame([{"X": 0.5, "Y": y, "Z": z, "formation": "F"} for y in zs for z in zs])
    orientations = points.assign(G_x=1.0, G_y=0.0, G_z=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        field = fit_fault_universal_cokriging(
            fault_name="F", extent=(0.0, 1.0, 0.0, 1.0, 0.0, 1.0),
            fault_surface_points_df=points, fault_orientations_points_df=orientations,
        )
        for _ in range(600):
            field.evaluate(np.array([[0.25, 0.5, 0.5]]))
