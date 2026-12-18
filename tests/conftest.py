import pytest


def pytest_addoption(parser):
    parser.addoption("--show-plots", action="store_true", default=False,
                     help="Show plots when a test fails")
    parser.addoption("--show-plots-always", action="store_true", default=False,
                     help="Always show plots (even on pass)")

@pytest.fixture
def plot_mode(request):
    return {
        "on_fail": request.config.getoption("--show-plots"),
        "always": request.config.getoption("--show-plots-always"),
    }


@pytest.fixture
def fake_inspector():
    """Stand-in for the Workbench's InspectorHelper (the ``_inspector`` argument of inspectors).

    ``fake_inspector(value)`` returns an object whose ``await (await trace(SomeType)).get_value()``
    gives ``value``; pass a dict ``{SomeType: value, ...}`` to answer per traced type.
    """
    class _Trace:
        def __init__(self, value):
            self._value = value

        async def get_value(self):
            return self._value

    class _Inspector:
        def __init__(self, traced):
            self._traced = traced

        async def trace(self, traced_type):
            if isinstance(self._traced, dict):
                return _Trace(self._traced[traced_type])
            return _Trace(self._traced)

    return _Inspector
