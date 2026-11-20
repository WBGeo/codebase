## What and why

<!-- What does this change, and why? Link the issue by full URL, e.g.
     "Closes https://github.com/WBGeo/codebase/issues/4" (closes it on merge). -->

## How it was tested

<!-- Which tests ran (the ones for the changed code, the full suite?), and anything
     checked by hand, e.g. in the Workbench. -->

## Checklist

- [ ] Tests for the changed code pass; the full test suite passes
- [ ] New or changed behaviour has tests (every pre-check has its own test)
- [ ] Documentation updated where needed: docstrings, the manuals in `docs/components/` (e.g. renamed components), the developer guide
- [ ] Example workflows still run, and new components are used in one

For changes to components or types:

- [ ] No existing `identifier` changed (saved pipelines refer to them)
- [ ] Inputs are not modified by the component
- [ ] Colours and `positionInGroup` come from `core/workbench_palette.py`
- [ ] Checked in the Workbench, if the change is visible there
