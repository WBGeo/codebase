
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from core.hierarchical_simulation.generate_mesh.hierarchical_mesh import hierarchical_mesh_legacy as hierarchical_mesh


def geomodel(extent=(0, 10, 0, 10, 0, 10)):
    grid = SimpleNamespace(extent=extent)
    frame = SimpleNamespace(grid=grid)
    return SimpleNamespace(structural_frame=frame)


def mesh(nodes, point_sets=None):
    return SimpleNamespace(
        nodes=np.asarray(nodes, dtype=float),
        elements=[0],
        point_sets=point_sets or {},
    )


BIG_NODES = [
    [0, 0, 0], [10, 0, 0], [0, 10, 0], [10, 10, 0],
    [0, 0, 10], [10, 0, 10], [0, 10, 10], [10, 10, 10],
    [2, 2, 2], [8, 2, 2], [2, 8, 2], [8, 8, 2],
    [2, 2, 8], [8, 2, 8], [2, 8, 8], [8, 8, 8],
]

SMALL_NODES = [
    [2, 2, 2], [8, 2, 2], [2, 8, 2], [8, 8, 2],
    [2, 2, 8], [8, 2, 8], [2, 8, 8], [8, 8, 8],
]


SMALL_POINT_SETS = {
    "left": [0, 2, 4, 6],
    "right": [1, 3, 5, 7],
    "front": [0, 1, 4, 5],
    "back": [2, 3, 6, 7],
    "bottom": [0, 1, 2, 3],
    "top": [4, 5, 6, 7],
}


def big_mesh():
    return mesh(BIG_NODES)


def small_mesh(nodes=SMALL_NODES):
    return mesh(nodes, point_sets=SMALL_POINT_SETS)


class TestHierarchicalMeshValidation(unittest.TestCase):

    def test_invalid_mesh_type(self):
        with self.assertRaises(ValueError):
            hierarchical_mesh(geomodel(), mesh_type="bad", extent2=[2, 8, 2, 8, 2, 8])

    def test_extent2_is_required(self):
        with self.assertRaisesRegex(ValueError, "extent2"):
            hierarchical_mesh(geomodel(), mesh_type="Un", mesh_size1=2, extent2=None)

    def test_extent2_must_be_inside_extent1(self):
        with self.assertRaisesRegex(ValueError, "fully inside"):
            hierarchical_mesh(
                geomodel(),
                mesh_type="Un",
                mesh_size1=2,
                extent1=[0, 10, 0, 10, 0, 10],
                extent2=[-1, 8, 2, 8, 2, 8],
            )

    def test_unstructured_requires_mesh_size1(self):
        with self.assertRaisesRegex(ValueError, "mesh_size1"):
            hierarchical_mesh(
                geomodel(), mesh_type="Un", extent2=[2, 8, 2, 8, 2, 8]
            )

    def test_unstructured_rejects_structured_controls(self):
        with self.assertRaisesRegex(ValueError, "only valid for structured"):
            hierarchical_mesh(
                geomodel(),
                mesh_type="Un",
                extent2=[2, 8, 2, 8, 2, 8],
                mesh_size1=2,
                refinement1=[1, 1, 1],
            )

    def test_structured_requires_controls(self):
        with self.assertRaisesRegex(ValueError, "must be provided"):
            hierarchical_mesh(
                geomodel(), mesh_type="Str", extent2=[2, 8, 2, 8, 2, 8]
            )

    def test_structured_rejects_mesh_sizes(self):
        with self.assertRaisesRegex(ValueError, "only valid for unstructured"):
            hierarchical_mesh(
                geomodel(),
                mesh_type="Str",
                extent2=[2, 8, 2, 8, 2, 8],
                mesh_size1=2,
                refinement1=[1, 1, 1],
                mesh_devision1=(4, 4),
            )

    def test_implicit_rejects_explicit_controls(self):
        with self.assertRaisesRegex(ValueError, "do not accept"):
            hierarchical_mesh(
                geomodel(),
                mesh_type="Im",
                extent2=[2, 8, 2, 8, 2, 8],
                mesh_size1=2,
            )

    def test_requires_geomodel_or_surface_csv_dir(self):
        with self.assertRaisesRegex(ValueError, "geomodel_result or surface_csv_dir"):
            hierarchical_mesh(
                mesh_type="Un",
                extent1=[0, 10, 0, 10, 0, 10],
                extent2=[2, 8, 2, 8, 2, 8],
                mesh_size1=2,
            )

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_csv_whole_outer_extent_uses_surface_min_max(self, create):
        create.side_effect = [big_mesh(), small_mesh()]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame(
                {
                    "x": [-5.0, 4.0, 12.0],
                    "y": [-3.0, 6.0, 11.0],
                    "z": [-2.0, 5.0, 14.0],
                }
            ).to_csv(root / "surface1.csv", index=False)
            pd.DataFrame(
                {
                    "x": [0.0, 20.0],
                    "y": [-10.0, 8.0],
                    "z": [-8.0, 18.0],
                }
            ).to_csv(root / "surface2.csv", index=False)

            hierarchical_mesh(
                mesh_type="Un",
                surface_csv_dir=str(root),
                extent1="whole",
                extent2=[2, 8, 2, 8, 2, 8],
                mesh_size1=2,
            )

        expected = np.array(
            [-5.0, 20.0, -10.0, 11.0, -8.0, 18.0],
            dtype=float,
        )
        np.testing.assert_allclose(
            create.call_args_list[0].kwargs["extent"],
            expected,
        )

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_csv_explicit_outer_extent_takes_precedence(self, create):
        create.side_effect = [big_mesh(), small_mesh()]
        explicit = [-1, 11, -2, 12, -3, 13]

        hierarchical_mesh(
            mesh_type="Un",
            surface_csv_dir="surfaces",
            extent1=explicit,
            extent2=[2, 8, 2, 8, 2, 8],
            mesh_size1=2,
        )

        np.testing.assert_allclose(
            create.call_args_list[0].kwargs["extent"],
            np.asarray(explicit, dtype=float),
        )


    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_csv_whole_extent_uses_absolute_extent_z(self, create):
        create.side_effect = [big_mesh(), small_mesh()]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame(
                {
                    "x": [0.0, 20.0],
                    "y": [0.0, 20.0],
                    "z": [-7.0, 10.0],
                }
            ).to_csv(root / "surface1.csv", index=False)

            hierarchical_mesh(
                mesh_type="Un",
                surface_csv_dir=str(root),
                extent1="whole",
                extent_z=[-9.0, 5.0],
                extent2=[2, 8, 2, 8, -8, 4],
                mesh_size1=2,
            )

        np.testing.assert_allclose(
            create.call_args_list[0].kwargs["extent"],
            np.array([0.0, 20.0, 0.0, 20.0, -9.0, 5.0]),
        )

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_csv_whole_extent_z_can_define_outer_z_for_extent2(self, create):
        create.side_effect = [big_mesh(), small_mesh()]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame(
                {
                    "x": [0.0, 20.0],
                    "y": [0.0, 20.0],
                    "z": [-7.0, 10.0],
                }
            ).to_csv(root / "surface1.csv", index=False)

            hierarchical_mesh(
                mesh_type="Un",
                surface_csv_dir=str(root),
                extent1="whole",
                extent_z=[-20.0, 30.0],
                extent2=[2, 8, 2, 8, -15, 25],
                mesh_size1=2,
            )

        np.testing.assert_allclose(
            create.call_args_list[0].kwargs["extent"],
            np.array([0.0, 20.0, 0.0, 20.0, -20.0, 30.0]),
        )

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_explicit_extent1_takes_precedence_over_extent_z(self, create):
        create.side_effect = [big_mesh(), small_mesh()]
        explicit = [0, 20, 0, 20, -10, 20]

        hierarchical_mesh(
            mesh_type="Un",
            surface_csv_dir="surfaces",
            extent1=explicit,
            extent_z=[-100.0, 200.0],
            extent2=[2, 8, 2, 8, -5, 10],
            mesh_size1=2,
        )

        np.testing.assert_allclose(
            create.call_args_list[0].kwargs["extent"],
            np.asarray(explicit, dtype=float),
        )

    def test_extent_z_requires_z_min_less_than_z_max(self):
        with self.assertRaisesRegex(ValueError, "z_min < z_max"):
            hierarchical_mesh(
                geomodel_result=geomodel(),
                mesh_type="Un",
                extent1="whole",
                extent_z=[5.0, -9.0],
                extent2=[2, 8, 2, 8, 2, 8],
                mesh_size1=2,
            )

    def test_extent_z_requires_two_values(self):
        with self.assertRaisesRegex(ValueError, "exactly two"):
            hierarchical_mesh(
                geomodel_result=geomodel(),
                mesh_type="Un",
                extent1="whole",
                extent_z=[-9.0],
                extent2=[2, 8, 2, 8, 2, 8],
                mesh_size1=2,
            )

    def test_csv_surfaces_are_rejected_for_structured_mesh(self):
        with self.assertRaisesRegex(ValueError, "only supported for unstructured"):
            hierarchical_mesh(
                geomodel(),
                mesh_type="Str",
                surface_csv_dir="surfaces",
                extent2=[2, 8, 2, 8, 2, 8],
                refinement1=[1, 1, 1],
                mesh_devision1=(4, 4),
            )

    def test_csv_surfaces_are_rejected_for_implicit_mesh(self):
        with self.assertRaisesRegex(ValueError, "only supported for unstructured"):
            hierarchical_mesh(
                geomodel(),
                mesh_type="Im",
                surface_csv_dir="surfaces",
                extent2=[2, 8, 2, 8, 2, 8],
            )


    def test_both_extents_accept_eight_corner_boxes(self):
        outer = [
            [0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0],
            [0, 0, 10], [10, 0, 10], [10, 10, 10], [0, 10, 10],
        ]
        inner = [
            [2, 2, 2], [8, 2, 2], [8, 8, 2], [2, 8, 2],
            [2, 2, 8], [8, 2, 8], [8, 8, 8], [2, 8, 8],
        ]
        # Validation should accept the domains; mesh_size1 is deliberately
        # omitted so execution stops immediately after extent validation.
        with self.assertRaisesRegex(ValueError, "mesh_size1"):
            hierarchical_mesh(
                geomodel(),
                mesh_type="Un",
                extent1=outer,
                extent2=inner,
            )


class TestHierarchicalUnstructured(unittest.TestCase):

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_hierarchical_objects_are_selected_per_mesh(self, create):
        create.side_effect = [big_mesh(), small_mesh()]

        wells = {
            1: [(1, 1, 1, 4, 4, 4)],
            2: [(3, 3, 3, 7, 7, 7)],
        }
        sources = {
            1: [(1, 1, 1)],
            2: [(5, 5, 5)],
        }

        hierarchical_mesh(
            geomodel(),
            mesh_type="Un",
            extent1="whole",
            extent2=[2, 8, 2, 8, 2, 8],
            mesh_size1=3,
            mesh_size2=1,
            wells=wells,
            sources=sources,
        )

        self.assertEqual(create.call_count, 2)
        first = create.call_args_list[0].kwargs
        second = create.call_args_list[1].kwargs

        self.assertEqual(first["mesh_size"], 3)
        self.assertEqual(second["mesh_size"], 1)
        self.assertEqual(first["sources"], [(1, 1, 1)])
        self.assertEqual(second["sources"], [(5, 5, 5)])
        self.assertEqual(first["wells"], wells[1])
        self.assertEqual(second["wells"], wells[2])

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_nonhierarchical_objects_are_used_for_both_and_clipped(self, create):
        create.side_effect = [big_mesh(), small_mesh()]

        hierarchical_mesh(
            geomodel(),
            mesh_type="Un",
            extent2=[2, 8, 2, 8, 2, 8],
            mesh_size1=2,
            sources=[(1, 1, 1), (5, 5, 5), (9, 9, 9)],
            wells=[(0, 5, 5, 10, 5, 5)],
        )

        outer = create.call_args_list[0].kwargs
        inner = create.call_args_list[1].kwargs

        self.assertEqual(outer["sources"], [(1, 1, 1), (5, 5, 5), (9, 9, 9)])
        self.assertEqual(inner["sources"], [(5, 5, 5)])

        np.testing.assert_allclose(
            np.asarray(inner["wells"][0]).reshape(-1, 3),
            [[2, 5, 5], [8, 5, 5]],
        )

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_all_engineering_object_types_are_unwrapped(self, create):
        create.side_effect = [big_mesh(), small_mesh()]

        tri1 = np.array([[1, 1, 1, 11], [2, 2, 2, 11], [3, 3, 3, 11]], dtype=float)
        tri2 = np.array([[3, 3, 3, 22], [4, 4, 4, 22], [5, 5, 5, 22]], dtype=float)

        kwargs = dict(
            wells={1: [(1,1,1, 2,2,2)], 2: [(3,3,3, 4,4,4)]},
            sources={1: [(1,1,1)], 2: [(4,4,4)]},
            shafts={
                1: [(1,1,1, 1,0,0, 0.2)],
                2: [(3,3,3, 1,0,0, 0.2)],
            },
            extra_planes={
                1: [(1,1,1, 2,1,1, 2,2,1, 1,2,1)],
                2: [(3,3,3, 4,3,3, 4,4,3, 3,4,3)],
            },
            ellipses={
                1: [{"center": (2,2,2), "radii": (0.2,0.2), "normal": (0,0,1)}],
                2: [{"center": (4,4,4), "radii": (0.2,0.2), "normal": (0,0,1)}],
            },
            triangulations={1: tri1, 2: tri2},
        )

        hierarchical_mesh(
            geomodel(),
            mesh_type="Un",
            extent2=[2, 8, 2, 8, 2, 8],
            mesh_size1=2,
            **kwargs,
        )

        outer = create.call_args_list[0].kwargs
        inner = create.call_args_list[1].kwargs

        self.assertEqual(outer["sources"], kwargs["sources"][1])
        self.assertEqual(inner["sources"], kwargs["sources"][2])
        self.assertEqual(inner["shafts"][0][-1], 0.2)
        self.assertEqual(len(inner["extra_planes"]), 1)
        self.assertEqual(len(inner["ellipses"]), 1)
        np.testing.assert_array_equal(inner["triangulations"], tri2)

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_mesh_size2_defaults_to_mesh_size1(self, create):
        create.side_effect = [big_mesh(), small_mesh()]
        hierarchical_mesh(
            geomodel(),
            mesh_type="Un",
            extent2=[2, 8, 2, 8, 2, 8],
            mesh_size1=7,
        )
        self.assertEqual(create.call_args_list[0].kwargs["mesh_size"], 7)
        self.assertEqual(create.call_args_list[1].kwargs["mesh_size"], 7)


    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_common_unstructured_params_are_applied_to_both_meshes(self, create):
        create.side_effect = [big_mesh(), small_mesh()]

        hierarchical_mesh(
            geomodel(),
            mesh_type="Un",
            extent2=[2, 8, 2, 8, 2, 8],
            mesh_size1=2,
            unstructured_params={"curve_mesh_size": 5, "gmsh_flag": True},
        )

        first = create.call_args_list[0].kwargs
        second = create.call_args_list[1].kwargs
        self.assertEqual(first["curve_mesh_size"], 5)
        self.assertEqual(second["curve_mesh_size"], 5)
        self.assertTrue(first["gmsh_flag"])
        self.assertTrue(second["gmsh_flag"])

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_csv_only_input_is_forwarded_to_both_meshes(self, create):
        create.side_effect = [big_mesh(), small_mesh()]

        hierarchical_mesh(
            mesh_type="Un",
            surface_csv_dir="surfaces",
            extent1=[0, 10, 0, 10, 0, 10],
            extent2=[2, 8, 2, 8, 2, 8],
            mesh_size1=3,
            mesh_size2=1,
        )

        self.assertEqual(create.call_count, 2)
        for call in create.call_args_list:
            self.assertIsNone(call.args[0])
            self.assertEqual(call.kwargs["surface_csv_dir"], "surfaces")

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_geomodel_workflow_does_not_inject_surface_csv_dir(self, create):
        create.side_effect = [big_mesh(), small_mesh()]

        model = geomodel()
        hierarchical_mesh(
            model,
            mesh_type="Un",
            extent2=[2, 8, 2, 8, 2, 8],
            mesh_size1=2,
        )

        self.assertIs(create.call_args_list[0].args[0], model)
        self.assertIs(create.call_args_list[1].args[0], model)
        self.assertNotIn("surface_csv_dir", create.call_args_list[0].kwargs)
        self.assertNotIn("surface_csv_dir", create.call_args_list[1].kwargs)

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_duplicate_surface_csv_dir_is_rejected(self, create):
        with self.assertRaisesRegex(ValueError, "both to hierarchical_mesh"):
            hierarchical_mesh(
                mesh_type="Un",
                surface_csv_dir="surfaces",
                extent1=[0, 10, 0, 10, 0, 10],
                extent2=[2, 8, 2, 8, 2, 8],
                mesh_size1=2,
                unstructured_params={"surface_csv_dir": "other_surfaces"},
            )
        create.assert_not_called()

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_csv_input_keeps_level_specific_unstructured_params(self, create):
        create.side_effect = [big_mesh(), small_mesh()]

        hierarchical_mesh(
            mesh_type="Un",
            surface_csv_dir="surfaces",
            extent1=[0, 10, 0, 10, 0, 10],
            extent2=[2, 8, 2, 8, 2, 8],
            mesh_size1=2,
            unstructured_params={"curve_mesh_size": 5},
            unstructured_params1={"rotation_angle": 20},
            unstructured_params2={"rotation_angle": 45},
        )

        first = create.call_args_list[0].kwargs
        second = create.call_args_list[1].kwargs
        self.assertEqual(first["surface_csv_dir"], "surfaces")
        self.assertEqual(second["surface_csv_dir"], "surfaces")
        self.assertEqual(first["curve_mesh_size"], 5)
        self.assertEqual(second["curve_mesh_size"], 5)
        # Hierarchical matching is performed in the untransformed/world frame.
        self.assertNotIn("rotation_angle", first)
        self.assertNotIn("rotation_angle", second)

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_level_specific_unstructured_params_override_common_values(self, create):
        create.side_effect = [big_mesh(), small_mesh()]

        hierarchical_mesh(
            geomodel(),
            mesh_type="Un",
            extent2=[2, 8, 2, 8, 2, 8],
            mesh_size1=2,
            unstructured_params={"curve_mesh_size": 5, "rotation_angle": 10},
            unstructured_params1={"rotation_angle": 20},
            unstructured_params2={"rotation_angle": 45},
        )

        first = create.call_args_list[0].kwargs
        second = create.call_args_list[1].kwargs
        self.assertEqual(first["curve_mesh_size"], 5)
        self.assertEqual(second["curve_mesh_size"], 5)
        self.assertNotIn("rotation_angle", first)
        self.assertNotIn("rotation_angle", second)


class TestStructuredAndImplicit(unittest.TestCase):

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_structured_mesh_data")
    def test_structured_defaults_second_controls_to_first(self, create):
        create.side_effect = [big_mesh(), small_mesh()]

        hierarchical_mesh(
            geomodel(),
            mesh_type="Str",
            extent2=[2, 8, 2, 8, 2, 8],
            refinement1=[2, 2, 2],
            mesh_devision1=(4, 4),
        )

        self.assertEqual(create.call_count, 2)
        self.assertEqual(create.call_args_list[1].kwargs["refinement_data"], [2, 2, 2])
        self.assertEqual(create.call_args_list[1].kwargs["mesh_devision"], (4, 4))

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_implicit_structured_mesh")
    def test_implicit_creates_two_extents(self, create):
        create.side_effect = [big_mesh(), small_mesh()]

        hierarchical_mesh(
            geomodel(),
            mesh_type="Im",
            extent1="whole",
            extent2=[2, 8, 2, 8, 2, 8],
            implicit_params={"example": 1},
        )

        self.assertEqual(create.call_count, 2)
        np.testing.assert_array_equal(
            create.call_args_list[0].kwargs["extent"],
            [0, 10, 0, 10, 0, 10],
        )
        np.testing.assert_array_equal(
            create.call_args_list[1].kwargs["extent"],
            [2, 8, 2, 8, 2, 8],
        )
        self.assertEqual(create.call_args_list[0].kwargs["example"], 1)


class TestBoundaryMatching(unittest.TestCase):

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_returns_six_boundary_faces_with_big_mesh_node_ids(self, create):
        create.side_effect = [big_mesh(), small_mesh()]

        _, _, boundary = hierarchical_mesh(
            geomodel(),
            mesh_type="Un",
            extent2=[2, 8, 2, 8, 2, 8],
            mesh_size1=2,
        )

        self.assertTrue({"big_frame", "small_frame"}.issubset(boundary))
        for frame_name in ("big_frame", "small_frame"):
            frame = boundary[frame_name]
            self.assertEqual(
                set(frame),
                {"left", "right", "front", "back", "bottom", "top"},
            )
            for values in frame.values():
                self.assertEqual(values.shape[1], 4)
                self.assertTrue(np.all(values[:, 0] >= 0))
                self.assertTrue(np.all(values[:, 0] < len(BIG_NODES)))

        # Both coordinate-frame datasets must refer to the same mesh1 node IDs.
        for face in ("left", "right", "front", "back", "bottom", "top"):
            np.testing.assert_array_equal(
                boundary["big_frame"][face][:, 0],
                boundary["small_frame"][face][:, 0],
            )

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_boundary_nodes_are_taken_from_mesh2_point_sets(self, create):
        # Add an interior node whose coordinates would confuse a min/max-based
        # boundary detector. Only the explicitly listed point-set nodes should
        # participate in boundary matching.
        small_nodes = np.vstack([np.asarray(SMALL_NODES, dtype=float), [2, 5, 5]])
        create.side_effect = [big_mesh(), small_mesh(small_nodes)]

        _, _, boundary = hierarchical_mesh(
            geomodel(),
            mesh_type="Un",
            extent2=[2, 8, 2, 8, 2, 8],
            mesh_size1=2,
        )

        self.assertEqual(
            len(boundary["big_frame"]["left"]),
            len(SMALL_POINT_SETS["left"]),
        )
        self.assertEqual(
            len(boundary["big_frame"]["right"]),
            len(SMALL_POINT_SETS["right"]),
        )
        self.assertEqual(
            len(boundary["small_frame"]["left"]),
            len(SMALL_POINT_SETS["left"]),
        )
        self.assertEqual(
            len(boundary["small_frame"]["right"]),
            len(SMALL_POINT_SETS["right"]),
        )

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_missing_point_sets_raise_clear_error(self, create):
        create.side_effect = [big_mesh(), mesh(SMALL_NODES)]

        with self.assertRaisesRegex(ValueError, "point_sets"):
            hierarchical_mesh(
                geomodel(),
                mesh_type="Un",
                extent2=[2, 8, 2, 8, 2, 8],
                mesh_size1=2,
            )

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_structured_mesh_data")
    def test_structured_uses_same_boundary_matching_and_two_frames(self, create):
        create.side_effect = [big_mesh(), small_mesh()]

        _, _, boundary = hierarchical_mesh(
            geomodel(),
            mesh_type="Str",
            extent2=[2, 8, 2, 8, 2, 8],
            refinement1=[2, 2, 2],
            mesh_devision1=(4, 4),
        )

        self.assertTrue({"big_frame", "small_frame"}.issubset(boundary))
        for face in ("left", "right", "front", "back", "bottom", "top"):
            self.assertIn(face, boundary["big_frame"])
            self.assertIn(face, boundary["small_frame"])
            self.assertEqual(boundary["big_frame"][face].shape[1], 4)
            self.assertEqual(boundary["small_frame"][face].shape[1], 4)
            np.testing.assert_array_equal(
                boundary["big_frame"][face][:, 0],
                boundary["small_frame"][face][:, 0],
            )
            # Structured meshes currently have no hierarchy-level output
            # transform, so both frames use the same world coordinates.
            np.testing.assert_allclose(
                boundary["big_frame"][face][:, 1:],
                boundary["small_frame"][face][:, 1:],
            )

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_implicit_structured_mesh")
    def test_implicit_uses_same_boundary_matching_and_two_frames(self, create):
        create.side_effect = [big_mesh(), small_mesh()]

        _, _, boundary = hierarchical_mesh(
            geomodel(),
            mesh_type="Im",
            extent1="whole",
            extent2=[2, 8, 2, 8, 2, 8],
        )

        self.assertTrue({"big_frame", "small_frame"}.issubset(boundary))
        for face in ("left", "right", "front", "back", "bottom", "top"):
            self.assertIn(face, boundary["big_frame"])
            self.assertIn(face, boundary["small_frame"])
            self.assertEqual(boundary["big_frame"][face].shape[1], 4)
            self.assertEqual(boundary["small_frame"][face].shape[1], 4)
            np.testing.assert_array_equal(
                boundary["big_frame"][face][:, 0],
                boundary["small_frame"][face][:, 0],
            )
            # Implicit structured meshes currently have no hierarchy-level
            # output transform, so both frames use the same world coordinates.
            np.testing.assert_allclose(
                boundary["big_frame"][face][:, 1:],
                boundary["small_frame"][face][:, 1:],
            )

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_rotation_angle_translate_target_xyz_are_passed_per_level(self, create):
        create.side_effect = [big_mesh(), small_mesh()]

        hierarchical_mesh(
            geomodel(),
            mesh_type="Un",
            extent2=[2, 8, 2, 8, 2, 8],
            mesh_size1=2,
            unstructured_params1={
                "rotation_angle_translate": 20,
                "xt": 100,
                "yt": 200,
                "zt": 300,
            },
            unstructured_params2={
                "rotation_angle_translate": 45,
                "xt": 400,
                "yt": 500,
                "zt": 600,
            },
        )

        first = create.call_args_list[0].kwargs
        second = create.call_args_list[1].kwargs

        # Rotation/translation must NOT be used during meshing; it is applied
        # only after zero-transform boundary matching.
        for kwargs in (first, second):
            self.assertNotIn("rotation_angle_translate", kwargs)
            self.assertNotIn("xt", kwargs)
            self.assertNotIn("yt", kwargs)
            self.assertNotIn("zt", kwargs)
            self.assertNotIn("target_center_x", kwargs)
            self.assertNotIn("target_center_y", kwargs)
            self.assertNotIn("target_center_z", kwargs)

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_rotation_angle_does_not_add_translation_arguments(self, create):
        create.side_effect = [big_mesh(), small_mesh()]

        hierarchical_mesh(
            geomodel(),
            mesh_type="Un",
            extent2=[2, 8, 2, 8, 2, 8],
            mesh_size1=2,
            unstructured_params1={"rotation_angle": 20},
            unstructured_params2={"rotation_angle": 45},
        )

        for call in create.call_args_list:
            kwargs = call.kwargs
            self.assertNotIn("xt", kwargs)
            self.assertNotIn("yt", kwargs)
            self.assertNotIn("zt", kwargs)
            self.assertNotIn("target_center_x", kwargs)
            self.assertNotIn("target_center_y", kwargs)
            self.assertNotIn("target_center_z", kwargs)

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_different_rotation_angles_are_accepted_for_each_level(self, create):
        create.side_effect = [big_mesh(), small_mesh()]

        hierarchical_mesh(
            geomodel(),
            mesh_type="Un",
            extent2=[2, 8, 2, 8, 2, 8],
            mesh_size1=2,
            unstructured_params1={"rotation_angle": 20},
            unstructured_params2={"rotation_angle": 45},
        )

        self.assertNotIn("rotation_angle", create.call_args_list[0].kwargs)
        self.assertNotIn("rotation_angle", create.call_args_list[1].kwargs)




class TestTwoStructuralModels(unittest.TestCase):
    """Regression coverage for independent outer/inner geological models."""

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_each_level_uses_its_own_model_extent_and_parameters(self, create):
        outer = geomodel((0, 10, 0, 10, 0, 10))
        inner = geomodel((2, 8, 2, 8, 2, 8))
        create.side_effect = [big_mesh(), small_mesh()]
        mesh1, mesh2, nodes = hierarchical_mesh(
            geomodel_result=outer, geomodel_result2=inner,
            mesh_type="Un", mesh_size1=3, mesh_size2=1,
            unstructured_params={"curve_mesh_size": 5},
            unstructured_params2={"curve_mesh_size": 2},
        )
        self.assertIs(create.call_args_list[0].args[0], outer)
        self.assertIs(create.call_args_list[1].args[0], inner)
        np.testing.assert_array_equal(create.call_args_list[0].kwargs["extent"], outer.structural_frame.grid.extent)
        np.testing.assert_array_equal(create.call_args_list[1].kwargs["extent"], inner.structural_frame.grid.extent)
        self.assertEqual(create.call_args_list[0].kwargs["curve_mesh_size"], 5)
        self.assertEqual(create.call_args_list[1].kwargs["curve_mesh_size"], 2)
        self.assertEqual(create.call_args_list[0].kwargs["mesh_size"], 3)
        self.assertEqual(create.call_args_list[1].kwargs["mesh_size"], 1)
        self.assertIsNotNone(mesh1)
        self.assertIsNotNone(mesh2)
        self.assertIn("big_frame", nodes)
        self.assertIn("small_frame", nodes)
        self.assertIn("inside_nodes", nodes)

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_rejects_inner_extent_outside_outer_without_meshing(self, create):
        with self.assertRaisesRegex(ValueError, "fully inside"):
            hierarchical_mesh(geomodel(), geomodel_result2=geomodel((5, 12, 2, 8, 2, 8)), mesh_size1=2)
        create.assert_not_called()

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_rejects_equal_extents_without_meshing(self, create):
        with self.assertRaisesRegex(ValueError, "larger"):
            hierarchical_mesh(geomodel(), geomodel_result2=geomodel(), mesh_size1=2)
        create.assert_not_called()

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_rejects_invalid_inner_extent_without_meshing(self, create):
        with self.assertRaisesRegex(ValueError, "invalid min/max"):
            hierarchical_mesh(geomodel(), geomodel_result2=geomodel((2, 2, 2, 8, 2, 8)), mesh_size1=2)
        create.assert_not_called()

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_unstructured_mesh_data")
    def test_rejects_nonfinite_inner_extent_without_meshing(self, create):
        with self.assertRaisesRegex(ValueError, "non-finite"):
            hierarchical_mesh(geomodel(), geomodel_result2=geomodel((2, float("nan"), 2, 8, 2, 8)), mesh_size1=2)
        create.assert_not_called()

    def test_rejects_incompatible_two_model_options(self):
        outer, inner = geomodel(), geomodel((2, 8, 2, 8, 2, 8))
        cases = [
            ({"surface_csv_dir": "surfaces"}, "surface_csv_dir"),
            ({"extent_z": (0, 10)}, "extent_z"),
            ({"extent1": [0, 10, 0, 10, 0, 10]}, "extent1"),
            ({"extent2": [2, 8, 2, 8, 2, 8]}, "extent2"),
        ]
        for kwargs, message in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, message):
                    hierarchical_mesh(outer, geomodel_result2=inner, mesh_size1=2, **kwargs)

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_structured_mesh_data")
    def test_two_models_structured_use_separate_geomodels(self, create):
        outer, inner = geomodel(), geomodel((2, 8, 2, 8, 2, 8))
        create.side_effect = [big_mesh(), small_mesh()]

        mesh1, mesh2, nodes = hierarchical_mesh(
            outer, geomodel_result2=inner, mesh_type="Str",
            refinement1=[2, 2, 2], mesh_devision1=(4, 4),
        )

        self.assertEqual(create.call_count, 2)
        self.assertIs(create.call_args_list[0].args[0], outer)
        self.assertIs(create.call_args_list[1].args[0], inner)
        np.testing.assert_array_equal(create.call_args_list[0].kwargs["extent"], outer.structural_frame.grid.extent)
        np.testing.assert_array_equal(create.call_args_list[1].kwargs["extent"], inner.structural_frame.grid.extent)
        self.assertIsNotNone(mesh1)
        self.assertIsNotNone(mesh2)
        self.assertIn("inside_nodes", nodes)

    @patch("core.hierarchical_simulation.generate_mesh.hierarchical_mesh.create_implicit_structured_mesh")
    def test_two_models_implicit_use_separate_geomodels(self, create):
        outer, inner = geomodel(), geomodel((2, 8, 2, 8, 2, 8))
        create.side_effect = [big_mesh(), small_mesh()]

        mesh1, mesh2, nodes = hierarchical_mesh(
            outer, geomodel_result2=inner, mesh_type="Im",
        )

        self.assertEqual(create.call_count, 2)
        self.assertIs(create.call_args_list[0].args[0], outer)
        self.assertIs(create.call_args_list[1].args[0], inner)
        np.testing.assert_array_equal(create.call_args_list[0].kwargs["extent"], outer.structural_frame.grid.extent)
        np.testing.assert_array_equal(create.call_args_list[1].kwargs["extent"], inner.structural_frame.grid.extent)
        self.assertIsNotNone(mesh1)
        self.assertIsNotNone(mesh2)
        self.assertIn("inside_nodes", nodes)

    def test_rejects_invalid_mesh_sizes(self):
        for size in (0, -1, float("nan"), float("inf")):
            with self.subTest(size=size):
                with self.assertRaisesRegex(ValueError, "mesh_size1 must be a positive"):
                    hierarchical_mesh(geomodel(), geomodel_result2=geomodel((2, 8, 2, 8, 2, 8)), mesh_size1=size)
                with self.assertRaisesRegex(ValueError, "mesh_size2 must be a positive"):
                    hierarchical_mesh(geomodel(), geomodel_result2=geomodel((2, 8, 2, 8, 2, 8)), mesh_size1=2, mesh_size2=size)

    def test_rejects_missing_outer_model(self):
        with self.assertRaisesRegex(ValueError, "outer model"):
            hierarchical_mesh(geomodel_result2=geomodel(), mesh_size1=2)

if __name__ == "__main__":
    unittest.main()
