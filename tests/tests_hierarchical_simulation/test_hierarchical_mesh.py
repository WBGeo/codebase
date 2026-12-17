
import unittest
from types import SimpleNamespace

import numpy as np

from core.hierarchical_simulation.generate_mesh.hierarchical_mesh import hierarchical_mesh


def geomodel(extent=(0, 10, 0, 10, 0, 10)):
    grid = SimpleNamespace(extent=extent)
    frame = SimpleNamespace(grid=grid)
    return SimpleNamespace(structural_frame=frame)


def mesh(nodes, point_sets=None):
    return SimpleNamespace(
        nodes=np.asarray(nodes, dtype=float),
        elements=[0],
        point_sets=point_sets or {},
        hierarchy_extent=np.array([0, 10, 0, 10, 0, 10], dtype=float),
        hierarchy_world_to_frame=np.eye(4),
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
    result = mesh(nodes, point_sets=SMALL_POINT_SETS)
    result.hierarchy_extent = np.array([2, 8, 2, 8, 2, 8], dtype=float)
    return result



class TestIndependentHierarchy(unittest.TestCase):
    def test_boundary_contract(self):
        outer, inner = big_mesh(), small_mesh()
        result = hierarchical_mesh(outer, inner)
        self.assertEqual(set(result), {"big_frame", "small_frame", "inside_nodes", "transformation_parameters"})
        for face, ids in SMALL_POINT_SETS.items():
            for frame in ("big_frame", "small_frame"):
                rows = result[frame][face]
                self.assertEqual(rows.shape, (len(ids), 4))
                np.testing.assert_array_equal(rows[:, 0], np.asarray(ids) + 8)
                np.testing.assert_allclose(rows[:, 1:], inner.nodes[ids])
        for frame in ("big_frame", "small_frame"):
            np.testing.assert_array_equal(result["inside_nodes"][frame][:, 0], np.arange(8, 16))

    def test_point_sets_not_coordinate_bounds(self):
        inner = small_mesh(np.vstack([SMALL_NODES, [2, 5, 5]]))
        result = hierarchical_mesh(big_mesh(), inner)
        self.assertEqual(len(result["big_frame"]["left"]), 4)

    def test_independent_transforms_and_no_mutation(self):
        outer, inner = big_mesh(), small_mesh()
        for obj, angle, offset in ((outer, 20, [100, 200, 300]), (inner, 45, [400, 500, 600])):
            a = np.deg2rad(angle)
            matrix = np.eye(4)
            matrix[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
            matrix[:3, 3] = offset
            obj.hierarchy_world_to_frame = matrix
            obj.nodes = obj.nodes @ matrix[:3, :3].T + matrix[:3, 3]
        before = [obj.nodes.copy() for obj in (outer, inner)]
        result = hierarchical_mesh(outer, inner)
        for face, ids in SMALL_POINT_SETS.items():
            np.testing.assert_array_equal(result["big_frame"][face][:, 0], np.asarray(ids) + 8)
            np.testing.assert_allclose(result["big_frame"][face][:, 1:], outer.nodes[np.asarray(ids)+8])
            np.testing.assert_allclose(result["small_frame"][face][:, 1:], inner.nodes[ids])
        for obj, original in zip((outer, inner), before):
            np.testing.assert_array_equal(obj.nodes, original)
        matrices = result["transformation_parameters"]
        np.testing.assert_allclose(matrices["big_to_small_matrix"], inner.hierarchy_world_to_frame @ np.linalg.inv(outer.hierarchy_world_to_frame))

    def test_invalid_extents(self):
        for extent, message in [([5,12,2,8,2,8], "fully inside"), ([0,10,0,10,0,10], "larger"), ([2,2,2,8,2,8], "degenerate"), ([2,np.nan,2,8,2,8], "Invalid hierarchy extent")]:
            with self.subTest(extent=extent):
                inner = small_mesh()
                inner.hierarchy_extent = np.asarray(extent)
                with self.assertRaisesRegex(ValueError, message):
                    hierarchical_mesh(big_mesh(), inner)

    def test_missing_metadata(self):
        inner = small_mesh()
        del inner.hierarchy_extent
        with self.assertRaisesRegex(ValueError, "metadata"):
            hierarchical_mesh(big_mesh(), inner)

    def test_missing_point_sets(self):
        inner = small_mesh()
        inner.point_sets = {}
        with self.assertRaisesRegex(ValueError, "point_sets"):
            hierarchical_mesh(big_mesh(), inner)

    def test_invalid_boundary_ids(self):
        for index in (-1, 8):
            inner = small_mesh()
            inner.point_sets = {"left": [index]}
            with self.assertRaisesRegex(ValueError, "invalid node IDs"):
                hierarchical_mesh(big_mesh(), inner)

    def test_invalid_nodes(self):
        for nodes in ([], [[1, 2]], [[np.nan, 2, 3]]):
            with self.subTest(nodes=nodes):
                with self.assertRaisesRegex(ValueError, "finite N x 3"):
                    hierarchical_mesh(big_mesh(), small_mesh(nodes))

    def test_invalid_transform(self):
        inner = small_mesh()
        inner.hierarchy_world_to_frame = np.eye(3)
        with self.assertRaisesRegex(ValueError, "transformation"):
            hierarchical_mesh(big_mesh(), inner)

    def test_empty_face(self):
        inner = small_mesh()
        inner.point_sets = {"left": [0]}
        result = hierarchical_mesh(big_mesh(), inner)
        self.assertEqual(result["big_frame"]["right"].shape, (0, 4))


class TestEngineeringObjectSelection(unittest.TestCase):
    def test_shared_csv_data_selected_by_level(self):
        from core.meshing_components.explicit.unstructured.hierarchy_support import _for_mesh
        outer, inner = [(0, 0, 0, 10, 10, 10)], [(2, 2, 2, 8, 8, 8)]
        data = {1: outer, 2: inner}
        self.assertIs(_for_mesh(data, 1), outer)
        self.assertIs(_for_mesh(data, 2), inner)
        self.assertEqual(_for_mesh({1: outer}, 2), [])
        self.assertIs(_for_mesh(outer, 2), outer)
        self.assertIs(_for_mesh((outer, inner), 2), inner)

    def test_shared_well_clipped_to_inner_extent(self):
        from core.meshing_components.explicit.unstructured.hierarchy_support import _clip_wells
        clipped = _clip_wells([(0, 5, 5, 10, 5, 5)], [2, 8, 2, 8, 2, 8])
        np.testing.assert_allclose(np.asarray(clipped).reshape(-1, 3), [[2,5,5],[8,5,5]])


if __name__ == "__main__":
    unittest.main()
