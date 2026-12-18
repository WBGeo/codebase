
import unittest

import numpy as np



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
