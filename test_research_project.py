import unittest
import numpy as np

from research_project import gradient, divergence


class TestProject(unittest.TestCase):
    # -------------------------------------------------------------------------
    # gradient(u)
    # -------------------------------------------------------------------------
    def test_gradient_simple_case(self):
        """Test the gradient on a simple 3x3 array."""

        u = np.array([[10, 12, 15], [20, 22, 25], [30, 32, 35]])

        expected_gx = np.array([[2, 3, 0], [2, 3, 0], [2, 3, 0]])

        expected_gy = np.array([[10, 10, 10], [10, 10, 10], [0, 0, 0]])

        gx, gy = gradient(u)

        np.testing.assert_array_equal(gx, expected_gx)
        np.testing.assert_array_equal(gy, expected_gy)

    # -------------------------------------------------------------------------
    # divergence(px, py)
    # -------------------------------------------------------------------------

    def test_divergence_base_case(self):
        """Test the divergence on a simple vector field."""

        px = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

        py = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]])

        expected_div = np.array([[11, 21, 31], [34, 31, 31], [37, 31, 31]])

        div = divergence(px, py)

        np.testing.assert_array_equal(div, expected_div)

    def test_divergence_mismatched_shapes(self):
        """Test that divergence rejects incompatible vector fields."""

        px = np.zeros((3, 4))
        py = np.zeros((4, 3))

        with self.assertRaises(AssertionError):
            divergence(px, py)


if __name__ == "__main__":
    unittest.main()
