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

        expected_a = np.array([[10, 10, 10], [10, 10, 10], [0, 0, 0]])

        expected_b = np.array([[2, 3, 0], [2, 3, 0], [2, 3, 0]])

        a, b = gradient(u)

        np.testing.assert_array_equal(a, expected_a)
        np.testing.assert_array_equal(b, expected_b)

    # -------------------------------------------------------------------------
    # divergence(px, py)
    # -------------------------------------------------------------------------

    def test_divergence_base_case(self):
        """Test the divergence on a simple vector field."""

        a = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

        b = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]])

        expected_div = np.array([[11, 12, -17], [43, 13, -47], [66, 5, -86]])

        div = divergence(a, b)

        np.testing.assert_array_equal(div, expected_div)

    def test_divergence_mismatched_shapes(self):
        """Test that divergence rejects incompatible vector fields."""

        px = np.zeros((3, 4))
        py = np.zeros((4, 3))

        with self.assertRaises(AssertionError):
            divergence(px, py)


if __name__ == "__main__":
    unittest.main()
