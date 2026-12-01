import unittest
import numpy as np

from research_project import gradient


class TestGradient(unittest.TestCase):
    def test_gradient_simple_case(self):
        """Test the gradient on a simple 3x3 array."""

        u = np.array([[10, 12, 15], [20, 22, 25], [30, 32, 35]])

        expected_gx = np.array([[2, 3, 0], [2, 3, 0], [2, 3, 0]])

        expected_gy = np.array([[10, 10, 10], [10, 10, 10], [0, 0, 0]])

        gx, gy = gradient(u)

        np.testing.assert_array_equal(gx, expected_gx)
        np.testing.assert_array_equal(gy, expected_gy)


if __name__ == "__main__":
    unittest.main()
