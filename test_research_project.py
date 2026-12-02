import unittest
import numpy as np

from skimage.data import camera
from skimage.transform import resize

from research_project import (
    gradient,
    divergence,
    update_p,
    chambolle_denoise,
    mean_squared_error,
    peak_signal_to_noise_ratio,
    chambolle_denoise_adaptive,
    estimate_sigma,
)
from visualize_results import make_image, make_texture_image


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

    def test_gradient_divergence_adjoint(self):
        """Test that divergence is the negative adjoint of gradient."""
        rng = np.random.default_rng(42)

        u = rng.normal(size=(5, 6))
        a = rng.normal(size=(5, 6))
        b = rng.normal(size=(5, 6))

        grad_a, grad_b = gradient(u)
        div_ab = divergence(a, b)

        left = np.sum(grad_a * a + grad_b * b)
        right = -np.sum(u * div_ab)

        self.assertAlmostEqual(left, right, places=10)

    # -------------------------------------------------------------------------
    # update_p(a, b, g, tau, lam)
    # -------------------------------------------------------------------------
    def test_update_p_base_case(self):
        """Test the base case of update_p."""
        g = np.array([[1.0, 2.0], [3.0, 4.0]])

        a = np.zeros_like(g)
        b = np.zeros_like(g)

        tau = 0.1
        lam = 1.0

        a_new, b_new = update_p(a, b, g, tau, lam)

        expected_a = np.array([[-0.16345120047, -0.166666667], [0.0, 0.0]])

        expected_b = np.array([[-0.08172560023, 0.0], [-0.090909091, 0.0]])

        np.testing.assert_allclose(a_new, expected_a, atol=1e-8)
        np.testing.assert_allclose(b_new, expected_b, atol=1e-8)

    def test_update_p_shapes(self):
        """Test that the shapes of the output match the shapes of the input."""
        g = np.ones((4, 6))
        a = np.zeros_like(g)
        b = np.zeros_like(g)

        a_new, b_new = update_p(a, b, g, 0.1, 1.0)

        self.assertEqual(a_new.shape, g.shape)
        self.assertEqual(b_new.shape, g.shape)

    def test_update_p_finite_values(self):
        """Test that update_p produces finite values."""
        g = np.random.default_rng(0).normal(size=(4, 6))
        a = np.zeros_like(g)
        b = np.zeros_like(g)

        a_new, b_new = update_p(a, b, g, 0.1, 1.0)

        self.assertTrue(np.all(np.isfinite(a_new)))
        self.assertTrue(np.all(np.isfinite(b_new)))

    def test_update_p_invalid_shapes(self):
        """Test that update_p rejects invalid input shapes."""
        g = np.ones((4, 6))
        a = np.zeros((4, 6))
        b = np.zeros((6, 4))

        with self.assertRaises(AssertionError):
            update_p(a, b, g, 0.1, 1.0)

    # -------------------------------------------------------------------------
    # chambolle_denoise(g, lam, tau, esp, max_iter)
    # -------------------------------------------------------------------------
    def test_chambolle_denoise_constant_image(self):
        """Test chambolle denoising for an image of identical pixels."""
        g = np.full((4, 5), 7.0)

        u = chambolle_denoise(g, lam=1.0)

        np.testing.assert_allclose(u, g, atol=1e-10)

    def test_chambolle_denoise_real_image(self):
        """Tests chambolle denoising for a real image."""
        # Load a real grayscale image and resize it
        clean = resize(camera(), (128, 128), anti_aliasing=True)
        clean = clean.astype(float)
        clean /= clean.max()

        # Add Gaussian noise
        rng = np.random.default_rng(42)
        noisy = clean + rng.normal(0, 0.08, size=clean.shape)
        noisy = np.clip(noisy, 0, 1)

        # Denoise the image
        denoised = chambolle_denoise(noisy, lam=0.05)

        # Check output properties
        self.assertEqual(denoised.shape, clean.shape)
        self.assertTrue(np.all(np.isfinite(denoised)))

        # Check that the image is less noisy
        mse_noisy = np.mean((noisy - clean) ** 2)
        mse_denoised = np.mean((denoised - clean) ** 2)

        self.assertLess(mse_denoised, mse_noisy)

    def test_chambolle_denoise_brief_image(self):
        """Test the Chambolle denoising algorithm on a generated image using
        the function from the project brief.
        """
        # Generate the image from the project brief
        clean, noisy = make_image(seed=42, size=96, sigma=0.1)

        # Estimate the noise level
        sigma_est = estimate_sigma(noisy)

        # Denoise the image
        denoised = chambolle_denoise(noisy, lam=0.05, tau=0.125, eps=1e-5, max_iter=500)

        # Check output properties
        self.assertEqual(denoised.shape, clean.shape)
        self.assertTrue(np.all(np.isfinite(denoised)))

        # Check that denoising improves reconstruction
        mse_noisy = np.mean((noisy - clean) ** 2)
        mse_denoised = np.mean((denoised - clean) ** 2)

        self.assertLess(mse_denoised, mse_noisy)

        # Check that the noise estimate is reasonably close
        self.assertAlmostEqual(sigma_est, 0.1, delta=0.03)

    # -------------------------------------------------------------------------
    # Test Evaluation Metrics
    # -------------------------------------------------------------------------

    def test_mean_squared_error(self):
        """Test the MSE evaluation function."""
        clean = np.array([[0.0, 1.0], [0.0, 1.0]])

        reconstructed = np.array([[0.0, 0.5], [0.5, 1.0]])

        self.assertAlmostEqual(mean_squared_error(clean, reconstructed), 0.125)

    def test_psnr(self):
        """Test the PSNR evaluation function."""
        clean = np.zeros((2, 2))
        reconstructed = np.full((2, 2), 0.1)

        expected = 10 * np.log10(100)

        self.assertAlmostEqual(
            peak_signal_to_noise_ratio(clean, reconstructed), expected
        )

    def test_psnr_exact_match(self):
        clean = np.zeros((2, 2))

        self.assertEqual(peak_signal_to_noise_ratio(clean, clean), np.inf)

    # -------------------------------------------------------------------------
    # Test chambolle_denoise_adaptive(noisy, alpha, tau, eps, max_iter)
    # -------------------------------------------------------------------------

    def test_adaptive_denoise_output(self):
        """Tests Chambolle denoising with adaptive lambda selection."""
        clean, noisy = make_image(seed=42, size=96, sigma=0.1)

        denoised = chambolle_denoise_adaptive(noisy, alpha=1.0)

        self.assertEqual(denoised.shape, clean.shape)
        self.assertTrue(np.all(np.isfinite(denoised)))

    # -------------------------------------------------------------------------
    # Test make_texture_image()
    # -------------------------------------------------------------------------

    def test_make_texture_image(self):
        """Test the results of a generated image with a checkerboard pattern."""
        clean, noisy = make_texture_image(seed=500, size=96, sigma=0.1)

        self.assertEqual(clean.shape, (96, 96))
        self.assertEqual(noisy.shape, (96, 96))

        self.assertTrue(np.all(np.isfinite(clean)))
        self.assertTrue(np.all(np.isfinite(noisy)))

        # The checkerboard should contain both intensity levels.
        texture = clean[32:64, 32:64]

        self.assertTrue(np.any(texture == 0.25))
        self.assertTrue(np.any(texture == 0.75))


if __name__ == "__main__":
    unittest.main()
