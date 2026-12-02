"""Visualizes the results of the algorithm."""

import numpy as np

import matplotlib.pyplot as plt

from skimage.data import camera
from skimage.transform import resize

from research_project import (
    chambolle_denoise,
    estimate_sigma,
    chambolle_denoise_adaptive,
    mean_squared_error,
    peak_signal_to_noise_ratio,
    tv_objective,
)

# Parameters selected using validation data.
FIXED_LAM = 0.18
ADAPTIVE_ALPHA = 7.8

# Use the same stopping settings as the final test.
EPS = 1e-5
MAX_ITER = 4000


def make_image(seed, size=96, sigma=0.1):
    """Makes an example image with shapes for evaluating algorithm performance.
    seed: random seed (int) for reproducible results.
    size: The size the image should be (int)
    sigma: The amount of noise that should be added (float)
    """
    rng = np.random.default_rng(seed)
    clean = np.full((size, size), 0.15)

    yy, xx = np.mgrid[:size, :size]

    for _ in range(4):
        row, col = rng.integers(0, size - 20, size=2)
        height, width = rng.integers(10, 22, size=2)

        clean[row : row + height, col : col + width] = rng.uniform(0.3, 0.9)

    for _ in range(2):
        cy, cx = rng.integers(15, size - 15, size=2)
        radius = rng.integers(6, 14)

        mask = (yy - cy) ** 2 + (xx - cx) ** 2 < radius**2
        clean[mask] = rng.uniform(0.3, 0.9)

    noisy = clean + sigma * rng.normal(size=clean.shape)

    return clean, noisy


def denoise_both(noisy):
    """Run fixed and adaptive denoising with identical stopping settings.

    Returns:
        fixed: Fixed-lambda reconstruction.
        adaptive: Adaptive reconstruction.
        fixed_iterations: Number of fixed-method iterations.
        adaptive_iterations: Number of adaptive-method iterations.
        sigma_hat: Estimated noise standard deviation.
        adaptive_lam: Regularisation parameter used by the adaptive method.
    """
    sigma_hat = estimate_sigma(noisy)
    adaptive_lam = ADAPTIVE_ALPHA * sigma_hat**2

    fixed, fixed_iterations = chambolle_denoise(
        noisy,
        lam=FIXED_LAM,
        eps=EPS,
        max_iter=MAX_ITER,
        return_iterations=True,
    )

    adaptive, adaptive_iterations = chambolle_denoise_adaptive(
        noisy,
        alpha=ADAPTIVE_ALPHA,
        eps=EPS,
        max_iter=MAX_ITER,
        return_iterations=True,
    )

    return (
        fixed,
        adaptive,
        fixed_iterations,
        adaptive_iterations,
        sigma_hat,
        adaptive_lam,
    )


def print_comparison(
    clean, noisy, fixed, adaptive, fixed_iterations, adaptive_iterations
):
    """Print reconstruction quality and iteration counts."""
    mse_noisy = mean_squared_error(clean, noisy)
    mse_fixed = mean_squared_error(clean, fixed)
    mse_adaptive = mean_squared_error(clean, adaptive)

    print(f"Noisy MSE:    {mse_noisy:.6f}")
    print(f"Fixed MSE:    {mse_fixed:.6f}")
    print(f"Adaptive MSE: {mse_adaptive:.6f}")

    print(f"Noisy PSNR:    {peak_signal_to_noise_ratio(clean, noisy):.2f} dB")
    print(f"Fixed PSNR:    {peak_signal_to_noise_ratio(clean, fixed):.2f} dB")
    print(f"Adaptive PSNR: {peak_signal_to_noise_ratio(clean, adaptive):.2f} dB")

    print(f"Fixed iterations:    {fixed_iterations} " f"(cap = {MAX_ITER})")
    print(f"Adaptive iterations: {adaptive_iterations} " f"(cap = {MAX_ITER})")


def plot_synthetic_test(seed=42, sigma=0.1):
    """Compare both methods on a synthetic image containing simple shapes."""
    clean, noisy = make_image(seed=seed, size=96, sigma=sigma)

    (
        fixed,
        adaptive,
        fixed_iterations,
        adaptive_iterations,
        sigma_hat,
        adaptive_lam,
    ) = denoise_both(noisy)

    print("\nSynthetic image comparison")
    print("--------------------------")
    print(f"True noise sigma:      {sigma:.4f}")
    print(f"Estimated noise sigma: {sigma_hat:.4f}")
    print(f"Fixed lambda:          {FIXED_LAM:.4f}")
    print(f"Adaptive lambda:       {adaptive_lam:.4f}")

    print_comparison(
        clean, noisy, fixed, adaptive, fixed_iterations, adaptive_iterations
    )

    images = [
        (clean, "Clean reference"),
        (noisy, "Noisy image"),
        (fixed, f"Fixed lambda = {FIXED_LAM}"),
        (adaptive, f"Adaptive alpha = {ADAPTIVE_ALPHA}"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))

    for ax, (image, title) in zip(axes, images):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")

    fig.suptitle("TV denoising: synthetic image")
    plt.tight_layout()
    plt.show()


def plot_camera_test(sigma=0.08):
    """Demonstrate both methods on a real grayscale image.

    Gaussian noise is added to the camera image. The original image is
    retained as ground truth for this controlled demonstration.
    """
    clean = resize(camera(), (128, 128), anti_aliasing=True)
    clean = clean.astype(float)
    clean /= clean.max()

    rng = np.random.default_rng(42)
    noisy = clean + rng.normal(0, sigma, size=clean.shape)

    (
        fixed,
        adaptive,
        fixed_iterations,
        adaptive_iterations,
        sigma_hat,
        adaptive_lam,
    ) = denoise_both(noisy)

    print("\nCamera image comparison")
    print("-----------------------")
    print(f"True noise sigma:      {sigma:.4f}")
    print(f"Estimated noise sigma: {sigma_hat:.4f}")
    print(f"Fixed lambda:          {FIXED_LAM:.4f}")
    print(f"Adaptive lambda:       {adaptive_lam:.4f}")

    print_comparison(
        clean, noisy, fixed, adaptive, fixed_iterations, adaptive_iterations
    )

    images = [
        (clean, "Clean reference"),
        (noisy, "Noisy image"),
        (fixed, "Fixed method"),
        (adaptive, "Adaptive method"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))

    for ax, (image, title) in zip(axes, images):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")

    fig.suptitle("TV denoising: camera image")
    plt.tight_layout()
    plt.show()


def make_texture_image(seed, size=96, sigma=0.1, square_size=3):
    """Create a synthetic image with a checkerboard texture and Gaussian noise."""
    assert size > 0
    assert sigma >= 0
    assert square_size > 0

    # Start with the same type of synthetic image as the guide.
    clean, _ = make_image(seed=seed, size=size, sigma=0.0)

    # Define a square region in the middle of the image.
    y0, y1 = size // 3, 2 * size // 3
    x0, x1 = size // 3, 2 * size // 3

    yy, xx = np.mgrid[y0:y1, x0:x1]

    checkerboard = (yy // square_size + xx // square_size) % 2

    # Use two grayscale intensities for the checkerboard.
    clean[y0:y1, x0:x1] = np.where(checkerboard == 0, 0.25, 0.75)

    # Add fresh Gaussian noise using a reproducible seed.
    rng = np.random.default_rng(seed + 10_000)
    noisy = clean + sigma * rng.normal(size=clean.shape)

    return clean, noisy


def plot_texture_test():
    """Show the checkerboard textured image to see algorithm performance."""
    clean, noisy = make_texture_image(
        seed=500,
        size=96,
        sigma=0.1,
        square_size=3,
    )

    (
        fixed,
        adaptive,
        fixed_iterations,
        adaptive_iterations,
        sigma_hat,
        adaptive_lam,
    ) = denoise_both(noisy)

    print("\nCheckerboard texture stress test")
    print("--------------------------------")
    print(f"Estimated noise sigma: {sigma_hat:.4f}")
    print(f"Fixed lambda:          {FIXED_LAM:.4f}")
    print(f"Adaptive lambda:       {adaptive_lam:.4f}")

    print_comparison(
        clean, noisy, fixed, adaptive, fixed_iterations, adaptive_iterations
    )

    # Compare each method's objective using its own lambda.
    objective_noisy_fixed = tv_objective(noisy, noisy, FIXED_LAM)
    objective_fixed = tv_objective(fixed, noisy, FIXED_LAM)

    objective_noisy_adaptive = tv_objective(noisy, noisy, adaptive_lam)
    objective_adaptive = tv_objective(adaptive, noisy, adaptive_lam)

    print("\nTV objective comparison:")
    print(
        f"Fixed: noisy = {objective_noisy_fixed:.4f}, "
        f"denoised = {objective_fixed:.4f}"
    )
    print(
        f"Adaptive: noisy = {objective_noisy_adaptive:.4f}, "
        f"denoised = {objective_adaptive:.4f}"
    )

    images = [
        (clean, "Clean reference"),
        (noisy, "Noisy image"),
        (fixed, "Fixed method"),
        (adaptive, "Adaptive method"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))

    for ax, (image, title) in zip(axes[0], images):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")

    # Zoom in on the central checkerboard region.
    crop = np.s_[32:64, 32:64]

    for ax, (image, _) in zip(axes[1], images):
        ax.imshow(image[crop], cmap="gray", vmin=0, vmax=1)
        ax.set_title("Texture detail")
        ax.axis("off")

    fig.suptitle("TV denoising: checkerboard stress test")
    plt.tight_layout()
    plt.show()


# def plot_texture_test():
#     """Show the checkerboard textured image to see algorithm performance."""
#     # Generate the same clean/noisy texture image
#     clean, noisy = make_texture_image(
#         seed=500,
#         size=96,
#         sigma=0.1,
#     )

#     # Use parameters selected on the validation images
#     fixed, fixed_iterations = chambolle_denoise(
#         noisy, lam=0.18, max_iter=4000, return_iterations=True
#     )

#     adaptive, adaptive_iterations = chambolle_denoise_adaptive(
#         noisy, alpha=7.8, max_iter=4000, return_iterations=True
#     )

#     print(f"\nIteration counts:")
#     print(f"Fixed: {fixed_iterations}")
#     print(f"Adaptive: {adaptive_iterations}")

#     # Calculate MSE against the clean reference
#     mse_noisy = np.mean((noisy - clean) ** 2)
#     mse_fixed = np.mean((fixed - clean) ** 2)
#     mse_adaptive = np.mean((adaptive - clean) ** 2)

#     print(f"Noisy image MSE:    {mse_noisy:.6f}")
#     print(f"Fixed method MSE:   {mse_fixed:.6f}")
#     print(f"Adaptive method MSE: {mse_adaptive:.6f}")

#     images = [
#         (clean, "Clean reference"),
#         (noisy, "Noisy image"),
#         (fixed, "Fixed lambda = 0.18"),
#         (adaptive, "Adaptive alpha = 7.8"),
#     ]

#     fig, axes = plt.subplots(2, 4, figsize=(14, 7))

#     # Show the full images in the first row
#     for ax, (image, title) in zip(axes[0], images):
#         ax.imshow(image, cmap="gray", vmin=0, vmax=1)
#         ax.set_title(title)
#         ax.axis("off")

#     # Zoom in on the checkerboard region in the second row
#     crop = np.s_[32:64, 32:64]

#     for ax, (image, title) in zip(axes[1], images):
#         ax.imshow(image[crop], cmap="gray", vmin=0, vmax=1)
#         ax.set_title("Texture detail")
#         ax.axis("off")

#     plt.tight_layout()
#     plt.show()

#     # Regularization parameters for each method
#     lam_fixed = 0.18

#     sigma_hat = estimate_sigma(noisy)
#     lam_adaptive = 7.8 * sigma_hat**2

#     # Objective of the noisy image itself
#     objective_noisy_fixed = tv_objective(noisy, noisy, lam_fixed)

#     objective_noisy_adaptive = tv_objective(noisy, noisy, lam_adaptive)

#     # Objective of each reconstructed image
#     objective_fixed = tv_objective(fixed, noisy, lam_fixed)

#     objective_adaptive = tv_objective(adaptive, noisy, lam_adaptive)

#     print("\nTV objective comparison:")
#     print(
#         f"Fixed: noisy = {objective_noisy_fixed:.4f}, "
#         f"denoised = {objective_fixed:.4f}"
#     )
#     print(
#         f"Adaptive: noisy = {objective_noisy_adaptive:.4f}, "
#         f"denoised = {objective_adaptive:.4f}"
#     )


if __name__ == "__main__":
    plot_synthetic_test()
    plot_camera_test()
    plot_texture_test()
