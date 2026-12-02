"""Visualizes the results of the algorithm."""

import numpy as np

import matplotlib.pyplot as plt

from skimage.data import camera
from skimage.transform import resize

from research_project import chambolle_denoise, estimate_sigma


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


if __name__ == "__main__":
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

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(clean, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original")

    axes[1].imshow(noisy, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Noisy")

    axes[2].imshow(denoised, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("Denoised")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.show()

    # Plot showing the before/after test images from the project brief

    clean, noisy = make_image(seed=42, size=96, sigma=0.1)
    sigma_est = estimate_sigma(noisy)

    denoised = chambolle_denoise(noisy, lam=0.05, tau=0.125, eps=1e-5, max_iter=500)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    for ax, image, title in zip(
        axes, [clean, noisy, denoised], ["Clean image", "Noisy image", "Denoised image"]
    ):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.show()

    print(f"True noise sigma:     0.1")
    print(f"Estimated noise sigma: {sigma_est:.4f}")
    print(f"Noisy MSE:             {np.mean((noisy-clean)**2):.6f}")
    print(f"Denoised MSE:          {np.mean((denoised-clean)**2):.6f}")
