"""Visualizes the results of the algorithm."""

import numpy as np

import matplotlib.pyplot as plt

from skimage.data import camera
from skimage.transform import resize

from research_project import chambolle_denoise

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
