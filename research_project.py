"""Replicates the original algorithm from the paper."""

import numpy as np


def gradient(u):
    """Calculates the gradient of an image.
    u: Input image as an ndarray, shape (H, W)
    Returns:
    gx: Horizontal gradient of the image as an ndarray
    gy: Vertical gradient of the image as an ndarray
    """
    # Initialize both gx and gy as arrays of zeros
    gx = np.zeros_like(u, dtype=float)
    gy = np.zeros_like(u, dtype=float)

    # Calculate the horizontal gradient
    gx[:, :-1] = u[:, 1:] - u[:, :-1]

    # Calcualte the vertical gradient
    gy[:-1, :] = u[1:, :] - u[:-1, :]

    return gx, gy


def divergence(p):
    pass


def update_p(p, g, tau, l):
    pass


def chambolle_denoise(g):
    pass


def denoise_with_noise_constraint(g, sigma):
    pass
