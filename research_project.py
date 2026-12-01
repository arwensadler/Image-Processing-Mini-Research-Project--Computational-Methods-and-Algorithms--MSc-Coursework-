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


def divergence(px, py):
    """Calculates the divergence of a 2D vector field.
    px: Horizontal component of the vector field, ndarray of shape (H, W)
    py: Vertical component of the vector filed, ndarray of shape (H, W)
    Returns:
    div: Divergence of the vector field, ndarray of shape (H, W)
    """
    # Make sure px and py have compatible shapes
    assert px.shape == py.shape, "px and py must have the same shape"

    # Initialize the divergence as an array of zeros
    div = np.zeros_like(px, dtype=float)

    # Horizontal divergence
    div[:, 0] = px[:, 0]
    div[:, 1:] = px[:, 1:] - px[:, :-1]

    # Vertical divergence
    div[0, :] += py[0, :]
    div[1:, :] += py[1:, :] - py[:-1, :]

    return div


def update_p(p, g, tau, l):
    pass


def chambolle_denoise(g):
    pass


def denoise_with_noise_constraint(g, sigma):
    pass
