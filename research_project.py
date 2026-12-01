"""Replicates the original algorithm from the paper."""

import numpy as np


def gradient(u):
    """Calculates the gradient of an image.
    u: Input image as an ndarray, shape (H, W)
    Returns:
    a: Vertical forward difference of the image as an ndarray
    b: Horizontal forward difference of the image as an ndarray
    """
    # Initialize both gx and gy as arrays of zeros
    a = np.zeros_like(u, dtype=float)
    b = np.zeros_like(u, dtype=float)

    # Calculate the vertical gradient
    a[:-1] = u[1:] - u[:-1]

    # Calcualte the horizontal gradient
    b[:, :-1] = u[:, 1:] - u[:, :-1]

    return a, b


def divergence(a, b):
    """Calculates the divergence of a 2D vector field.
    a: Vertical component of the vector field, ndarray of shape (H, W)
    b: Horizontal component of the vector filed, ndarray of shape (H, W)
    Returns:
    div: Divergence of the vector field, ndarray of shape (H, W)
    """
    # Make sure px and py have compatible shapes
    assert a.shape == b.shape, "a and b must have the same shape"

    # Initialize the divergence as an array of zeros
    div = np.zeros_like(a, dtype=float)

    # Vertical divergence
    div[:-1] += a[:-1]
    div[1:] -= a[:-1]

    # Horizontal divergence
    div[:, :-1] += b[:, :-1]
    div[:, 1:] -= b[:, :-1]

    return div


def update_p(p, g, tau, l):
    pass


def chambolle_denoise(g):
    pass


def denoise_with_noise_constraint(g, sigma):
    pass
