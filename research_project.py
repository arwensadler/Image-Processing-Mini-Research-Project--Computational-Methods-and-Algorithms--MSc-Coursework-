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
    # Make sure a and b have compatible shapes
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


def update_p(a, b, g, tau, lam):
    """Performs one iteration of Chambolle's algorithm.
    a: Vertical component of the vector field (ndarray)
    b: Horizontal component of the vector field (ndarray)
    g: Noisy input image (ndarray)
    tau: Step size (float)
    lam: (lambda) Regularisation parameter (float)

    Returns:
    a_new: Updated veritcal component of the vector field (ndarray)
    b_new: Updated horizontal component of the vector field (ndarray)
    """

    # Make sure a, b, and g have compatible shapes
    assert a.shape == b.shape == g.shape, "a, b, and g must have the same shape"

    # Make sure parameters are positive
    assert tau > 0, "tau must be positive"
    assert lam > 0, "lam (lambda) must be positive"

    # Calculate the divergence of the current vector field
    div_p = divergence(a, b)

    # Calculate the gradient of (div(p) - g/lambda)
    q_a, q_b = gradient(div_p - g / lam)

    # Calculate the magnitude of the gradient
    magnitude = np.sqrt(q_a**2 + q_b**2)

    # Update both components of the vector field
    a_new = (a + tau * q_a) / (1 + tau * magnitude)
    b_new = (b + tau * q_b) / (1 + tau * magnitude)

    return a_new, b_new


def chambolle_denoise(
    g, lam, tau=0.125, eps=1e-5, max_iter=500, return_iterations=False
):
    """Implements the Chambolle denoising algorithm.
    1. Initializes the dual vector field a, b to zero
    2. Repeatedly calls update_p() to refine the vector field
    3. Stops when the relative Frobenius-norm change between consecutive
       reconstructed images is below eps, or max_iter is reached.
    4. Reconstructs the denoised image from the final vector field.

    The relative change is calculated as:

        ||u_new - u_old||_F / (||u_old||_F + 1e-12)


    g: Noisy input image, 2D ndarray.
    lam: (lambda) Regularisation parameter, float.
    tau: Step size, float. (Paper says <= 1/8th)
    eps: Convergence tolerance, float.
    max_iter: Maximum number of iterations, int.
    return_iterations: whether or not to return the number of iterations, Bool.

    Returns:
    u: Denoised image (2D ndarray.)
    Also returns iterations: int, number of iterations, if return_iterations is
        True.
    """
    g = np.asarray(g, dtype=float)

    assert g.ndim == 2, "g (input image) must be a 2D array."
    assert lam > 0, "lam (lambda) must be positive."
    assert 0 < tau <= 1 / 8, "tau must be in (0, 1/8)."
    assert eps > 0, "eps (tolerance) must be positive."
    assert max_iter > 0, "max_iter must be positive."

    # Initialize the vector field
    a = np.zeros_like(g)
    b = np.zeros_like(g)

    # Initialize the iteration count
    iterations = 0

    # Iteratively update the vector field
    for _ in range(max_iter):
        a_new, b_new = update_p(a, b, g, tau, lam)

        # Measure the change in the reconstructed image between iterations
        u_old = g - lam * divergence(a, b)
        u_new = g - lam * divergence(a_new, b_new)

        delta = np.linalg.norm(u_new - u_old) / (np.linalg.norm(u_old) + 1e-12)

        # Update the vector fields
        a = a_new
        b = b_new

        iterations = iterations + 1

        # Stop if the change is small enough
        if delta < eps:
            break

    # Reconstruct the denoised image
    u = g - lam * divergence(a, b)

    if return_iterations:
        return u, iterations

    return u


# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------


def mean_squared_error(clean, reconstructed):
    """Calculates the MSE of the input image (before noise is added) and the
    output.
    """
    assert clean.shape == reconstructed.shape, "Images must have the same shape"

    return np.mean((reconstructed - clean) ** 2)


def peak_signal_to_noise_ratio(clean, reconstructed):
    """Calculates the PSNR of the input image (before noise is added) and the
    output. (Higher PSNR is better.)
    """
    mse = mean_squared_error(clean, reconstructed)

    if mse == 0:
        return np.inf

    return 10 * np.log10(1 / mse)


def tv_objective(u, noisy, lam):
    """
    Calculate the TV denoising objective:
        F(u) = 0.5 * ||u - noisy||_F^2 + lam * TV(u)

    u: reconstructed image
    noisy: observed noisy image
    lam: regularization parameter
    """
    a, b = gradient(u)

    tv = np.sum(np.sqrt(a**2 + b**2))
    data_term = 0.5 * np.sum((u - noisy) ** 2)

    return data_term + lam * tv


# -----------------------------------------------------------------------------
# Extended Implementation
# -----------------------------------------------------------------------------


def estimate_sigma(noisy):
    """Estimates the value for sigma.
    noisy: ndarray of the noisy input image.
    Returns the signma estimate (float).
    """
    usable = 2 * (noisy.shape[1] // 2)

    differences = (noisy[:, 1:usable:2] - noisy[:, :usable:2]) / np.sqrt(2.0)

    centre = np.median(differences)
    mad = np.median(np.abs(differences - centre))

    return mad / 0.67449


def chambolle_denoise_adaptive(
    noisy, alpha, tau=0.125, eps=1e-5, max_iter=500, return_iterations=False
):
    """Selects a lambda value based on sigma estimate from the noisy input
    image, and uses that lambda to compute the Chambolle denoising algorithm.
    noisy: ndarray of the noisy input image
    alpha:
    tau: Step size, float.
    eps: Tolerance, float.
    max_iter: maximum number of iterations, int.
    return_iterations: whether or not to return the number of iterations, Bool.

    Returns the denoised image (ndarray).
    Also returns iterations: int, number of iterations, if return_iterations is
        True.
    """
    sigma_hat = estimate_sigma(noisy)
    lam = alpha * sigma_hat**2

    denoised = chambolle_denoise(
        noisy,
        lam=lam,
        tau=tau,
        eps=eps,
        max_iter=max_iter,
        return_iterations=return_iterations,
    )

    return denoised
