"""Runs an experiment to evaluate the effectiveness of the project
implementation.
"""

import time
import numpy as np

from research_project import (
    chambolle_denoise,
    chambolle_denoise_adaptive,
    mean_squared_error,
    peak_signal_to_noise_ratio,
)
from visualize_results import make_image

if __name__ == "__main__":

    noise_levels = [0.05, 0.10, 0.20]
    seed = 42

    # Fixed lambda chosen for the baseline.
    fixed_lam = 0.05

    # Adaptive regularization strength.
    alpha = 1.0

    for sigma in noise_levels:
        clean, noisy = make_image(seed=seed, size=96, sigma=sigma)

        start = time.perf_counter()
        fixed_result = chambolle_denoise(noisy, lam=fixed_lam)
        fixed_time = time.perf_counter() - start

        start = time.perf_counter()
        adaptive_result = chambolle_denoise_adaptive(noisy, alpha=alpha)
        adaptive_time = time.perf_counter() - start

        print(f"\nNoise sigma = {sigma:.2f}")

        for name, result, elapsed in [
            ("Fixed", fixed_result, fixed_time),
            ("Adaptive", adaptive_result, adaptive_time),
        ]:
            mse = mean_squared_error(clean, result)
            psnr = peak_signal_to_noise_ratio(clean, result)

            print(
                f"{name:8s} | MSE: {mse:.6f} | "
                f"PSNR: {psnr:.2f} dB | "
                f"Time: {elapsed:.4f} s"
            )
