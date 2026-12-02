"""Iterates through different values of lambda in order to select the best one
for the model. The best lambda from this set of values tested was 0.18.
"""

import numpy as np

from research_project import chambolle_denoise, mean_squared_error
from visualize_results import make_image

if __name__ == "__main__":
    EPS = 1e-5
    MAX_ITER = 4000

    noise_levels = [0.05, 0.10, 0.20]
    validation_seeds = range(100, 105)

    lambda_values = [
        0.005,
        0.01,
        0.02,
        0.05,
        0.10,
        0.14,
        0.15,
        0.16,
        0.18,
        0.2,
        0.22,
        0.24,
        0.26,
        0.3,
        0.5,
        0.75,
        1.0,
    ]

    for lam in lambda_values:
        all_mse = []

        for sigma in noise_levels:
            for seed in validation_seeds:
                clean, noisy = make_image(seed=seed, size=96, sigma=sigma)

                result = chambolle_denoise(
                    noisy,
                    lam=lam,
                    eps=EPS,
                    max_iter=MAX_ITER,
                )

                all_mse.append(mean_squared_error(clean, result))

        print(f"lambda={lam:>5} | " f"mean validation MSE={np.mean(all_mse):.6f}")
