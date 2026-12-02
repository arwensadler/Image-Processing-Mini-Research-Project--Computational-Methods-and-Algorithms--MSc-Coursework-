"""Iterates through different values of alpha in order to select one for the
model. Based on these tested values, alpha == 7.8 performs the best.
"""

import numpy as np

from research_project import (
    chambolle_denoise_adaptive,
    mean_squared_error,
)
from visualize_results import make_image

if __name__ == "__main__":
    EPS = 1e-5
    MAX_ITER = 4000

    noise_levels = [0.05, 0.10, 0.20]
    validation_seeds = range(100, 105)

    alpha_values = [
        1,
        2,
        5,
        7,
        7.5,
        7.6,
        7.7,
        7.8,
        7.9,
        8,
        8.1,
        8.2,
        8.3,
        8.4,
        8.5,
        9,
        10,
        11,
        12,
        13,
        20,
        40,
    ]

    for alpha in alpha_values:
        all_mse = []

        for sigma in noise_levels:
            for seed in validation_seeds:
                clean, noisy = make_image(seed=seed, size=96, sigma=sigma)

                result = chambolle_denoise_adaptive(
                    noisy,
                    alpha=alpha,
                    eps=EPS,
                    max_iter=MAX_ITER,
                )

                all_mse.append(mean_squared_error(clean, result))

        print(f"alpha={alpha:>2} | " f"mean validation MSE={np.mean(all_mse):.6f}")
