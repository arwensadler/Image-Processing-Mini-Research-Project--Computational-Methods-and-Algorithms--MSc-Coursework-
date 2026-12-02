"""Tests 20 images at three different noise levels to evaluate the alpha and
lambda values selected based on tune_alpha.py and tune_lambda.py.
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

# Parameters selected using validation data.
FIXED_LAM = 0.18
ADAPTIVE_ALPHA = 7.8

NOISE_LEVELS = [0.05, 0.10, 0.20]
TEST_SEEDS = range(200, 220)

# Stopping parameters (same for both methods).
EPS = 1e-5
MAX_ITER = 4000

RUNTIME_REPEATS = 3
rng = np.random.default_rng(12345)


def timed_run(method, noisy):
    """Run a method repeatedly and return output, iterations, and median
    runtime.
    """
    times = []
    result = None

    for _ in range(RUNTIME_REPEATS):
        start = time.perf_counter()
        result, iterations = method(noisy)
        times.append(time.perf_counter() - start)

    return result, iterations, np.median(times)


def bootstrap_ci(differences, n_boot=10000):
    """Bootstrap 95% CI for the mean paired difference."""
    differences = np.asarray(differences)
    n = len(differences)

    samples = rng.choice(differences, size=(n_boot, n), replace=True)

    means = np.mean(samples, axis=1)

    return np.percentile(means, [2.5, 97.5])


def stratified_bootstrap_ci(groups, n_boot=10000):
    """Bootstrap a 95% CI while preserving each noise-level group."""
    groups = [np.asarray(group) for group in groups]

    bootstrap_means = np.empty(n_boot)

    for i in range(n_boot):
        group_means = []

        for group in groups:
            sample = rng.choice(group, size=len(group), replace=True)
            group_means.append(np.mean(sample))

        bootstrap_means[i] = np.mean(group_means)

    return np.percentile(bootstrap_means, [2.5, 97.5])


if __name__ == "__main__":
    # Warm-up runs, using a separate development image.
    _, warmup_noisy = make_image(seed=999, size=96, sigma=0.1)

    chambolle_denoise(warmup_noisy, lam=FIXED_LAM, eps=EPS, max_iter=MAX_ITER)
    chambolle_denoise_adaptive(
        warmup_noisy, alpha=ADAPTIVE_ALPHA, eps=EPS, max_iter=MAX_ITER
    )

    results = {}

    for sigma in NOISE_LEVELS:
        fixed_mses = []
        adaptive_mses = []
        fixed_psnrs = []
        adaptive_psnrs = []
        fixed_times = []
        adaptive_times = []
        fixed_iterations = []
        adaptive_iterations = []
        paired_differences = []

        for seed in TEST_SEEDS:
            clean, noisy = make_image(seed=seed, size=96, sigma=sigma)

            fixed_result, fixed_count, fixed_time = timed_run(
                lambda image: chambolle_denoise(
                    image,
                    lam=FIXED_LAM,
                    eps=EPS,
                    max_iter=MAX_ITER,
                    return_iterations=True,
                ),
                noisy,
            )

            adaptive_result, adaptive_count, adaptive_time = timed_run(
                lambda image: chambolle_denoise_adaptive(
                    image,
                    alpha=ADAPTIVE_ALPHA,
                    eps=EPS,
                    max_iter=MAX_ITER,
                    return_iterations=True,
                ),
                noisy,
            )

            mse_fixed = mean_squared_error(clean, fixed_result)
            mse_adaptive = mean_squared_error(clean, adaptive_result)

            fixed_mses.append(mse_fixed)
            adaptive_mses.append(mse_adaptive)

            fixed_psnrs.append(peak_signal_to_noise_ratio(clean, fixed_result))
            adaptive_psnrs.append(peak_signal_to_noise_ratio(clean, adaptive_result))

            fixed_times.append(fixed_time)
            adaptive_times.append(adaptive_time)

            fixed_iterations.append(fixed_count)
            adaptive_iterations.append(adaptive_count)

            # Negative means adaptive has lower MSE.
            paired_differences.append(mse_adaptive - mse_fixed)

        ci_low, ci_high = bootstrap_ci(paired_differences)

        results[sigma] = paired_differences

        print(f"\nNoise sigma = {sigma:.2f}")
        print(f"Fixed MSE:    {np.mean(fixed_mses):.6f}")
        print(f"Adaptive MSE: {np.mean(adaptive_mses):.6f}")
        print(f"Fixed PSNR:   {np.mean(fixed_psnrs):.2f} dB")
        print(f"Adaptive PSNR:{np.mean(adaptive_psnrs):.2f} dB")
        print(
            "Mean paired MSE difference "
            "(adaptive - fixed): "
            f"{np.mean(paired_differences):.6f}"
        )
        print(f"95% bootstrap CI: [{ci_low:.6f}, {ci_high:.6f}]")
        print(
            f"Fixed iterations:    mean={np.mean(fixed_iterations):.1f}, "
            f"min={np.min(fixed_iterations)}, max={np.max(fixed_iterations)}"
        )

        print(
            f"Adaptive iterations: mean={np.mean(adaptive_iterations):.1f}, "
            f"min={np.min(adaptive_iterations)}, max={np.max(adaptive_iterations)}"
        )

        print(f"Maximum iteration cap: {MAX_ITER}")
        print(f"Fixed median runtime: " f"{np.median(fixed_times):.4f} s")
        print(f"Adaptive median runtime: " f"{np.median(adaptive_times):.4f} s")

    # Overall paired difference across all 60 test cases.
    all_groups = [np.asarray(results[sigma]) for sigma in NOISE_LEVELS]

    all_differences = np.concatenate(all_groups)

    ci_low, ci_high = stratified_bootstrap_ci(all_groups)

    print("\nOverall results across 60 paired cases")
    print(f"Mean paired MSE difference: {np.mean(all_differences):.6f}")
    print(f"95% stratified bootstrap CI: [{ci_low:.6f}, {ci_high:.6f}]")
