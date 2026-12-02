# Total Variation Image Denoising
## Overview

This project implements grayscale image denoising using **isotropic total variation (TV) minimization**, as described in A. Chambolle's 2004 paper, *An Algorithm for Total Variation Minimization and Applications*.

This project on image processing was done as part of coursework for Computational Methods and Algorithms at Trinity College Dublin. I took this course while completing a MSc in Electronic Information Engineering (Computational Engineering strand).

The objective is to recover a clean image (u) from a noisy observation (f) by minimizing

$$
F(u)=\frac{1}{2}|u-f|_F^2+\lambda TV(u).
$$

The first term encourages the reconstructed image to remain close to the observation. The TV term encourages piecewise-smooth images while preserving important edges.

The baseline is Chambolle's dual fixed-point algorithm. The project introduces a noise-adaptive regularization method that estimates the noise standard deviation from the noisy image and sets

$$
\lambda=\alpha\hat{\sigma}^2.
$$

The fixed and adaptive methods are evaluated on the same synthetic images using reconstruction error, PSNR, iteration count and runtime.

## Methods
### Baseline: Fixed Regularization
The baseline implements Chambolle's dual fixed-point iteration using the paper's discrete gradient and divergence operators.

The dual vector field is initialized to zero. At each iteration, the field is updated and the denoised image is reconstructed from the divergence of the updated field.

The baseline uses a fixed regularization parameter:

$$
\lambda=0.18.
$$

### Modification: Noise-Adaptive Regularization
The modified method estimates the noise standard deviation (\hat{\sigma}) from the noisy input using a median absolute deviation (MAD) estimator based on neighboring pixel differences.

The regularization parameter is then selected as

$$
\lambda=\alpha\hat{\sigma}^2,
$$

where ($\alpha$) is selected using validation images. The value used in the final test is

$$
\alpha=7.8.
$$

This modification allows the regularization strength to respond to the estimated noise level rather than using the same ($\lambda$) for every image.

The estimator may be affected by image edges and texture, so the adaptive method is not expected to outperform the fixed method in every condition.

## Repository Contents
| File                 | Description    |
| -------- | ------- |
| research_project.py  | Gradient, divergence, dual update, Chambolle denoising, adaptive denoising and evaluation metrics    |
| test_research_project.py | Unit tests for the algorithm and its properties     |
| visualize_results.py    | Synthetic image generation, checkerboard stress image and visual demonstrations    |
| tune_lambda.py    | Selects the fixed regularisation parameter using validation images    |
| tune_alpha.py     | Selects the adaptive regularisation parameter using validation images |
| final_test.py     | Main quantitative comparison on independent test images               |
| run_experiment.py | Small exploratory comparison on a single seed                         |

## Installation
The project requires Python, NumPy, Matplotlib and scikit-image.

From the project directory, create and activate a virtual environment.
### Windows PowerShell
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy matplotlib scikit-image
```
### macOS or Linux
```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy matplotlib scikit-image
```

## Running the Project
Run commands from the directory containing the Python files.
### Run the unit tests
```
python -m unittest -v
```
The tests check the gradient and divergence operators, dual update, denoising behavior, constant-image preservation, adaptive denoising and evaluation metrics.
### View the denoising demonstrations
```
python visualize_results.py
```
This displays the current real-image demonstration, a synthetic shapes example and the checkerboard texture stress test.

The figures are displayed interactively. Numerical metrics and iteration counts are printed to the console.
### Tune the fixed regularization parameter ($\lambda$)
```
python tune_lambda.py
```
This evaluates candidate values of ($\lambda$) on validation images and prints their mean validation MSE.
### Tune the adaptive parameter ($\alpha$)
```
python tune_alpha.py
```
This evaluates candidate values of ($\alpha$) on validation images and prints their mean validation MSE.
### Run the exploratory experiment
```
python run_experiment.py
```
This script compares fixed and adaptive denoising at three noise levels using a single seed. It is an exploratory demonstration, not the main statistical evaluation.
### Run the final test
```
python final_test.py
```
This evaluates both methods on 60 paired test cases and reports mean MSE, PSNR, paired MSE differences, bootstrap confidence intervals, iteration counts and median runtime.

The final test performs a warm-up run and repeats each denoising call three times for runtime measurement. Runtime results depend on the machine and software environment.

## Experimental Protocol
### Synthetic Data
Synthetic grayscale images are generated using a background, rectangles and disks with different brightness values. Independent additive Gaussian noise is added:

$$
f=u+\epsilon,\qquad
\epsilon_{ij}\sim\mathcal{N}(0,\sigma^2).
$$

The image generator uses NumPy's seeded random number generator, making the images reproducible.

The final test uses three noise levels:

$$
\sigma\in{0.05,0.10,0.20}.
$$
### Validation and Test Data
Validation images use seeds 100–104 at each noise level. These images are used to select ($\lambda$) and ($\alpha$).

The independent final test uses seeds 200–219 at each noise level, giving 20 paired cases per setting and 60 cases in total.

Both methods receive the same noisy image for each paired case.

The tuning scripts and final test use the same relative image-change stopping tolerance of ($10^{-5}$) and maximum iteration count of 4000. The regularization parameters are selected using validation images and then evaluated on independent final-test images.
### Stopping Rule
The algorithm stops when the relative Frobenius-norm change between consecutive reconstructed images is below the tolerance, or when the maximum iteration count is reached.

$$
\frac{|u_{k+1}-u_k|_F}
{|u_k|_F+10^{-12}}<10^{-5}.
$$

The final test uses a maximum of 4000 iterations for both methods. Iteration counts indicate when the chosen stopping tolerance was met or the cap was reached; they do not prove that the exact minimizer has been found.
## Evaluation Metrics
### Mean Squared Error
$$
MSE=\frac{1}{HW}\sum_{i,j}(\hat{u}{ij}-u{ij})^2.
$$

Lower MSE indicates a more accurate reconstruction.
### Peak Signal-to-Noise Ratio (PSNR)
For images with a reference range of ([0,1]),

$$
PSNR=10\log_{10}\left(\frac{1}{MSE}\right).
$$

Higher PSNR indicates a more accurate reconstruction.

### Paried Differences and Uncertainty
The primary comparison is the paired MSE difference:

$$
\Delta MSE=MSE_{\text{adaptive}}-MSE_{\text{fixed}}.
$$

A negative value favors the adaptive method; a positive value favors the fixed method.

The final test calculates 95% bootstrap confidence intervals by resampling paired case-level differences with replacement. Pixels are not treated as independent experimental samples.

### Runtime
Runtime is measured on the same machine after warm-up. Each method is run three times per case, and the median runtime is recorded.
## Final Test Results
The following results were obtained using the current final-test settings.
| Noise ($\sigma$) | Fixed MSE | Adaptive MSE | MSE difference (adaptive − fixed) | Fixed PSNR | Adaptive PSNR | PSNR difference (adaptive − fixed) |
|------------------|-----------|--------------|-----------------------------------|------------|---------------|------------------------------------|
| 0.05             | 0.000459  | 0.000507     | +0.000048                         | 33.44      | 32.96         | -0.48                              |
| 0.10             | 0.000562  | 0.000480     | −0.000082                         | 32.56      | 33.22         | +0.66                              |
| 0.20             | 0.001373  | 0.001549     | +0.000176                         | 28.66      | 28.14         | -0.52                              |

The adaptive method performs better at the medium noise level, but the fixed method performs better at the low and high noise levels.

Across all 60 paired test cases, the mean paired MSE difference was

$$
+0.000047
$$

with a 95% bootstrap confidence interval of

$$
[0.000016,\ 0.000080].
$$

The positive interval indicates that the fixed method achieved lower average MSE overall in this experiment.

The adaptive method's computational cost also depends on the noise level. It required fewer iterations and less runtime at low and medium noise, but more iterations and runtime at the highest noise level.

These results indicate that noise-adaptive regularization can be useful under some conditions, but it does not consistently outperform fixed regularization.
## Checkerboard Texture Stress Test
A separate synthetic stress test adds a checkerboard pattern to the central region of an image. This tests how well the methods preserve fine texture, which TV denoising may remove because it favors small total variation.

For the deterministic stress-test image with seed 500 and ($\sigma=0.1$), the reported MSE values were:
| Image             | MSE       |
| ----------------- | --------- |
| Noisy             | 0.009746  |
| Fixed method      | 0.005308  |
| Adaptive method   | 0.001824  |

On this example, the adaptive method preserved the checkerboard texture more effectively and achieved lower MSE. This is a single stress-test example and is not included in the 60-case ordinary test statistics.

## Limitations
* The experiments use synthetic grayscale images and additive Gaussian noise.
* The noise estimator can be biased by edges and textured regions.
* TV regularization can remove genuine fine texture as well as noise.
* The adaptive method depends on the estimated noise level and selected ($\alpha$).
* The relative-change stopping criterion does not guarantee that the exact minimizer has been reached.
* The results do not establish that adaptive regularization is better for all images or noise levels.

## AI Use
ChatGPT was used to assist with writing code, including (occasionally) docstrings and this README. 

## References
A. Chambolle, “An Algorithm for Total Variation Minimization and Applications,” *Journal of Mathematical Imaging and Vision*, vol. 20, pp. 89–97, 2004.

(https://doi.org/10.1023/B:JMIV.0000011325.36760.1e)

The implementation follows the Chambolle dual fixed-point iteration and the mathematical guide supplied with the Computational Methods and Algorithms coursework.