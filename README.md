# Robustness and Adaptation in Rotation-Based Subspace Tracking

Research code and experimental benchmarks accompanying [**Robustness and Adaptation in Rotation-Based Subspace Tracking**](https://arxiv.org/abs/2612.18374) by Jack Basmaci and Kris Lokere.

This repository investigates Rotation-Based Subspace Tracking (RBST), an online robust kernel PCA algorithm introduced by [Lokere and Fossaceca (2026)](https://arxiv.org/abs/2609.15488). We develop a low-rank implementation of its rotation updates and benchmark its accuracy, adaptation speed, and robustness against established streaming subspace estimation algorithms.

## Overview

- Low-rank rotation updates that avoid constructing a dense rotation matrix.
- Linear subspace tracking with controlled angular separation, eigenspectra, and outlier contamination.
- Nonlinear kernel subspace tracking on circles and moons under abrupt and gradual distribution shifts.
- Development-stage hyperparameter selection followed by independent, paired held-out evaluation.
- Sensitivity analysis of principal eigenvalue spectra at constant total signal power.

## Algorithms

| Method | Description |
| --- | --- |
| Oja (QR) | Oja's streaming subspace rule with QR orthonormalization |
| GROUSE | Grassmannian Rank-One Update Subspace Estimation |
| GRASTA | Grassmannian Robust Adaptive Subspace Tracking Algorithm |
| RBST (`psi=0`) | Rotation-based tracking with constant weight |
| RBST (`psi=1`) | Rotation-based tracking with exponential robust weighting |
| RBST (`psi=2`) | Rotation-based tracking with thresholded robust weighting |

The three RBST weighting functions are

$$
\dot\Psi_0(z)=1,\qquad
\dot\Psi_1(z)=\exp(-\beta z),\qquad
\dot\Psi_2(z)=\frac{2}{1+\exp(\beta\max(0,z-\xi))}.
$$

Here, $z$ is half the squared reconstruction residual, $\beta$ controls the decay of the robust weight, and $\xi$ is the threshold for the third weighting function. The effective rotation fraction is $\alpha_t=\alpha_0\dot\Psi_j(z_t)$. Setting $\alpha_0=0$ disables the rotation mechanism but retains the gradient-based update and any selected robust weighting.

PAST and residual-gated PAST are additional options in the benchmark drivers but are not included in the reported publication experiments.

## Low-rank rotation

Let $U\in\mathbb R^{M\times 2}$ contain an orthonormal basis of the rotation plane and let $R_\phi\in\mathbb R^{2\times 2}$ be the planar rotation matrix. Rather than explicitly constructing an $M\times M$ rotation matrix, RBST applies

$$
\Gamma \leftarrow \Gamma+U(R_\phi-I_2)(U^\top\Gamma).
$$

The correction to the identity has rank at most two, and the update acts on the current $M\times d$ subspace basis directly. The rotation operation requires $O(Md)$ work; the full RBST update, including QR orthonormalization, requires $O(Md^2)$ work.

| Algorithm | Time per observation | Space |
| --- | --- | --- |
| Oja (QR) | $O(Md^2)$ | $O(Md)$ |
| GROUSE | $O(Md)$ | $O(Md)$ |
| GRASTA | $O(KMd)$ | $O(Md)$ |
| RBST (naive) | $O(M^3+Md^2)$ | $O(M^2)$ |
| RBST (low-rank) | $O(Md^2)$ | $O(Md)$ |

These are asymptotic costs under the fully observed-input setting and implementation assumptions of the manuscript. $M$ is the feature dimension ($M=D$ for linear inputs), $d$ is the tracked rank, and $K$ is the maximum number of GRASTA ADMM iterations. Feature-map evaluation is excluded. This table is not an empirical runtime comparison.

## Experimental configurations

The following settings are taken from the saved publication experiment `settings.json` files. Values are publication-run settings, not necessarily the scripts' defaults.

### 1. Linear experiments

| Parameter | Value |
| --- | --- |
| Ambient dimension (`D`) | 100 |
| Subspace dimension (`d`) | 10 |
| Samples before / after shift | 10,000 / 10,000 |
| Transition | Abrupt |
| Background Gaussian noise standard deviation | 0.1 |
| Development principal angles | 45°, 75° |
| Held-out principal angles | 15°, 45°, 75° |
| Eigenvalue spectrum | Geometric |
| Unnormalized maximum / minimum eigenvalue | 100 / 10 |
| Normalized total signal power | 35 |
| Principal eigenvalue ratio | 10 |
| Outlier probability | 0.1 for contaminated streams; 0 for clean streams |
| Outlier magnitudes | 5, 10 |
| Outlier directions | Isotropic, fixed-direction |
| Development trials | 10 per angle and configuration |
| Held-out trials | 100 per angle and selected configuration |
| Base seed | 2027 |
| Recovery threshold | 0.1 |
| Recovery persistence | 20 consecutive samples |

Five conditions are evaluated: Gaussian noise only, isotropic contamination at magnitudes 5 and 10, and fixed-direction contamination at magnitudes 5 and 10. Isotropic contamination draws an independent random unit direction per observation; fixed-direction contamination uses one random unit direction per trial with randomized sign. Contamination is additive and occurs independently with the specified probability.

### 2. Nonlinear experiments

| Parameter | Value |
| --- | --- |
| Datasets | Circles, moons |
| Input dimension | 2 |
| Kernel feature dimension (`M`) | 32 |
| Subspace dimension (`d`) | 5 |
| Samples before / after shift | 10,000 / 10,000 |
| Transitions | Abrupt, gradual |
| Background Gaussian noise standard deviation | 0.05 |
| Kernel | Gaussian RBF |
| Kernel bandwidth | 0.6 |
| Dictionary sampling domain | Uniform on $[-2.6,2.6]^2$ |
| Feature centering update rate | 0.01 |
| Reference regime states | 21 |
| Reference samples per state | 20,000 |
| Outlier probability | 0.1 for contaminated streams; 0 for clean streams |
| Outlier magnitudes | 1, 3 |
| Outlier directions | Isotropic, fixed-direction |
| Development trials | 10 per configuration and scenario |
| Held-out trials | 100 per selected configuration and scenario |
| Base seed | 2027 |
| Recovery threshold / persistence (abrupt only) | 0.1 / 20 |
| Paired bootstrap resamples | 10,000 |

Each combination of dataset and transition type is evaluated under five contamination conditions (clean, two isotropic, two fixed-direction), for 20 scenarios in total.

The regime state $s$ is zero before the transition, then jumps to one (abrupt) or increases linearly from zero to one (gradual). The circle radii are $r_1(s)=0.65+0.55s$ and $r_2(s)=1.8-0.2s$. The centered moons rotate by $\pi s/3$. Contamination is applied in input space before kernel feature extraction. All methods receive the same causally centered feature stream. Reference subspaces are estimated independently from uncontaminated reference samples at the discretized regime states.

### 3. Hyperparameter grids

The Cartesian products below are evaluated independently within each method. Each RBST variant is treated as a separate method for configuration selection.

| Hyperparameter | Linear / spectral sweep | Nonlinear |
| --- | --- | --- |
| RBST learning rate (`eta`) | 0.2, 0.4, 0.6, 0.8 | 0.005, 0.02, 0.2, 0.8, 2.0 |
| RBST base rotation fraction (`rotation_factor`) | 0.001, 0.002, 0.005 | 0, 0.002, 0.01 |
| RBST robust decay (`rb_beta`, `psi=1,2`) | 0.01, 0.1 | 0.1, 1, 10 |
| RBST residual threshold (`rb_ksi`, `psi=2`) | 0.1, 1 | 0.1, 1 |
| RBST weighting function (`Psitype`) | 0, 1, 2 | 0, 1, 2 |
| Oja learning rate | 0.003, 0.01, 0.03, 0.08 | 0.01, 0.05, 0.2 |
| GROUSE learning rate | 0.001, 0.003, 0.01, 0.03, 0.1 | 0.001, 0.003, 0.01, 0.03, 0.1 |
| GRASTA step scale | 0.03, 0.1, 0.3 | 0.03, 0.1, 0.3 |
| GRASTA maximum ADMM iterations | 30 | 30 |

| Method | Linear configurations | Nonlinear configurations |
| --- | ---: | ---: |
| Oja (QR) | 4 | 3 |
| GROUSE | 5 | 5 |
| GRASTA | 3 | 3 |
| RBST (`psi=0`) | 12 | 15 |
| RBST (`psi=1`) | 24 | 45 |
| RBST (`psi=2`) | 48 | 90 |
| **Total per scenario** | **96** | **161** |

Only the nonlinear grid includes rotation-disabled configurations. The robust decay and threshold are not independently swept when the selected weighting function does not use them.

### 4. Spectral sensitivity

The spectral experiment uses clean linear streams and the same algorithm-specific grids and stream dimensions as the main linear experiment. The geometric spectrum is normalized to keep total signal power constant while varying the principal eigenvalue ratio.

| Parameter | Value |
| --- | --- |
| Eigenvalue ratio $\kappa=\lambda_{\max}/\lambda_{\min}$ | 1, 2.5, 5, 10, 20 |
| Unnormalized minimum eigenvalue | 1 |
| Unnormalized maximum eigenvalue | $\kappa$ |
| Normalized total signal power | 35 |
| Contamination | None |
| Development angles | 45°, 75° |
| Held-out angles | 15°, 45°, 75° |
| Development trials | 5 per angle and configuration |
| Held-out trials | 30 per angle and selected configuration (90 total) |
| Base seed | 2028 |

Hyperparameter selection is repeated independently for each spectral ratio. Changing the ratio also changes the boundary eigengap; the experiment does not isolate these two effects.

## Evaluation protocol

**Phase I — Development:** Evaluate each configuration on shared development streams. For abrupt shifts, retain configurations on the per-method Pareto frontier of mean steady-state error and mean restricted recovery time. For gradual nonlinear shifts, select by mean post-transition tracking error. The nonlinear driver first filters each method to configurations with the lowest observed failure rate.

**Phase II — Held-out evaluation:** Re-evaluate the retained configurations using independent test seeds. All methods and configurations within a scenario and trial receive the same underlying data stream. Test seed generation adds an offset of 1,000,000,000 to the development seed scheme. The linear driver additionally offsets seeds by angle.

Representative configurations for manuscript comparisons are chosen independently for each metric using development-stage performance, not by ranking held-out test scores. Consequently, two metrics reported for the same method and condition need not correspond to the same hyperparameter configuration.

Paired 95% bootstrap confidence intervals quantify differences in performance between selected configurations. The nonlinear driver uses 10,000 resamples. The archived linear and spectral runs set `bootstrap_resamples=0`; their publication intervals are calculated separately from the saved trial-level results.

### Metrics

Subspace estimation error is measured by the normalized chordal Grassmann distance:

$$
d_{\mathrm{NC}}(B,\widehat B)=\sqrt{\frac{1}{d}\sum_{i=1}^{d}\sin^2\theta_i},
$$

where $\theta_i$ are the principal angles between the reference and estimated subspaces. Smaller values indicate greater alignment.

| Metric | Definition |
| --- | --- |
| Steady-state error | Mean distance over the last 25% of post-transition samples |
| Recovery time | First post-transition sample in a run of 20 consecutive errors strictly below 0.1 |
| Restricted recovery time | Recovery time, or $T_{\mathrm{post}}+1$ (10,001) when recovery is not achieved |
| Recovery success rate | Fraction of trials that recover within the evaluation horizon |
| Mean tracking error | Mean distance over all post-transition samples; primary metric for gradual shifts |

## Running the experiments

Run the commands from the repository root in a Python environment containing NumPy, pandas, Matplotlib, and the repository's `LokerePraxis` implementation. The benchmark drivers import `dorkPCA` and `grassmann_distance` from `LokerePraxis`. Consult the repository's dependency declarations for the complete environment.

```bash
uv sync
```

The examples assume the drivers are under `tests/`. If your checkout uses a different location, adjust the module paths accordingly. The commands reproduce the saved experiment settings; the worker count and output paths may be changed to suit available hardware. They have not been rerun as part of this documentation update.

### Linear publication run

```bash
uv run python -m tests.controlled_rotation_robustness \
  --D 100 --d 10 --n-pre 10000 --n-post 10000 \
  --dev-trials 10 --test-trials 100 --seed 2027 \
  --angles 15 45 75 --tune-angles 45 75 \
  --noise-sigmas 0.1 --outlier-probs 0.1 --outlier-scales 5 10 \
  --outlier-modes isotropic fixed \
  --spectrum geometric --lambda-max 100 --lambda-min 10 --normalize-spectrum \
  --rotation-etas 0.2 0.4 0.6 0.8 --rotation-factors 0.001 0.002 0.005 \
  --rb-betas 0.01 0.1 --rb-ksis 0.1 1 --psitypes 0 1 2 \
  --oja-rates 0.003 0.01 0.03 0.08 --grouse-rates 0.001 0.003 0.01 0.03 0.1 \
  --grasta-scales 0.03 0.1 0.3 --grasta-iters 30 \
  --methods 'Oja (QR)' GROUSE GRASTA 'RBST (psi=0)' 'RBST (psi=1)' 'RBST (psi=2)' \
  --threshold 0.1 --persistence 20 --trajectory-trials 2 --bootstrap-resamples 0 \
  --workers 8 --log-every 100 \
  --results-dir results/publication_linear --plots-dir plots/publication_linear
```

### Nonlinear publication run

```bash
uv run python -m tests.rbst_nonlinear \
  --datasets circles moons --shifts abrupt gradual \
  --M 32 --d 5 --n-pre 10000 --n-post 10000 \
  --dev-trials 10 --test-trials 100 --seed 2027 \
  --noise 0.05 --bandwidth 0.6 --center-rate 0.01 \
  --reference-knots 21 --reference-samples 20000 \
  --outlier-prob 0.1 --outlier-scales 1 3 \
  --etas 0.005 0.02 0.2 0.8 2.0 --rotations 0 0.002 0.01 \
  --rb-betas 0.1 1 10 --rb-ksis 0.1 1 \
  --oja-rates 0.01 0.05 0.2 --grouse-rates 0.001 0.003 0.01 0.03 0.1 \
  --grasta-scales 0.03 0.1 0.3 --grasta-iters 30 \
  --methods 'Oja (QR)' GROUSE GRASTA 'RBST (psi=0)' 'RBST (psi=1)' 'RBST (psi=2)' \
  --threshold 0.1 --persistence 20 --bootstrap 10000 \
  --workers 16 --log-every 50 --output results/publication_nonlinear
```

For a small smoke test rather than the publication experiment:

```bash
uv run python -m tests.rbst_nonlinear --quick --datasets circles --shifts abrupt \
  --methods 'Oja (QR)' GROUSE GRASTA 'RBST (psi=0)' 'RBST (psi=1)' 'RBST (psi=2)' \
  --output results/smoke_test
```

### Spectral sensitivity run

```bash
for ratio in 1 2.5 5 10 20; do
 uv run  python -m tests.controlled_rotation_robustness \
    --D 100 --d 10 --n-pre 10000 --n-post 10000 \
    --dev-trials 5 --test-trials 30 --seed 2028 \
    --angles 15 45 75 --tune-angles 45 75 --noise-sigmas 0.1 \
    --spectrum geometric --lambda-max "$ratio" --lambda-min 1 --normalize-spectrum \
    --rotation-etas 0.2 0.4 0.6 0.8 --rotation-factors 0.001 0.002 0.005 \
    --rb-betas 0.01 0.1 --rb-ksis 0.1 1 --psitypes 0 1 2 \
    --oja-rates 0.003 0.01 0.03 0.08 --grouse-rates 0.001 0.003 0.01 0.03 0.1 \
    --grasta-scales 0.03 0.1 0.3 --grasta-iters 30 \
    --methods 'Oja (QR)' GROUSE GRASTA 'RBST (psi=0)' 'RBST (psi=1)' 'RBST (psi=2)' \
    --threshold 0.1 --persistence 20 --trajectory-trials 0 --bootstrap-resamples 0 \
    --workers 16 --log-every 50 \
    --results-dir "results/spectral_sensitivity/ratio_${ratio}" \
    --plots-dir "plots/spectral_sensitivity/ratio_${ratio}"
done
```

The full grids are computationally intensive. The drivers support parallel workers and write intermediate trial files. Iterator timings collected during parallel runs include contention and should not be treated as controlled runtime benchmarks.

## Experiment outputs

| File | Contents |
| --- | --- |
| `settings.json` | Recorded run parameters and hyperparameter grids |
| `development_trials.csv` | Trial-level development results |
| `development_selection.csv` / `selection.csv` | Development-stage scores and selected configurations |
| `test_trials.csv` | Held-out trial-level performance |
| `test_summary.csv` / `summary.csv` | Aggregate held-out metrics |
| `test_by_angle.csv` | Linear held-out metrics stratified by principal angle |
| `test_trajectories.csv` | Saved linear tracking trajectories, where enabled |
| `paired_bootstrap.csv` | Pairwise bootstrap intervals, where enabled |
| `*_reference.npz` | Nonlinear dictionary, initial center, reference bases and eigengaps |
| `run.log` | Nonlinear experiment progress log |

Linear outputs are grouped by scenario under `checkpoints/` and also aggregated at the experiment root. Nonlinear outputs are organized into dataset/transition/contamination scenario directories. Preserve the original `settings.json` and trial-level CSVs alongside each published experiment for reproducibility.

## Main findings

- RBST achieves lower steady-state error than the tested baselines across the reported main linear contamination conditions, but often adapts more slowly under clean and isotropically contaminated streams.
- Under severe fixed-direction linear contamination ($a=10$), robustly weighted RBST achieves approximately 92% lower steady-state error than GROUSE. In this condition, it also recovers substantially faster.
- Oja and GROUSE outperform RBST on the circles dataset across reported metrics. RBST improves steady-state or tracking error in selected contaminated moons scenarios.
- Some of the best nonlinear RBST configurations disable rotation. These comparisons do not establish an isolated causal benefit of the rotation mechanism; a component-wise ablation is still needed.
- RBST's relative steady-state advantage decreases as the principal eigenvalue ratio increases in the spectral sensitivity experiment.

The present results characterize synthetic benchmarks. They do not establish universal superiority, real-world performance, or formal convergence guarantees.

## References and citation

This repository accompanies the manuscript:

> Jack Basmaci and Kris Lokere. *Robustness and Adaptation in Rotation-Based Subspace Tracking*. 2026. arXiv:2612.18374, 2026. https://arxiv.org/abs/2612.18374 

Original algorithm:

> Kris Lokere and John Fossaceca. *Rotation-Based Subspace Tracking for Robust Kernel PCA on Streaming Data*. arXiv:2609.15488, 2026. https://arxiv.org/abs/2609.15488

Baseline references:

- Oja and Karhunen (1985), *On Stochastic Approximation of the Eigenvectors and Eigenvalues of the Expectation of a Random Matrix*.
- Balzano, Nowak, and Recht (2010), *Online Identification and Tracking of Subspaces from Highly Incomplete Information*.
- He, Balzano, and Lui (2011), *Online Robust Subspace Tracking from Partial Information*, arXiv:1109.3827.

## License

Refer to the license files included with the repository and any third-party components for their applicable terms.
